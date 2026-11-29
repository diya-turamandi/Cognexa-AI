import asyncio
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from evaluation.run_evaluation import (
    HISTORICAL_RESULTS_DIR,
    METRIC_NAMES,
    RESULTS_DIR,
    build_ragas_sample,
    evaluate_pipeline,
    load_evaluation_dataset,
)
from evaluation.validate_dataset import validate_dataset


RESUME_ID = "f838dab3-8b6a-4a98-9072-1e6b91cbcccd"
UNIT12_ID = "f31ec24a-32c8-4a8c-a480-238e56e45ef7"
DOCUMENTS = {
    RESUME_ID: {
        "filename": "Diya_Turamandi_Concentrix.pdf",
        "page_count": 1,
        "status": "processed",
    },
    UNIT12_ID: {
        "filename": "unit12.pdf",
        "page_count": 40,
        "status": "processed",
    },
}


class EvaluationDatasetTests(unittest.TestCase):
    def test_expanded_dataset_validates_and_has_expected_distribution(self):
        from evaluation.run_evaluation import DATASET_PATH

        with open(DATASET_PATH, "r", encoding="utf-8") as file:
            dataset = json.load(file)

        self.assertEqual(validate_dataset(dataset, DOCUMENTS), [])
        self.assertEqual(len(dataset), 36)
        self.assertEqual(
            Counter(item["category"] for item in dataset),
            {
                "direct_factual": 7,
                "summary": 4,
                "multi_chunk": 6,
                "cross_document": 3,
                "reasoning": 5,
                "unanswerable": 5,
                "specific_detail": 6,
            },
        )

    def test_runner_loads_multi_document_and_null_ground_truth_items(self):
        from evaluation.run_evaluation import DATASET_PATH

        dataset = load_evaluation_dataset(DATASET_PATH)
        cross_document = next(
            item
            for item in dataset
            if item["id"] == "cross_document_education_and_system_components"
        )
        unanswerable = next(
            item for item in dataset if item["id"] == "weather_belagavi_today"
        )

        self.assertEqual(
            cross_document["source_document_ids"],
            [RESUME_ID, UNIT12_ID],
        )
        self.assertIsNone(unanswerable["ground_truth"])
        self.assertNotIn("faithfulness", unanswerable["metric_exclusions"])

    def test_batch9_pilot_dataset_covers_required_question_types(self):
        from evaluation.run_evaluation import BASE_DIR

        dataset_path = BASE_DIR / "batch9_dataset.json"
        with open(dataset_path, "r", encoding="utf-8") as file:
            dataset = json.load(file)

        expected_types = {
            "direct_factual",
            "summary",
            "multi_part",
            "partially_answerable",
            "unanswerable",
            "multi_document",
            "numerical",
        }
        self.assertEqual(len(dataset), 7)
        self.assertEqual(
            {item["pilot_type"] for item in dataset},
            expected_types,
        )
        self.assertEqual(validate_dataset(dataset, DOCUMENTS), [])
        self.assertEqual(
            len(load_evaluation_dataset(dataset_path)),
            7,
        )

    def test_reference_free_ragas_sample_accepts_null_reference(self):
        sample = build_ragas_sample(
            question="What information is available?",
            retrieved_contexts=["Only the available source text."],
            reference=None,
            answer="I could not find that information in the documents.",
        )

        self.assertIsNone(sample.reference)

    def test_batch6_results_default_cannot_target_historical_directory(self):
        self.assertNotEqual(
            RESULTS_DIR.resolve(),
            HISTORICAL_RESULTS_DIR.resolve(),
        )
        self.assertEqual(
            RESULTS_DIR.resolve(),
            (HISTORICAL_RESULTS_DIR / "batch6").resolve(),
        )

        with self.assertRaisesRegex(ValueError, "historical evaluation results"):
            asyncio.run(
                evaluate_pipeline(results_dir=HISTORICAL_RESULTS_DIR)
            )

    def test_validator_reports_duplicate_ids_missing_truth_and_invalid_sources(self):
        dataset = [
            {
                "id": "duplicate",
                "document_id": "missing-document",
                "question": "What is the answer?",
                "answer_type": "answerable",
                "category": "direct_factual",
                "category_reason": "A specific fact.",
                "ground_truth": None,
                "source_documents": [
                    {
                        "document_id": "missing-document",
                        "filename": "missing.pdf",
                        "pages": [2],
                    }
                ],
            },
            {
                "id": "duplicate",
                "document_id": RESUME_ID,
                "question": "What is the answer?",
                "answer_type": "unanswerable",
                "category": "unanswerable",
                "category_reason": "A genuinely absent fact.",
                "ground_truth": "Not null",
                "metric_exclusions": {},
                "source_documents": [
                    {
                        "document_id": RESUME_ID,
                        "filename": "wrong.pdf",
                        "pages": [2],
                    }
                ],
            },
        ]

        errors = validate_dataset(dataset, DOCUMENTS)

        self.assertTrue(any("Duplicate question id" in error for error in errors))
        self.assertTrue(any("non-empty ground_truth" in error for error in errors))
        self.assertTrue(any("unavailable document" in error for error in errors))
        self.assertTrue(any("must have ground_truth set to null" in error for error in errors))
        self.assertTrue(any("filename does not match" in error for error in errors))
        self.assertTrue(any("exceeds document page count" in error for error in errors))

    def test_unanswerable_questions_must_exclude_reference_metrics_with_reasons(self):
        dataset = [
            {
                "id": "missing-exclusions",
                "document_id": UNIT12_ID,
                "question": "Which absent fact is requested?",
                "answer_type": "unanswerable",
                "category": "unanswerable",
                "category_reason": "The fact is absent.",
                "ground_truth": None,
                "metric_exclusions": {
                    "context_precision": "",
                    "faithfulness": "It should not have been excluded.",
                },
                "source_documents": [
                    {
                        "document_id": UNIT12_ID,
                        "filename": "unit12.pdf",
                        "pages": [1],
                    }
                ],
            }
        ]

        errors = validate_dataset(dataset, DOCUMENTS)

        self.assertTrue(any("reference-based metrics" in error for error in errors))
        self.assertTrue(any("needs a reason for excluding" in error for error in errors))
        self.assertTrue(any("should retain reference-free" in error for error in errors))

    def test_cross_document_retrieval_is_sequential_and_combined_before_reranking(self):
        question = {
            "id": "cross-doc",
            "document_id": RESUME_ID,
            "question": "Compare the two documents.",
            "answer_type": "answerable",
            "ground_truth": "Facts from both documents.",
            "source_documents": [
                {
                    "document_id": RESUME_ID,
                    "filename": "Diya_Turamandi_Concentrix.pdf",
                    "pages": [1],
                },
                {
                    "document_id": UNIT12_ID,
                    "filename": "unit12.pdf",
                    "pages": [2],
                },
            ],
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            results_dir = root / "results"
            dataset_path.write_text(json.dumps([question]), encoding="utf-8")

            def search(*, document_id, **kwargs):
                return [{"document_id": document_id, "text": f"chunk-{document_id}"}]

            database = SimpleNamespace(close=MagicMock())
            source = {"source_id": "S1", "content": "combined context"}
            metric = SimpleNamespace(name=METRIC_NAMES["context_precision"])

            with patch(
                "evaluation.run_evaluation.hybrid_search",
                side_effect=search,
            ) as hybrid_search, patch(
                "evaluation.run_evaluation.rerank_chunks",
                side_effect=lambda query, documents, top_k: documents,
            ) as rerank_chunks, patch(
                "evaluation.run_evaluation.select_context",
                return_value=("context", [source]),
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=AsyncMock(return_value=(
                    "Answer [S1].",
                    {"status": "valid", "is_valid": True},
                )),
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                return_value=(object(), object()),
            ), patch(
                "evaluation.run_evaluation.create_metrics",
                return_value=[metric],
            ), patch(
                "evaluation.run_evaluation.aevaluate",
                new=AsyncMock(
                    return_value=SimpleNamespace(
                        scores=[{METRIC_NAMES["context_precision"]: 0.8}]
                    )
                ),
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=database,
            ):
                result = asyncio.run(
                    evaluate_pipeline(
                        dataset_path=dataset_path,
                        results_dir=results_dir,
                        metrics=["context_precision"],
                    )
                )

        self.assertEqual(
            [call.kwargs["document_id"] for call in hybrid_search.call_args_list],
            [RESUME_ID, UNIT12_ID],
        )
        self.assertEqual(
            [chunk["document_id"] for chunk in rerank_chunks.call_args.kwargs["documents"]],
            [RESUME_ID, UNIT12_ID],
        )
        self.assertEqual(result["rows"][0]["context_precision"], 0.8)
        diagnostics = result["rows"][0]["retrieval_diagnostics"]
        self.assertEqual(
            diagnostics["candidate_counts"],
            {
                "hybrid": 2,
                "reranker_scored": 2,
                "reranked": 2,
                "selected": 1,
            },
        )
        self.assertEqual(
            diagnostics["source_document_coverage"]["required_document_ids"],
            [RESUME_ID, UNIT12_ID],
        )
        self.assertEqual(
            set(diagnostics["source_document_coverage"]["selected_document_ids"]),
            {RESUME_ID, UNIT12_ID},
        )
        self.assertEqual(
            diagnostics["source_document_coverage"]["missing_document_ids"],
            [],
        )
        self.assertEqual(diagnostics["selected_context"], "context")
        self.assertIn(
            "vector_score",
            diagnostics["hybrid_searches"][0]["candidates"][0],
        )
        self.assertEqual(
            result["rows"][0]["citation_validation"]["status"],
            "valid",
        )


if __name__ == "__main__":
    unittest.main()
