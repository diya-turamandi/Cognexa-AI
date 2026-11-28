import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from ragas import SingleTurnSample

from evaluation.run_evaluation import (
    aggregate_metric_scores,
    build_ragas_sample,
    create_metrics,
    evaluate_pipeline,
    load_evaluation_dataset,
    normalize_metric_value,
)


class RagasEvaluationTests(unittest.TestCase):

    def test_dataset_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(
                json.dumps([{
                    "document_id": "doc-1",
                    "question": "What is Python?",
                    "ground_truth": "Python is listed as a skill.",
                }]),
                encoding="utf-8",
            )
            dataset = load_evaluation_dataset(path)

        self.assertEqual(dataset[0]["question"], "What is Python?")
        self.assertEqual(
            dataset[0]["ground_truth"],
            "Python is listed as a skill.",
        )

    def test_ground_truth_mapping_and_ragas_sample_construction(self):
        sample = build_ragas_sample(
            question="List the skills.",
            retrieved_contexts=["Python\nJava"],
            reference="Python and Java",
            answer="The skills include Python and Java.",
        )

        self.assertIsInstance(sample, SingleTurnSample)
        self.assertEqual(sample.user_input, "List the skills.")
        self.assertEqual(sample.reference, "Python and Java")
        self.assertEqual(sample.retrieved_contexts, ["Python\nJava"])
        self.assertEqual(sample.response, "The skills include Python and Java.")

    def test_four_metrics_configuration(self):
        evaluator_llm = object()
        evaluator_embeddings = object()

        metrics = create_metrics(evaluator_llm, evaluator_embeddings)

        self.assertEqual(len(metrics), 4)
        self.assertEqual(
            [metric.name for metric in metrics],
            [
                "faithfulness",
                "answer_relevancy",
                "llm_context_precision_with_reference",
                "context_recall",
            ],
        )
        self.assertIs(metrics[0].llm, evaluator_llm)
        self.assertIs(metrics[1].llm, evaluator_llm)
        self.assertIs(metrics[1].embeddings, evaluator_embeddings)

    def test_empty_context_and_answer_generation_is_handled(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.json"
            results_dir = Path(directory) / "results"
            dataset_path.write_text(
                json.dumps([{
                    "document_id": "doc-1",
                    "question": "Unknown?",
                    "ground_truth": "Not available.",
                }]),
                encoding="utf-8",
            )

            generate_answer = AsyncMock()
            with patch(
                "evaluation.run_evaluation.hybrid_search",
                return_value=[],
            ), patch(
                "evaluation.run_evaluation.rerank_chunks",
                return_value=[],
            ), patch(
                "evaluation.run_evaluation.generate_answer",
                generate_answer,
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ):
                result = asyncio.run(
                    evaluate_pipeline(dataset_path, results_dir)
                )

            generate_answer.assert_not_awaited()
            self.assertEqual(result["summary"]["failed_evaluations"], 1)
            self.assertIn(
                "No valid context",
                result["rows"][0]["error"],
            )

    def test_result_json_generation_and_aggregate_scores(self):
        rows = [
            {
                "faithfulness": 0.8,
                "answer_relevancy": 0.7,
                "context_precision": 0.6,
                "context_recall": 0.9,
            },
            {
                "faithfulness": None,
                "answer_relevancy": 0.5,
                "context_precision": None,
                "context_recall": 0.7,
            },
        ]

        averages = aggregate_metric_scores(rows)

        self.assertEqual(averages["faithfulness"], 0.8)
        self.assertEqual(averages["answer_relevancy"], 0.6)
        self.assertEqual(averages["context_precision"], 0.6)
        self.assertEqual(averages["context_recall"], 0.8)
        self.assertIsNone(normalize_metric_value(float("nan")))

    def test_context_selection_and_question_alignment(self):
        reranked = [
            {
                "document_id": "doc-1",
                "filename": "test.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Python and Java",
                "rerank_score": 0.9,
            }
        ]

        from app.services.context_service import select_context

        context, sources = select_context(
            reranked,
            effective_budget=10000,
        )

        self.assertIn("[S1]", context)
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["content"], "Python and Java")
        self.assertEqual(sources[0]["document_id"], "doc-1")

    def test_evaluation_failure_is_preserved_as_null_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset_path = Path(directory) / "dataset.json"
            results_dir = Path(directory) / "results"
            dataset_path.write_text(
                json.dumps([{
                    "document_id": "doc-1",
                    "question": "List skills.",
                    "ground_truth": "Python",
                }]),
                encoding="utf-8",
            )

            reranked = [{
                "document_id": "doc-1",
                "filename": "test.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Python",
                "rerank_score": 0.9,
            }]

            with patch(
                "evaluation.run_evaluation.hybrid_search",
                return_value=reranked,
            ), patch(
                "evaluation.run_evaluation.rerank_chunks",
                return_value=reranked,
            ), patch(
                "evaluation.run_evaluation.generate_answer",
                new=AsyncMock(return_value="Python"),
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                side_effect=RuntimeError("Evaluator unavailable"),
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ):
                result = asyncio.run(
                    evaluate_pipeline(dataset_path, results_dir)
                )

            row = result["rows"][0]
            self.assertIsNone(row["faithfulness"])
            self.assertIsNone(row["answer_relevancy"])
            self.assertIsNone(row["context_precision"])
            self.assertIsNone(row["context_recall"])
            self.assertIn("RAGAS evaluation failed", row["error"])
            self.assertTrue(
                (results_dir / "ragas_results.json").exists()
            )

    @staticmethod
    def _fake_db():
        class FakeDB:
            def close(self):
                pass

        return FakeDB()


if __name__ == "__main__":
    unittest.main()
