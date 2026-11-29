import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from ragas import SingleTurnSample

from app.services.llm_service import generate_answer as generate_llm_answer
from evaluation.run_evaluation import (
    aggregate_metric_scores,
    build_ragas_sample,
    create_metrics,
    evaluate_pipeline,
    load_evaluation_dataset,
    normalize_metric_value,
    parse_args,
    _build_summary,
    _initialize_row,
    _quality_metrics,
    _select_source_diverse_candidates,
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

    def test_claim_verifier_cli_flag_is_opt_in(self):
        self.assertFalse(parse_args([]).verify_claims)
        self.assertTrue(parse_args(["--verify-claims"]).verify_claims)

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

    def test_cli_argument_parsing(self):
        args = parse_args([
            "--dataset",
            "batch9_dataset.json",
            "--question-id",
            "skills_list",
            "--question-id",
            "short_summary",
            "--metric",
            "faithfulness",
            "--metric",
            "context_recall",
            "--resume",
            "--results-dir",
            "temporary-results",
        ])

        self.assertEqual(args.dataset, Path("batch9_dataset.json"))
        self.assertEqual(args.question_id, ["skills_list", "short_summary"])
        self.assertEqual(args.metric, ["faithfulness", "context_recall"])
        self.assertTrue(args.resume)
        self.assertEqual(args.results_dir, Path("temporary-results"))

    def test_multi_document_selection_preserves_each_available_source(self):
        candidates = [
            {"document_id": "unit12", "chunk_index": 1, "rerank_score": 0.9},
            {"document_id": "resume", "chunk_index": 0, "rerank_score": 0.2},
            {"document_id": "unit12", "chunk_index": 2, "rerank_score": 0.8},
        ]

        selected, coverage = _select_source_diverse_candidates(
            candidates,
            ["resume", "unit12"],
            top_k=2,
        )

        self.assertEqual(
            {candidate["document_id"] for candidate in selected},
            {"resume", "unit12"},
        )
        self.assertEqual(
            [candidate["rerank_score"] for candidate in selected],
            [0.9, 0.2],
        )
        self.assertEqual(coverage["missing_document_ids"], [])

    def test_multi_document_selection_reports_unretrieved_source(self):
        selected, coverage = _select_source_diverse_candidates(
            [{"document_id": "unit12", "chunk_index": 1, "rerank_score": 0.9}],
            ["resume", "unit12"],
            top_k=5,
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(coverage["missing_document_ids"], ["resume"])

    def test_chat_timeout_default_and_evaluation_override(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"response": "ok"},
        )
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.post = AsyncMock(return_value=response)
        client.__aenter__.return_value = client

        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            return_value=client,
        ) as async_client:
            answer = asyncio.run(generate_llm_answer("question", "context"))
            self.assertEqual(answer, "ok")
            default_timeout = async_client.call_args.kwargs["timeout"]
            self.assertEqual(default_timeout.connect, 10.0)
            self.assertEqual(default_timeout.read, 120.0)

            async_client.reset_mock()
            answer = asyncio.run(
                generate_llm_answer(
                    "question",
                    "context",
                    request_timeout=300.0,
                )
            )
            self.assertEqual(answer, "ok")
            evaluation_timeout = async_client.call_args.kwargs["timeout"]
            self.assertEqual(evaluation_timeout.connect, 10.0)
            self.assertEqual(evaluation_timeout.read, 300.0)

    def test_answer_prompt_requires_grounded_citations_and_conciseness(self):
        response = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"response": "A concise answer [S1]."},
        )
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.post = AsyncMock(return_value=response)

        with patch(
            "app.services.llm_service.httpx.AsyncClient",
            return_value=client,
        ):
            answer = asyncio.run(
                generate_llm_answer(
                    "Question?",
                    "Evidence in context [S1].",
                    selected_source_ids=["S1"],
                )
            )

        self.assertEqual(answer, "A concise answer [S1].")
        prompt = client.post.await_args.kwargs["json"]["prompt"]
        self.assertIn("only evidence for factual claims", prompt)
        self.assertIn("Cite every factual sentence", prompt)
        self.assertIn("Never invent, alter, or cite an ID", prompt)
        self.assertIn("Be direct and concise", prompt)
        self.assertIn("If only part of the question is answered", prompt)
        self.assertIn("Do not use bracketed placeholders", prompt)
        self.assertIn("put a citation on every factual bullet", prompt)
        self.assertIn("Remove any claim you cannot support", prompt)
        self.assertIn("not a parenthesized ID", prompt)
        self.assertIn("do not add an introduction", prompt)
        self.assertEqual(
            client.post.await_args.kwargs["json"]["options"]["temperature"],
            0,
        )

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
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                generate_answer,
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ), patch(
                "evaluation.run_evaluation.logger.exception",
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

    def test_summary_averages_only_selected_questions(self):
        metric_names = (
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        )

        def result_row(question_id, score):
            return {
                "question_id": question_id,
                "question": question_id,
                "errors": [],
                "retrieval": {"status": "success"},
                "answer_generation": {"status": "success"},
                "metric_results": {
                    name: {"status": "success", "score": score}
                    for name in metric_names
                },
                **{name: score for name in metric_names},
            }

        first = result_row("first", 0.2)
        second = result_row("second", 0.8)
        summary = _build_summary(
            rows=[first, second],
            selected_rows=[first],
            selected_metrics=list(metric_names),
        )

        self.assertEqual(summary["total_evaluated_questions"], 1)
        self.assertEqual(summary["average_scores"]["faithfulness"], 0.2)

    def test_summary_counts_citation_retry_failure_separately(self):
        names = (
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        )
        row = {
            "question_id": "uncited",
            "question": "List the skills.",
            "errors": [],
            "retrieval": {"status": "success"},
            "answer_generation": {"status": "success", "citation_fallback": True},
            "citation_validation": {
                "status": "not_required",
                "is_valid": True,
                "generation_status": "citation_retry_failed",
            },
            "metric_results": {
                name: {"status": "success", "score": 0.0}
                for name in names
            },
        }

        summary = _build_summary([row], [row], list(names))

        self.assertEqual(summary["successful_questions"], 0)
        self.assertEqual(summary["failed_questions"], 1)
        self.assertEqual(summary["overall_status"], "completed_with_errors")
        self.assertEqual(len(summary["citation_validation_failures"]), 1)

    def test_quality_metrics_report_citation_rates_and_unmeasured_semantics(self):
        metrics = _quality_metrics([
            {
                "citation_validation": {
                    "citation_count": 2,
                    "valid_citation_count": 1,
                    "factual_claim_count": 2,
                    "cited_claim_count": 1,
                    "generation_status": "citation_retry_partial",
                }
            },
            {"citation_validation": {"status": "not_required"}},
        ])

        self.assertEqual(metrics["citation_validity"]["value"], 0.5)
        self.assertEqual(metrics["citation_coverage"]["value"], 0.5)
        self.assertIsNone(metrics["unsupported_claim_rate"]["value"])
        self.assertEqual(metrics["fallback_rate"]["value"], 0.5)

    def test_resume_preserves_unselected_metric_failure_details(self):
        item = {
            "id": "partial",
            "document_id": "doc-1",
            "question": "List skills.",
            "answer_type": "answerable",
            "ground_truth": "Python",
            "metric_exclusions": {},
        }
        previous = {
            "question_id": "partial",
            "generated_answer": "Python",
            "retrieved_contexts": ["Python"],
            "retrieval": {"status": "success"},
            "answer_generation": {"status": "success"},
            "metric_results": {
                "faithfulness": {
                    "status": "failed",
                    "score": None,
                    "error": "previous timeout",
                    "execution_time_seconds": 30.0,
                },
                "answer_relevancy": {
                    "status": "success",
                    "score": 0.7,
                    "execution_time_seconds": 10.0,
                },
            },
        }

        row = _initialize_row(
            item,
            previous,
            selected_metrics=["answer_relevancy"],
            resume=True,
        )

        self.assertIsNone(row["faithfulness"])
        self.assertEqual(row["metric_results"]["faithfulness"]["status"], "failed")
        self.assertEqual(row["metric_results"]["faithfulness"]["error"], "previous timeout")
        self.assertEqual(row["answer_relevancy"], 0.7)
        self.assertEqual(row["errors"][0]["metric"], "faithfulness")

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
            generate = AsyncMock(return_value=(
                "Python is listed [S1].",
                {"status": "valid", "is_valid": True},
            ))

            with patch.dict(os.environ, {
                "RAGAS_GENERATION_TIMEOUT": "180",
                "RAGAS_REQUEST_TIMEOUT": "45",
                "RAGAS_RUN_TIMEOUT_MULTIPLIER": "2",
                "RAGAS_RUN_TIMEOUT_GRACE": "30",
            }), patch(
                "evaluation.run_evaluation.hybrid_search",
                return_value=reranked,
            ), patch(
                "evaluation.run_evaluation.rerank_chunks",
                return_value=reranked,
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=generate,
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                side_effect=RuntimeError("Evaluator unavailable"),
            ), patch(
                "evaluation.run_evaluation.RunConfig",
                return_value=object(),
            ) as run_config_factory, patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ), patch(
                "evaluation.run_evaluation.logger.exception",
            ):
                result = asyncio.run(
                    evaluate_pipeline(dataset_path, results_dir)
                )

            row = result["rows"][0]
            self.assertEqual(
                generate.await_args.kwargs["request_timeout"],
                180,
            )
            self.assertEqual(run_config_factory.call_args.kwargs["timeout"], 120)
            self.assertEqual(
                result["summary"]["quality_metrics"]["unsupported_claim_rate"]["value"],
                None,
            )
            self.assertIsNone(row["faithfulness"])
            self.assertIsNone(row["answer_relevancy"])
            self.assertIsNone(row["context_precision"])
            self.assertIsNone(row["context_recall"])
            self.assertIn("RAGAS evaluator initialization failed", row["error"])
            self.assertTrue(
                (results_dir / "ragas_results.json").exists()
            )

    def test_claim_verifier_timeout_is_recorded_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            results_dir = root / "results"
            dataset_path.write_text(
                json.dumps([{
                    "id": "verify-timeout",
                    "document_id": "doc-1",
                    "question": "What is listed?",
                    "ground_truth": "Python",
                }]),
                encoding="utf-8",
            )
            chunk = {
                "document_id": "doc-1",
                "filename": "test.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Python",
                "rerank_score": 0.9,
            }
            generate = AsyncMock(return_value=(
                "Python is listed [S1].",
                {"status": "valid", "is_valid": True},
            ))
            verifier = AsyncMock(
                side_effect=httpx.ReadTimeout("verifier timed out")
            )

            with patch.dict(os.environ, {
                "CLAIM_VERIFIER_TIMEOUT": "45",
            }), patch(
                "evaluation.run_evaluation.hybrid_search",
                return_value=[chunk],
            ), patch(
                "evaluation.run_evaluation.rerank_chunks",
                return_value=[chunk],
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=generate,
            ), patch(
                "evaluation.run_evaluation.verify_answer_claims",
                new=verifier,
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                side_effect=RuntimeError("Evaluator unavailable"),
            ), patch(
                "evaluation.run_evaluation.RunConfig",
                return_value=object(),
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ), patch(
                "evaluation.run_evaluation.logger.exception",
            ):
                result = asyncio.run(evaluate_pipeline(
                    dataset_path,
                    results_dir,
                    metrics=["context_precision"],
                    verify_claims=True,
                ))

            row = result["rows"][0]
            saved_rows = json.loads(
                (results_dir / "generated_responses.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(generate.await_args.kwargs["request_timeout"], 300)
        self.assertEqual(
            verifier.await_args.kwargs["timeout_seconds"],
            45,
        )
        self.assertEqual(row["answer_generation"]["status"], "success")
        self.assertEqual(row["claim_verification"]["status"], "timeout")
        self.assertEqual(row["claim_verification"]["answer"], "Python is listed [S1].")
        self.assertIsNone(
            result["summary"]["quality_metrics"]["claim_level_support_rate"]["value"]
        )
        self.assertIn(
            "claim_verification",
            [error["component"] for error in row["errors"]],
        )
        self.assertEqual(
            saved_rows[0]["claim_verification"]["status"],
            "timeout",
        )

    def test_resume_of_completed_results_does_not_rewrite_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            results_dir = root / "results"
            results_dir.mkdir()
            dataset_path.write_text(
                json.dumps([{
                    "id": "already_done",
                    "document_id": "doc-1",
                    "question": "What is listed?",
                    "answer_type": "answerable",
                    "ground_truth": "Python",
                }]),
                encoding="utf-8",
            )
            metrics = {
                "faithfulness": 0.5,
                "answer_relevancy": 0.7,
                "context_precision": 0.8,
                "context_recall": 0.9,
            }
            row = {
                "question_id": "already_done",
                "document_id": "doc-1",
                "question": "What is listed?",
                "answer_type": "answerable",
                "generated_answer": "Python",
                "ground_truth": "Python",
                "retrieved_contexts": ["Python"],
                "source_ids": ["S1"],
                "sources": [],
                "retrieval": {"status": "success"},
                "answer_generation": {
                    "status": "success",
                    "execution_time_seconds": 1.0,
                    "error": None,
                },
                "metric_results": {
                    name: {
                        "status": "success",
                        "score": score,
                        "error": None,
                        "execution_time_seconds": 2.0,
                    }
                    for name, score in metrics.items()
                },
                **metrics,
                "errors": [],
                "error": None,
            }
            summary = {"overall_status": "completed", "sentinel": "unchanged"}
            files = {
                "generated_responses.json": [row],
                "ragas_results.json": [row],
                "evaluation_summary.json": summary,
            }
            for filename, payload in files.items():
                (results_dir / filename).write_text(
                    json.dumps(payload, indent=4),
                    encoding="utf-8",
                )
            before = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in results_dir.iterdir()
            }

            with patch(
                "evaluation.run_evaluation.SessionLocal",
                side_effect=AssertionError("resume should not open the database"),
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                side_effect=AssertionError("resume should not load models"),
            ), patch(
                "evaluation.run_evaluation.hybrid_search",
                side_effect=AssertionError("resume should not retrieve"),
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=AsyncMock(side_effect=AssertionError("answer already exists")),
            ), patch(
                "evaluation.run_evaluation.aevaluate",
                new=AsyncMock(side_effect=AssertionError("scores already exist")),
            ):
                result = asyncio.run(
                    evaluate_pipeline(
                        dataset_path,
                        results_dir,
                        resume=True,
                    )
                )

            after = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in results_dir.iterdir()
            }
            self.assertEqual(before, after)
            self.assertEqual(
                result["summary"]["selected_question_ids"],
                ["already_done"],
            )
            self.assertEqual(result["summary"]["overall_status"], "completed")

    def test_resume_preserves_successful_scores_and_retries_only_missing_metric(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            results_dir = root / "results"
            results_dir.mkdir()
            dataset_path.write_text(
                json.dumps([{
                    "id": "partial",
                    "document_id": "doc-1",
                    "question": "List skills.",
                    "answer_type": "answerable",
                    "ground_truth": "Python",
                }]),
                encoding="utf-8",
            )
            previous = {
                "question_id": "partial",
                "document_id": "doc-1",
                "question": "List skills.",
                "answer_type": "answerable",
                "generated_answer": "Python",
                "ground_truth": "Python",
                "retrieved_contexts": ["Python"],
                "sources": [],
                "source_ids": ["S1"],
                "retrieval": {"status": "success"},
                "answer_generation": {"status": "success", "error": None},
                "faithfulness": 0.5,
                "answer_relevancy": None,
                "context_precision": 0.8,
                "context_recall": 0.9,
                "metric_results": {
                    "faithfulness": {
                        "status": "success",
                        "score": 0.5,
                        "execution_time_seconds": 12.0,
                    },
                    "answer_relevancy": {
                        "status": "failed",
                        "score": None,
                        "error": "previous timeout",
                        "execution_time_seconds": 30.0,
                    },
                    "context_precision": {
                        "status": "success",
                        "score": 0.8,
                        "execution_time_seconds": 14.0,
                    },
                    "context_recall": {
                        "status": "success",
                        "score": 0.9,
                        "execution_time_seconds": 15.0,
                    },
                },
                "errors": [],
                "error": None,
            }
            (results_dir / "ragas_results.json").write_text(
                json.dumps([previous]),
                encoding="utf-8",
            )

            chunk = {
                "document_id": "doc-1",
                "filename": "test.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Python",
                "rerank_score": 0.9,
            }

            async def evaluate_metric(**kwargs):
                metric_name = kwargs["metrics"][0].name
                return SimpleNamespace(scores=[{metric_name: 0.7}])

            evaluate = AsyncMock(side_effect=evaluate_metric)
            with patch(
                "evaluation.run_evaluation.SessionLocal",
                side_effect=AssertionError("saved retrieval should be reused"),
            ), patch(
                "evaluation.run_evaluation.hybrid_search",
                side_effect=AssertionError("saved retrieval should be reused"),
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=AsyncMock(side_effect=AssertionError("saved answer should be reused")),
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                return_value=(object(), object()),
            ), patch(
                "evaluation.run_evaluation.aevaluate",
                new=evaluate,
            ):
                result = asyncio.run(
                    evaluate_pipeline(
                        dataset_path,
                        results_dir,
                        resume=True,
                    )
                )

            row = result["rows"][0]
            self.assertEqual(row["faithfulness"], 0.5)
            self.assertEqual(row["context_precision"], 0.8)
            self.assertEqual(row["context_recall"], 0.9)
            self.assertEqual(row["answer_relevancy"], 0.7)
            self.assertEqual(evaluate.await_count, 1)

    def test_metric_failure_does_not_stop_remaining_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            results_dir = root / "results"
            dataset_path.write_text(
                json.dumps([{
                    "id": "metric-failure",
                    "document_id": "doc-1",
                    "question": "List skills.",
                    "ground_truth": "Python",
                }]),
                encoding="utf-8",
            )
            chunk = {
                "document_id": "doc-1",
                "filename": "test.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Python",
                "rerank_score": 0.9,
            }

            async def evaluate_metric(**kwargs):
                metric_name = kwargs["metrics"][0].name
                if metric_name == "faithfulness":
                    raise RuntimeError("simulated evaluator timeout")
                return SimpleNamespace(scores=[{metric_name: 0.75}])

            evaluate = AsyncMock(side_effect=evaluate_metric)
            generate = AsyncMock(return_value=(
                "Python is listed [S1].",
                {"status": "valid", "is_valid": True},
            ))
            with patch(
                "evaluation.run_evaluation.hybrid_search",
                return_value=[chunk],
            ), patch(
                "evaluation.run_evaluation.rerank_chunks",
                return_value=[chunk],
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=generate,
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                return_value=(object(), object()),
            ), patch(
                "evaluation.run_evaluation.aevaluate",
                new=evaluate,
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ), patch("evaluation.run_evaluation.logger.exception"):
                result = asyncio.run(
                    evaluate_pipeline(dataset_path, results_dir)
                )

            row = result["rows"][0]
            self.assertIsNone(row["faithfulness"])
            self.assertEqual(
                row["metric_results"]["faithfulness"]["error"],
                "RuntimeError: simulated evaluator timeout",
            )
            self.assertEqual(row["answer_relevancy"], 0.75)
            self.assertEqual(row["context_precision"], 0.75)
            self.assertEqual(row["context_recall"], 0.75)
            self.assertEqual(evaluate.await_count, 4)
            self.assertEqual(
                result["summary"]["metric_errors"][0]["question_id"],
                "metric-failure",
            )

    def test_answer_generation_failure_does_not_stop_other_questions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "dataset.json"
            results_dir = root / "results"
            dataset_path.write_text(
                json.dumps([
                    {
                        "id": "first",
                        "document_id": "doc-1",
                        "question": "First question?",
                        "ground_truth": "Python",
                    },
                    {
                        "id": "second",
                        "document_id": "doc-1",
                        "question": "Second question?",
                        "ground_truth": "Python",
                    },
                ]),
                encoding="utf-8",
            )
            chunk = {
                "document_id": "doc-1",
                "filename": "test.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Python",
                "rerank_score": 0.9,
            }
            generate = AsyncMock(
                side_effect=[
                    RuntimeError("answer timeout"),
                    (
                        "Python is listed [S1].",
                        {"status": "valid", "is_valid": True},
                    ),
                ]
            )
            evaluate = AsyncMock(
                return_value=SimpleNamespace(
                    scores=[{"llm_context_precision_with_reference": 0.5}]
                )
            )
            with patch(
                "evaluation.run_evaluation.hybrid_search",
                return_value=[chunk],
            ), patch(
                "evaluation.run_evaluation.rerank_chunks",
                return_value=[chunk],
            ), patch(
                "evaluation.run_evaluation.generate_answer_with_citation_validation",
                new=generate,
            ), patch(
                "evaluation.run_evaluation.get_ollama_evaluator",
                return_value=(object(), object()),
            ), patch(
                "evaluation.run_evaluation.aevaluate",
                new=evaluate,
            ), patch(
                "evaluation.run_evaluation.SessionLocal",
                return_value=self._fake_db(),
            ), patch("evaluation.run_evaluation.logger.exception"):
                result = asyncio.run(
                    evaluate_pipeline(
                        dataset_path,
                        results_dir,
                        metrics=["context_precision"],
                    )
                )

            self.assertEqual(result["rows"][0]["question_id"], "first")
            self.assertEqual(result["rows"][0]["answer_generation"]["status"], "failed")
            self.assertIn("answer timeout", result["rows"][0]["error"])
            self.assertEqual(result["rows"][1]["question_id"], "second")
            self.assertEqual(result["rows"][1]["answer_generation"]["status"], "success")
            self.assertEqual(result["rows"][1]["context_precision"], 0.5)
            self.assertEqual(result["summary"]["successful_questions"], 1)
            self.assertEqual(result["summary"]["failed_questions"], 1)

    @staticmethod
    def _fake_db():
        class FakeDB:
            def close(self):
                pass

        return FakeDB()


if __name__ == "__main__":
    unittest.main()
