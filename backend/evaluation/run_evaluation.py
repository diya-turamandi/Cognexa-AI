import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, aevaluate
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

from app.core.database import SessionLocal
from app.services.claim_verification import verify_answer_claims


logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.json"
RESULTS_DIR = BASE_DIR / "results" / "batch6"
HISTORICAL_RESULTS_DIR = BASE_DIR / "results"

METRIC_NAMES = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "context_precision": "llm_context_precision_with_reference",
    "context_recall": "context_recall",
}
ANSWER_REQUIRED_METRICS = {"faithfulness", "answer_relevancy"}


def hybrid_search(
    db: Any,
    query: str,
    document_id: str | None = None,
    limit: int = 5,
    candidate_limit: int = 20,
):
    from rag.hybrid_search import hybrid_search as run_hybrid_search

    return run_hybrid_search(
        db=db,
        query=query,
        document_id=document_id,
        limit=limit,
        candidate_limit=candidate_limit,
    )


def rerank_chunks(query: str, documents: list, top_k: int = 5) -> list:
    from app.services.reranker import rerank_chunks as run_reranker

    return run_reranker(query=query, documents=documents, top_k=top_k)


def select_context(reranked_chunks: list, effective_budget: int | None = None):
    from app.services.context_service import select_context as select

    return select(reranked_chunks, effective_budget=effective_budget)


async def generate_answer(
    question: str,
    context: str,
    history: str = "No previous conversation.",
    selected_source_ids: list[str] | None = None,
    request_timeout: float = 120.0,
):
    from app.services.llm_service import generate_answer as generate

    return await generate(
        question=question,
        context=context,
        history=history,
        selected_source_ids=selected_source_ids,
        request_timeout=request_timeout,
    )


async def generate_answer_with_citation_validation(
    question: str,
    context: str,
    history: str,
    selected_source_ids: list[str],
    request_timeout: float = 120.0,
):
    from app.services.llm_service import (
        generate_answer_with_citation_validation as generate,
    )

    return await generate(
        question=question,
        context=context,
        history=history,
        selected_source_ids=selected_source_ids,
        request_timeout=request_timeout,
    )


def validate_answer_citations(
    answer: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    from app.services.context_service import validate_answer_citations as validate

    return validate(answer, sources)


def _env_int(name: str, default: int, minimum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, value)


def _validate_results_dir(results_dir: Path) -> None:
    if results_dir.resolve() == HISTORICAL_RESULTS_DIR.resolve():
        raise ValueError(
            "The historical evaluation results directory is read-only for this "
            "expanded dataset; use evaluation/results/batch6 or another directory."
        )


def load_evaluation_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset must be a JSON list")

    question_ids = set()
    normalized = []
    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset item {index} must be an object")

        missing = [
            field
            for field in ("question", "ground_truth")
            if field not in item
        ]
        if missing:
            raise ValueError(
                f"Dataset item {index} is missing valid fields: {', '.join(missing)}"
            )
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(f"Dataset item {index} has an invalid question")

        question_id = item.get("id") or f"question_{index + 1}"
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"Dataset item {index} has an invalid id")
        if question_id in question_ids:
            raise ValueError(f"Duplicate evaluation question id: {question_id}")
        question_ids.add(question_id)

        answer_type = item.get("answer_type", "answerable")
        if answer_type not in {"answerable", "unanswerable"}:
            raise ValueError(
                f"Dataset item {index} has invalid answer_type: {answer_type}"
            )
        ground_truth = item["ground_truth"]
        if answer_type == "answerable" and (
            not isinstance(ground_truth, str) or not ground_truth.strip()
        ):
            raise ValueError(
                f"Answerable dataset item {question_id} requires a ground truth"
            )
        if answer_type == "unanswerable" and ground_truth is not None:
            raise ValueError(
                f"Unanswerable dataset item {question_id} must have a null ground truth"
            )

        source_document_ids = item.get("source_document_ids")
        if source_document_ids is None:
            source_documents = item.get("source_documents")
            if isinstance(source_documents, list):
                source_document_ids = [
                    source.get("document_id")
                    for source in source_documents
                    if isinstance(source, dict)
                ]
            else:
                source_document_ids = [item.get("document_id")]
        if (
            not isinstance(source_document_ids, list)
            or not source_document_ids
            or any(
                not isinstance(document_id, str) or not document_id.strip()
                for document_id in source_document_ids
            )
            or len(set(source_document_ids)) != len(source_document_ids)
        ):
            raise ValueError(
                f"Dataset item {question_id} must have unique source document ids"
            )
        document_id = item.get("document_id", source_document_ids[0])
        if (
            not isinstance(document_id, str)
            or not document_id.strip()
            or document_id != source_document_ids[0]
        ):
            raise ValueError(
                f"Dataset item {question_id} document_id must match its first source"
            )

        exclusions = item.get("metric_exclusions", {})
        if not isinstance(exclusions, dict) or any(
            metric not in METRIC_NAMES
            or not isinstance(reason, str)
            or not reason.strip()
            for metric, reason in exclusions.items()
        ):
            raise ValueError(f"Dataset item {index} has invalid metric_exclusions")

        normalized.append({
            **item,
            "id": question_id,
            "document_id": document_id,
            "source_document_ids": source_document_ids,
            "answer_type": answer_type,
            "metric_exclusions": exclusions,
        })
    return normalized


def get_ollama_evaluator():
    from langchain_community.embeddings import HuggingFaceEmbeddings

    return (
        ChatOllama(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("RAGAS_EVALUATOR_MODEL", "qwen2.5:3b"),
            temperature=0,
            format="json",
            num_ctx=_env_int("RAGAS_NUM_CTX", 4096, 1024),
            num_predict=_env_int("RAGAS_NUM_PREDICT", 2048, 256),
            keep_alive=os.getenv("RAGAS_KEEP_ALIVE", "30m"),
            seed=42,
            top_p=1.0,
            client_kwargs={
                "timeout": _env_int("RAGAS_REQUEST_TIMEOUT", 300, 30)
            },
            async_client_kwargs={
                "timeout": _env_int("RAGAS_REQUEST_TIMEOUT", 300, 30)
            },
        ),
        HuggingFaceEmbeddings(
            model_name=os.getenv(
                "RAGAS_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
        ),
    )


def create_metrics(evaluator_llm, evaluator_embeddings):
    return [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            strictness=_env_int("RAGAS_ANSWER_RELEVANCY_STRICTNESS", 1, 1),
        ),
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]


def build_ragas_sample(
    question: str,
    retrieved_contexts: list[str],
    reference: str | None,
    answer: str,
) -> SingleTurnSample:
    return SingleTurnSample(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=reference,
        response=answer,
    )


def normalize_metric_value(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def aggregate_metric_scores(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    averages = {}
    for metric_name in METRIC_NAMES:
        values = [
            normalize_metric_value(row.get(metric_name))
            for row in rows
        ]
        valid = [value for value in values if value is not None]
        averages[metric_name] = sum(valid) / len(valid) if valid else None
    return averages


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _exception_message(error: Exception) -> str:
    message = str(error).strip()
    return f"{type(error).__name__}: {message or repr(error)}"


def _diagnostic_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "document_id",
        "filename",
        "page",
        "chunk_index",
        "start_index",
        "end_index",
        "text",
        "score",
        "vector_score",
        "bm25_score",
        "rrf_score",
        "rerank_score",
    )
    return {field: chunk.get(field) for field in fields}


def _select_source_diverse_candidates(
    reranked_candidates: list[dict[str, Any]],
    required_document_ids: list[str],
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    selected = []
    selected_keys = set()

    def candidate_key(candidate: dict[str, Any]) -> tuple[str, str]:
        document_id = candidate.get("document_id")
        chunk_index = candidate.get("chunk_index")
        return (
            str(document_id) if document_id is not None else "",
            str(chunk_index) if chunk_index is not None else str(id(candidate)),
        )

    for document_id in dict.fromkeys(required_document_ids):
        candidate = next(
            (
                item for item in reranked_candidates
                if item.get("document_id") == document_id
                and candidate_key(item) not in selected_keys
            ),
            None,
        )
        if candidate is not None and len(selected) < top_k:
            selected.append(candidate)
            selected_keys.add(candidate_key(candidate))

    for candidate in reranked_candidates:
        key = candidate_key(candidate)
        if key in selected_keys:
            continue
        if len(selected) >= top_k:
            break
        selected.append(candidate)
        selected_keys.add(key)

    selected.sort(
        key=lambda item: item.get("rerank_score", float("-inf")),
        reverse=True,
    )
    selected_document_ids = list(dict.fromkeys(
        candidate["document_id"]
        for candidate in selected
        if isinstance(candidate.get("document_id"), str)
    ))
    return selected, {
        "required_document_ids": list(dict.fromkeys(required_document_ids)),
        "selected_document_ids": selected_document_ids,
        "missing_document_ids": [
            document_id
            for document_id in dict.fromkeys(required_document_ids)
            if document_id not in selected_document_ids
        ],
    }


def _result_key(row: dict[str, Any]) -> str | None:
    question_id = row.get("question_id") or row.get("id")
    if isinstance(question_id, str):
        return question_id
    question = row.get("question")
    document_id = row.get("document_id")
    if isinstance(question, str) and isinstance(document_id, str):
        return f"{document_id}\n{question}"
    return None


def _load_previous_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    previous = {}
    for filename in ("generated_responses.json", "ragas_results.json"):
        path = results_dir / filename
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as file:
            rows = json.load(file)
        if not isinstance(rows, list):
            raise ValueError(f"Existing result file must contain a JSON list: {path}")
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = _result_key(row)
            if key is not None:
                previous.setdefault(key, {}).update(row)
    return previous


def _record_error(
    row: dict[str, Any],
    component: str,
    message: str,
    metric: str | None = None,
    execution_time_seconds: float | None = None,
) -> None:
    entry = {
        "question_id": row["question_id"],
        "question": row["question"],
        "component": component,
        "error": message,
    }
    if metric is not None:
        entry["metric"] = metric
    if execution_time_seconds is not None:
        entry["execution_time_seconds"] = execution_time_seconds
    row["errors"].append(entry)
    row["error"] = row["errors"][0]["error"]


def _initialize_row(
    item: dict[str, Any],
    previous: dict[str, Any] | None,
    selected_metrics: list[str],
    resume: bool,
) -> dict[str, Any]:
    previous = previous or {}
    previous_metric_results = previous.get("metric_results", {})
    if not isinstance(previous_metric_results, dict):
        previous_metric_results = {}

    row = {
        "question_id": item["id"],
        "question": item["question"],
        "document_id": item["document_id"],
        "source_document_ids": item.get(
            "source_document_ids",
            [item["document_id"]],
        ),
        "source_documents": item.get("source_documents", []),
        "category": item.get("category"),
        "category_reason": item.get("category_reason"),
        "answer_type": item["answer_type"],
        "generated_answer": previous.get("generated_answer", ""),
        "ground_truth": item["ground_truth"],
        "retrieved_contexts": previous.get(
            "retrieved_contexts",
            previous.get("contexts", []),
        ),
        "source_ids": previous.get("source_ids", []),
        "sources": previous.get("sources", []),
        "retrieval_diagnostics": previous.get("retrieval_diagnostics", {}),
        "citation_validation": previous.get("citation_validation"),
        "claim_verification": previous.get("claim_verification"),
        "retrieval": previous.get("retrieval", {"status": "pending"}),
        "answer_generation": previous.get("answer_generation", {}),
        "metric_results": {},
        "errors": [],
        "error": None,
    }

    for metric_name in METRIC_NAMES:
        old_detail = previous_metric_results.get(metric_name, {})
        if not isinstance(old_detail, dict):
            old_detail = {}
        old_score = normalize_metric_value(
            previous.get(metric_name, old_detail.get("score"))
        )
        exclusion_reason = item["metric_exclusions"].get(metric_name)

        if exclusion_reason:
            detail = {
                "status": "excluded",
                "score": None,
                "error": None,
                "exclusion_reason": exclusion_reason,
                "execution_time_seconds": 0.0,
            }
        elif old_score is not None and (
            resume or metric_name not in selected_metrics
        ):
            detail = {
                **old_detail,
                "status": "success",
                "score": old_score,
                "error": None,
            }
            detail.setdefault("execution_time_seconds", None)
        elif (
            metric_name not in selected_metrics
            and old_detail.get("status") in {"failed", "blocked"}
        ):
            detail = {
                **old_detail,
                "status": old_detail["status"],
                "score": None,
            }
        else:
            detail = {
                "status": "pending" if metric_name in selected_metrics else "not_run",
                "score": None,
                "error": None,
                "execution_time_seconds": 0.0,
            }
        row["metric_results"][metric_name] = detail
        row[metric_name] = detail["score"]

    generation = row["answer_generation"]
    if not isinstance(generation, dict):
        generation = {}
    answer_error = generation.get("error")
    previous_error = previous.get("error")
    if (
        not answer_error
        and isinstance(previous_error, str)
        and previous_error.startswith("Answer generation failed:")
    ):
        answer_error = previous_error
    if row["generated_answer"] and not answer_error:
        generation = {
            **generation,
            "status": generation.get("status", "success"),
            "error": None,
        }
    elif not generation:
        generation = {
            "status": "pending",
            "execution_time_seconds": 0.0,
            "error": answer_error,
        }
    elif answer_error:
        generation = {
            **generation,
            "status": "failed",
            "error": answer_error,
        }
    row["answer_generation"] = generation

    retrieval = row["retrieval"]
    if not isinstance(retrieval, dict):
        retrieval = {"status": "pending"}
    if row["retrieved_contexts"] and retrieval.get("status") == "pending":
        retrieval = {
            "status": "success",
            "context_count": len(row["retrieved_contexts"]),
            "context_chars": sum(
                len(context)
                for context in row["retrieved_contexts"]
                if isinstance(context, str)
            ),
        }
    row["retrieval"] = retrieval

    for metric_name, detail in row["metric_results"].items():
        if detail["status"] in {"failed", "blocked"} and detail.get("error"):
            _record_error(
                row,
                "metric",
                detail["error"],
                metric_name,
                detail.get("execution_time_seconds"),
            )
    if row["answer_generation"].get("status") == "failed":
        _record_error(
            row,
            "answer_generation",
            row["answer_generation"].get("error") or "Answer generation failed",
            execution_time_seconds=row["answer_generation"].get(
                "execution_time_seconds"
            ),
        )
    if row["retrieval"].get("status") == "failed":
        _record_error(
            row,
            "retrieval",
            row["retrieval"].get("error") or "Retrieval failed",
        )
    return row


def _format_selected_context(sources: list[dict[str, Any]]) -> str:
    chunks = [
        {
            **source,
            "text": source.get("content"),
            "rerank_score": source.get("rerank_score", source.get("score")),
        }
        for source in sources
    ]
    context, _ = select_context(chunks)
    return context


def _quality_metrics(selected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    validations = [
        row.get("citation_validation") or {}
        for row in selected_rows
        if isinstance(row.get("citation_validation"), dict)
        and (row.get("citation_validation") or {}).get("status") != "not_run"
    ]
    citation_count = sum(
        int(validation.get("citation_count", 0) or 0)
        for validation in validations
    )
    valid_citation_count = sum(
        int(validation.get("valid_citation_count", 0) or 0)
        for validation in validations
    )
    factual_claim_count = sum(
        int(validation.get("factual_claim_count", 0) or 0)
        for validation in validations
    )
    cited_claim_count = sum(
        int(validation.get("cited_claim_count", 0) or 0)
        for validation in validations
    )
    fallback_count = sum(
        (row.get("citation_validation") or {}).get("generation_status")
        in {"citation_retry_partial", "citation_retry_failed"}
        for row in selected_rows
    )
    denominator = len(selected_rows)
    verified_rows = [
        row for row in selected_rows
        if isinstance(row.get("claim_verification"), dict)
        and row["claim_verification"].get("status") == "completed"
    ]
    verified_claims = [
        claim
        for row in verified_rows
        for claim in row["claim_verification"].get("claims", [])
        if isinstance(claim, dict)
        and claim.get("verdict") in {
            "SUPPORTED",
            "UNSUPPORTED",
            "CONTRADICTED",
            "UNCERTAIN",
        }
    ]
    verdict_counts = {
        verdict: sum(claim["verdict"] == verdict for claim in verified_claims)
        for verdict in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN")
    }
    generation_latencies = [
        row["answer_generation"].get("execution_time_seconds")
        for row in selected_rows
        if row.get("answer_generation", {}).get("status") == "success"
        and isinstance(
            row["answer_generation"].get("execution_time_seconds"),
            (int, float),
        )
        and math.isfinite(row["answer_generation"]["execution_time_seconds"])
    ]
    verification_latencies = [
        row["claim_verification"].get("execution_time_seconds")
        for row in selected_rows
        if isinstance(row.get("claim_verification"), dict)
        and isinstance(
            row["claim_verification"].get("execution_time_seconds"),
            (int, float),
        )
        and math.isfinite(
            row["claim_verification"]["execution_time_seconds"]
        )
    ]

    return {
        "citation_validity": {
            "value": (
                valid_citation_count / citation_count
                if citation_count
                else None
            ),
            "valid_citations": valid_citation_count,
            "total_citations": citation_count,
        },
        "citation_coverage": {
            "value": (
                cited_claim_count / factual_claim_count
                if factual_claim_count
                else None
            ),
            "cited_claims": cited_claim_count,
            "factual_claims": factual_claim_count,
        },
        "claim_level_support_rate": {
            "value": (
                verdict_counts["SUPPORTED"] / len(verified_claims)
                if verified_claims
                else None
            ),
            "supported_claims": verdict_counts["SUPPORTED"],
            "verified_claims": len(verified_claims),
        },
        "unsupported_claim_rate": {
            "value": (
                verdict_counts["UNSUPPORTED"] / len(verified_claims)
                if verified_claims
                else None
            ),
            "unsupported_claims": verdict_counts["UNSUPPORTED"],
            "verified_claims": len(verified_claims),
            "status": "measured" if verified_claims else "not_measured",
            "reason": (
                None
                if verified_claims
                else "Claim-level verification was not run or produced no scored claims."
            ),
        },
        "contradicted_claim_rate": {
            "value": (
                verdict_counts["CONTRADICTED"] / len(verified_claims)
                if verified_claims
                else None
            ),
            "contradicted_claims": verdict_counts["CONTRADICTED"],
            "verified_claims": len(verified_claims),
        },
        "uncertain_claim_rate": {
            "value": (
                verdict_counts["UNCERTAIN"] / len(verified_claims)
                if verified_claims
                else None
            ),
            "uncertain_claims": verdict_counts["UNCERTAIN"],
            "verified_claims": len(verified_claims),
        },
        "false_supported_rate": {
            "value": None,
            "status": "not_measured",
            "reason": (
                "False-supported rate requires reviewed gold labels; "
                "prediction-only chat results cannot measure it."
            ),
        },
        "answer_generation_latency_seconds": {
            "mean": (
                sum(generation_latencies) / len(generation_latencies)
                if generation_latencies
                else None
            ),
            "measured_answers": len(generation_latencies),
        },
        "verification_latency_seconds": {
            "mean": (
                sum(verification_latencies) / len(verification_latencies)
                if verification_latencies
                else None
            ),
            "measured_verifications": len(verification_latencies),
        },
        "fallback_rate": {
            "value": fallback_count / denominator if denominator else None,
            "fallback_questions": fallback_count,
            "total_questions": denominator,
        },
    }


def _build_summary(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    selected_metrics: list[str],
) -> dict[str, Any]:
    metric_counts = {}
    for metric_name in METRIC_NAMES:
        statuses = [
            row["metric_results"][metric_name]["status"]
            for row in selected_rows
        ]
        metric_counts[metric_name] = {
            "valid_scores": sum(status == "success" for status in statuses),
            "failed": sum(status in {"failed", "blocked"} for status in statuses),
            "excluded": sum(status == "excluded" for status in statuses),
            "not_run": sum(status in {"pending", "not_run"} for status in statuses),
        }

    metric_errors = [
        {
            "question_id": row["question_id"],
            "question": row["question"],
            "metric": metric,
            "error": row["metric_results"][metric]["error"],
            "execution_time_seconds": row["metric_results"][metric][
                "execution_time_seconds"
            ],
        }
        for row in selected_rows
        for metric in METRIC_NAMES
        if row["metric_results"][metric]["status"] in {"failed", "blocked"}
    ]
    answer_generation_failures = [
        {
            "question_id": row["question_id"],
            "question": row["question"],
            "error": row["answer_generation"].get("error"),
            "execution_time_seconds": row["answer_generation"].get(
                "execution_time_seconds"
            ),
        }
        for row in selected_rows
        if row["answer_generation"].get("status") == "failed"
    ]
    citation_validation_failures = [
        {
            "question_id": row["question_id"],
            "question": row["question"],
            "validation": row.get("citation_validation"),
        }
        for row in selected_rows
        if (row.get("citation_validation") or {}).get("generation_status")
        == "citation_retry_failed"
    ]

    successful_questions = 0
    for row in selected_rows:
        statuses = [
            row["metric_results"][metric]["status"]
            for metric in selected_metrics
        ]
        if (
            not row["errors"]
            and row["retrieval"].get("status") != "failed"
            and row["answer_generation"].get("status") != "failed"
            and (row.get("citation_validation") or {}).get("generation_status")
            not in {"citation_retry_partial", "citation_retry_failed"}
            and all(status in {"success", "excluded"} for status in statuses)
        ):
            successful_questions += 1

    finished = all(
        row["metric_results"][metric]["status"] in {"success", "excluded"}
        for row in selected_rows
        for metric in selected_metrics
    )
    overall_status = (
        "completed"
        if finished and successful_questions == len(selected_rows)
        else "completed_with_errors"
    )
    return {
        "total_evaluated_questions": len(selected_rows),
        "successful_evaluations": successful_questions,
        "failed_evaluations": len(selected_rows) - successful_questions,
        "successful_questions": successful_questions,
        "failed_questions": len(selected_rows) - successful_questions,
        "selected_question_ids": [row["question_id"] for row in selected_rows],
        "selected_metrics": selected_metrics,
        "metric_counts": metric_counts,
        "average_scores": aggregate_metric_scores(selected_rows),
        "quality_metrics": _quality_metrics(selected_rows),
        "overall_status": overall_status,
        "metric_errors": metric_errors,
        "answer_generation_failures": answer_generation_failures,
        "citation_validation_failures": citation_validation_failures,
    }


def _save_results(
    results_dir: Path,
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    selected_metrics: list[str],
) -> dict[str, Any]:
    for row in rows:
        row["error"] = row["errors"][0]["error"] if row["errors"] else None

    summary = _build_summary(rows, selected_rows, selected_metrics)
    write_json(results_dir / "generated_responses.json", rows)
    write_json(results_dir / "ragas_results.json", rows)
    write_json(results_dir / "evaluation_summary.json", summary)
    return summary


async def evaluate_pipeline(
    dataset_path: Path = DATASET_PATH,
    results_dir: Path = RESULTS_DIR,
    question_id: str | list[str] | None = None,
    metrics: list[str] | None = None,
    resume: bool = False,
    verify_claims: bool = False,
):
    _validate_results_dir(results_dir)
    dataset = load_evaluation_dataset(dataset_path)
    selected_metrics = list(
        dict.fromkeys(METRIC_NAMES if metrics is None else metrics)
    )
    unknown_metrics = sorted(set(selected_metrics) - set(METRIC_NAMES))
    if unknown_metrics:
        raise ValueError(f"Unknown metric name(s): {', '.join(unknown_metrics)}")
    if not selected_metrics:
        raise ValueError("Select at least one metric")

    if question_id is None:
        selected_ids = {item["id"] for item in dataset}
    else:
        requested_ids = (
            [question_id]
            if isinstance(question_id, str)
            else question_id
        )
        if not requested_ids:
            raise ValueError("Select at least one question id")
        unknown_ids = sorted(
            set(requested_ids) - {item["id"] for item in dataset}
        )
        if unknown_ids:
            raise ValueError(
                f"Question id(s) not found in dataset: {', '.join(unknown_ids)}"
            )
        selected_ids = set(requested_ids)

    previous_rows = _load_previous_results(results_dir)
    rows = []
    rows_by_id = {}
    for item in dataset:
        key = item["id"]
        previous_key = key
        if previous_key not in previous_rows:
            previous_key = f"{item['document_id']}\n{item['question']}"
        row = _initialize_row(
            item,
            previous_rows.get(previous_key),
            selected_metrics if key in selected_ids else [],
            resume or key not in selected_ids,
        )
        rows.append(row)
        rows_by_id[key] = row
    selected_rows = [
        rows_by_id[item["id"]]
        for item in dataset
        if item["id"] in selected_ids
    ]

    generation_timeout = _env_int("RAGAS_GENERATION_TIMEOUT", 300, 30)
    evaluator_timeout = _env_int("RAGAS_REQUEST_TIMEOUT", 300, 30)
    verifier_timeout = _env_int("CLAIM_VERIFIER_TIMEOUT", 180, 10)
    changed = False

    for item in dataset:
        if item["id"] not in selected_ids:
            continue
        row = rows_by_id[item["id"]]

        retrieval_status = row["retrieval"].get("status")
        needs_retrieval = retrieval_status not in {"success", "skipped"}
        if needs_retrieval:
            started = time.perf_counter()
            db = None
            diagnostics = {
                "hybrid_searches": [],
                "reranked_candidates": [],
                "selected_context": "",
                "candidate_counts": {
                    "hybrid": 0,
                    "reranker_scored": 0,
                    "reranked": 0,
                    "selected": 0,
                },
                "source_document_coverage": {
                    "required_document_ids": [],
                    "selected_document_ids": [],
                    "missing_document_ids": [],
                },
                "timings": {
                    "hybrid_search_seconds": 0.0,
                    "reranking_seconds": 0.0,
                    "context_selection_seconds": 0.0,
                },
            }
            row["retrieval_diagnostics"] = diagnostics
            try:
                db = SessionLocal()
                candidates = []
                for document_id in item["source_document_ids"]:
                    hybrid_started = time.perf_counter()
                    source_candidates = hybrid_search(
                        db=db,
                        query=item["question"],
                        document_id=document_id,
                        limit=20,
                        candidate_limit=20,
                    )
                    hybrid_elapsed = round(
                        time.perf_counter() - hybrid_started,
                        3,
                    )
                    diagnostics["hybrid_searches"].append({
                        "document_filter_id": document_id,
                        "candidate_count": len(source_candidates),
                        "execution_time_seconds": hybrid_elapsed,
                        "candidates": [
                            _diagnostic_chunk(candidate)
                            for candidate in source_candidates
                        ],
                    })
                    diagnostics["timings"]["hybrid_search_seconds"] += (
                        hybrid_elapsed
                    )
                    candidates.extend(source_candidates)

                diagnostics["candidate_counts"]["hybrid"] = len(candidates)
                rerank_started = time.perf_counter()
                source_document_ids = list(dict.fromkeys(
                    item["source_document_ids"]
                ))
                reranker_scored = rerank_chunks(
                    query=item["question"],
                    documents=candidates,
                    top_k=(
                        len(candidates)
                        if len(source_document_ids) > 1
                        else 5
                    ),
                )
                diagnostics["timings"]["reranking_seconds"] = round(
                    time.perf_counter() - rerank_started,
                    3,
                )
                diagnostics["candidate_counts"]["reranker_scored"] = len(
                    reranker_scored
                )
                if len(source_document_ids) > 1:
                    reranked, coverage = _select_source_diverse_candidates(
                        reranked_candidates=reranker_scored,
                        required_document_ids=source_document_ids,
                        top_k=5,
                    )
                    diagnostics["source_document_coverage"] = coverage
                else:
                    reranked = reranker_scored
                    diagnostics["source_document_coverage"] = {
                        "required_document_ids": source_document_ids,
                        "selected_document_ids": list(dict.fromkeys(
                            candidate["document_id"]
                            for candidate in reranked
                            if isinstance(candidate.get("document_id"), str)
                        )),
                        "missing_document_ids": [],
                    }
                diagnostics["candidate_counts"]["reranked"] = len(reranked)
                diagnostics["reranked_candidates"] = [
                    _diagnostic_chunk(candidate)
                    for candidate in reranked
                ]

                context_started = time.perf_counter()
                context, sources = select_context(reranked)
                diagnostics["timings"]["context_selection_seconds"] = round(
                    time.perf_counter() - context_started,
                    3,
                )
                diagnostics["candidate_counts"]["selected"] = len(sources)
                diagnostics["selected_context"] = context
                retrieved_contexts = [
                    source["content"]
                    for source in sources
                    if isinstance(source.get("content"), str)
                    and source["content"].strip()
                ]
                row.update({
                    "retrieved_contexts": retrieved_contexts,
                    "sources": sources,
                    "source_ids": [source["source_id"] for source in sources],
                    "retrieval": {
                        "status": "success",
                        "execution_time_seconds": round(
                            time.perf_counter() - started,
                            3,
                        ),
                        "context_count": len(retrieved_contexts),
                        "context_chars": sum(map(len, retrieved_contexts)),
                        "selected_context_chars": len(context),
                    },
                })
                row["errors"] = [
                    error for error in row["errors"]
                    if error["component"] != "retrieval"
                ]
                changed = True
            except Exception as error:
                message = _exception_message(error)
                elapsed = round(time.perf_counter() - started, 3)
                row["retrieval"] = {
                    "status": "failed",
                    "execution_time_seconds": elapsed,
                    "error": message,
                }
                row["retrieved_contexts"] = []
                row["sources"] = []
                row["source_ids"] = []
                row["errors"] = [
                    entry for entry in row["errors"]
                    if entry["component"] != "retrieval"
                ]
                _record_error(row, "retrieval", message)
                logger.exception(
                    "Retrieval failed for evaluation question %s",
                    row["question_id"],
                )
                changed = True
            finally:
                if db is not None:
                    try:
                        db.close()
                    except Exception as error:
                        message = _exception_message(error)
                        row["retrieval"]["status"] = "failed"
                        row["retrieval"]["error"] = message
                        row["errors"] = [
                            entry for entry in row["errors"]
                            if entry["component"] != "retrieval"
                        ]
                        _record_error(row, "retrieval", message)
                        logger.exception(
                            "Could not close the database session for question %s",
                            row["question_id"],
                        )
                        changed = True

        answer_state = row["answer_generation"].get("status")
        needs_answer = (
            not row["generated_answer"]
            or answer_state in {"pending", "failed", "blocked"}
        )
        if row["retrieval"].get("status") == "success" and needs_answer:
            context = _format_selected_context(row["sources"])
            row["errors"] = [
                error for error in row["errors"]
                if error["component"] == "metric"
            ]
            if not context:
                row["generated_answer"] = (
                    "The uploaded documents do not contain sufficient "
                    "information to answer this question."
                )
                row["answer_generation"] = {
                    "status": "skipped",
                    "reason": "No selected context was available",
                    "execution_time_seconds": 0.0,
                    "error": None,
                    "prompt_chars": None,
                }
            else:
                started = time.perf_counter()
                try:
                    (
                        row["generated_answer"],
                        row["citation_validation"],
                    ) = await generate_answer_with_citation_validation(
                        question=item["question"],
                        context=context,
                        history="No previous conversation.",
                        selected_source_ids=row["source_ids"],
                        request_timeout=generation_timeout,
                    )
                    row["answer_generation"] = {
                        "status": "success",
                        "execution_time_seconds": round(
                            time.perf_counter() - started,
                            3,
                        ),
                        "error": None,
                        "prompt_chars": (
                            len(item["question"])
                            + len(context)
                            + len("No previous conversation.")
                        ),
                        "context_chars": len(context),
                        "context_count": len(row["retrieved_contexts"]),
                    }
                    if row["citation_validation"].get("generation_status"):
                        row["answer_generation"]["citation_fallback"] = True
                except Exception as error:
                    message = _exception_message(error)
                    elapsed = round(time.perf_counter() - started, 3)
                    row["generated_answer"] = ""
                    row["answer_generation"] = {
                        "status": "failed",
                        "execution_time_seconds": elapsed,
                        "error": message,
                        "prompt_chars": (
                            len(item["question"])
                            + len(context)
                            + len("No previous conversation.")
                        ),
                        "context_chars": len(context),
                        "context_count": len(row["retrieved_contexts"]),
                    }
                    row["errors"] = [
                        entry for entry in row["errors"]
                        if entry["component"] != "answer_generation"
                    ]
                    _record_error(
                        row,
                        "answer_generation",
                        message,
                        execution_time_seconds=elapsed,
                    )
                    logger.exception(
                        "Answer generation failed for question %s",
                        row["question_id"],
                    )
            changed = True
        elif row["retrieval"].get("status") != "success":
            row["answer_generation"] = {
                "status": "blocked",
                "reason": "Retrieval failed",
                "execution_time_seconds": 0.0,
                "error": None,
            }
        if row["retrieval"].get("status") == "success":
            if row["answer_generation"].get("status") in {"success", "skipped"}:
                previous_validation = row.get("citation_validation") or {}
                row["citation_validation"] = validate_answer_citations(
                    row["generated_answer"],
                    row["sources"],
                )
                for field in (
                    "generation_status",
                    "rejected_answer",
                    "rejected_answer_validation",
                ):
                    if field in previous_validation:
                        row["citation_validation"][field] = previous_validation[field]
            else:
                row["citation_validation"] = {
                    "status": "not_run",
                    "reason": "Answer generation did not produce an answer",
                }
        else:
            row["citation_validation"] = {
                "status": "not_run",
                "reason": "Retrieval did not produce a usable context",
            }

        if verify_claims:
            current_verification = row.get("claim_verification") or {}
            if (
                current_verification.get("status") != "completed"
                and row["answer_generation"].get("status") == "success"
                and row["generated_answer"]
            ):
                verification_started = time.perf_counter()
                try:
                    row["claim_verification"] = await verify_answer_claims(
                        answer=row["generated_answer"],
                        sources=row["sources"],
                        timeout_seconds=verifier_timeout,
                    )
                    row["claim_verification"]["status"] = "completed"
                    row["errors"] = [
                        error for error in row["errors"]
                        if error["component"] != "claim_verification"
                    ]
                except (httpx.TimeoutException, TimeoutError) as error:
                    elapsed = round(
                        time.perf_counter() - verification_started,
                        3,
                    )
                    message = f"{type(error).__name__}: {error}"
                    row["claim_verification"] = {
                        "answer": row["generated_answer"],
                        "status": "timeout",
                        "claims": [],
                        "execution_time_seconds": elapsed,
                        "error": message,
                    }
                    _record_error(
                        row,
                        "claim_verification",
                        message,
                        execution_time_seconds=elapsed,
                    )
                    logger.exception(
                        "Claim verification timed out for question %s",
                        row["question_id"],
                    )
                except Exception as error:
                    elapsed = round(
                        time.perf_counter() - verification_started,
                        3,
                    )
                    message = _exception_message(error)
                    row["claim_verification"] = {
                        "answer": row["generated_answer"],
                        "status": "failed",
                        "claims": [],
                        "execution_time_seconds": elapsed,
                        "error": message,
                    }
                    audit_record = getattr(error, "audit_record", None)
                    if audit_record is not None:
                        row["claim_verification"]["audit_record"] = audit_record
                    _record_error(
                        row,
                        "claim_verification",
                        message,
                        execution_time_seconds=elapsed,
                    )
                    logger.exception(
                        "Claim verification failed for question %s",
                        row["question_id"],
                    )
            elif row["answer_generation"].get("status") != "success":
                row["claim_verification"] = {
                    "status": "skipped",
                    "reason": "Answer generation did not produce an answer",
                    "claims": [],
                    "execution_time_seconds": 0.0,
                }
            changed = True

        if changed:
            _save_results(results_dir, rows, selected_rows, selected_metrics)
            changed = False

    pending_metrics = [
        (row, metric_name)
        for row in selected_rows
        for metric_name in selected_metrics
        if row["metric_results"][metric_name]["status"] == "pending"
    ]
    evaluator_llm = None
    evaluator_embeddings = None
    metrics_by_name = None
    evaluator_error = None
    evaluable_metrics = [
        (row, metric_name)
        for row, metric_name in pending_metrics
        if row["retrieval"].get("status") == "success"
        and row["retrieved_contexts"]
        and (
            metric_name not in ANSWER_REQUIRED_METRICS
            or row["generated_answer"]
        )
    ]
    if evaluable_metrics:
        try:
            evaluator_llm, evaluator_embeddings = get_ollama_evaluator()
            metrics_by_name = {
                metric.name: metric
                for metric in create_metrics(evaluator_llm, evaluator_embeddings)
            }
        except Exception as error:
            evaluator_error = _exception_message(error)
            logger.exception("Could not initialize the RAGAS evaluator")

    run_config = RunConfig(
        timeout=(
            evaluator_timeout * _env_int("RAGAS_RUN_TIMEOUT_MULTIPLIER", 2, 1)
            + _env_int("RAGAS_RUN_TIMEOUT_GRACE", 30, 0)
        ),
        max_retries=_env_int("RAGAS_MAX_RETRIES", 2, 1),
        max_wait=_env_int("RAGAS_MAX_RETRY_WAIT", 30, 0),
        max_workers=1,
        log_tenacity=True,
    )

    for row, metric_name in pending_metrics:
        detail = row["metric_results"][metric_name]
        if row["retrieval"].get("status") != "success":
            message = "Metric not run because retrieval failed"
            detail.update({
                "status": "blocked",
                "error": message,
                "execution_time_seconds": 0.0,
            })
            _record_error(row, "metric", message, metric_name, 0.0)
            _save_results(results_dir, rows, selected_rows, selected_metrics)
            continue
        if not row["retrieved_contexts"]:
            message = "No valid context was retrieved; metric not run"
            detail.update({
                "status": "blocked",
                "error": message,
                "execution_time_seconds": 0.0,
            })
            _record_error(row, "metric", message, metric_name, 0.0)
            _save_results(results_dir, rows, selected_rows, selected_metrics)
            continue
        if (
            metric_name in ANSWER_REQUIRED_METRICS
            and not row["generated_answer"]
        ):
            message = (
                "Metric not run because answer generation did not produce "
                "an answer"
            )
            detail.update({
                "status": "blocked",
                "error": message,
                "execution_time_seconds": 0.0,
            })
            _record_error(row, "metric", message, metric_name, 0.0)
            _save_results(results_dir, rows, selected_rows, selected_metrics)
            continue
        if evaluator_error:
            message = f"RAGAS evaluator initialization failed: {evaluator_error}"
            detail.update({
                "status": "failed",
                "error": message,
                "execution_time_seconds": 0.0,
            })
            _record_error(row, "metric", message, metric_name, 0.0)
            _save_results(results_dir, rows, selected_rows, selected_metrics)
            continue

        started = time.perf_counter()
        try:
            sample = build_ragas_sample(
                question=row["question"],
                retrieved_contexts=row["retrieved_contexts"],
                reference=row["ground_truth"],
                answer=row["generated_answer"],
            )
            ragas_dataset = EvaluationDataset.from_list([
                sample.model_dump()
            ])
            result = await aevaluate(
                dataset=ragas_dataset,
                metrics=[metrics_by_name[METRIC_NAMES[metric_name]]],
                llm=evaluator_llm,
                embeddings=evaluator_embeddings,
                raise_exceptions=True,
                show_progress=False,
                batch_size=1,
                run_config=run_config,
            )
            if len(result.scores) != 1:
                raise ValueError(
                    "RAGAS returned an unexpected number of question scores"
                )
            score = normalize_metric_value(
                result.scores[0].get(METRIC_NAMES[metric_name])
            )
            elapsed = round(time.perf_counter() - started, 3)
            if score is None:
                message = (
                    f"RAGAS metric '{metric_name}' returned a null or "
                    "non-finite score without raising an exception"
                )
                detail.update({
                    "status": "failed",
                    "score": None,
                    "error": message,
                    "execution_time_seconds": elapsed,
                })
                _record_error(row, "metric", message, metric_name, elapsed)
                logger.error(
                    "Metric %s returned no finite score for question %s",
                    metric_name,
                    row["question_id"],
                )
            else:
                detail.update({
                    "status": "success",
                    "score": score,
                    "error": None,
                    "execution_time_seconds": elapsed,
                })
                row[metric_name] = score
                row["errors"] = [
                    entry for entry in row["errors"]
                    if not (
                        entry["component"] == "metric"
                        and entry.get("metric") == metric_name
                    )
                ]
        except Exception as error:
            elapsed = round(time.perf_counter() - started, 3)
            message = _exception_message(error)
            detail.update({
                "status": "failed",
                "score": None,
                "error": message,
                "execution_time_seconds": elapsed,
            })
            _record_error(row, "metric", message, metric_name, elapsed)
            logger.exception(
                "RAGAS metric %s failed for question %s",
                metric_name,
                row["question_id"],
            )
        _save_results(results_dir, rows, selected_rows, selected_metrics)

    summary = _build_summary(rows, selected_rows, selected_metrics)
    if (
        resume
        and not changed
        and not pending_metrics
        and (results_dir / "evaluation_summary.json").exists()
    ):
        return {"rows": selected_rows, "summary": summary}
    if changed or pending_metrics or not (results_dir / "evaluation_summary.json").exists():
        _save_results(results_dir, rows, selected_rows, selected_metrics)
    return {"rows": selected_rows, "summary": summary}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sequential RAGAS evaluation for Cognexa AI."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Evaluation dataset JSON path.",
    )
    parser.add_argument(
        "--question-id",
        action="append",
        help="Run this dataset question id; may be supplied more than once.",
    )
    parser.add_argument(
        "--metric",
        action="append",
        choices=tuple(METRIC_NAMES),
        help="Run only this metric; may be supplied more than once.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse successful scores and answers; retry missing evaluations.",
    )
    parser.add_argument(
        "--verify-claims",
        action="store_true",
        help=(
            "Run the local claim verifier for generated answers. "
            "This is opt-in and does not change chat responses."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(os.getenv("RAGAS_RESULTS_DIR", str(RESULTS_DIR))),
        help=(
            "Directory for result JSON files "
            "(defaults to evaluation/results/batch6)."
        ),
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    arguments = parse_args()
    result = asyncio.run(
        evaluate_pipeline(
            dataset_path=arguments.dataset,
            question_id=arguments.question_id,
            metrics=arguments.metric,
            resume=arguments.resume,
            verify_claims=arguments.verify_claims,
            results_dir=arguments.results_dir,
        )
    )
    print(json.dumps(result["summary"], indent=4, ensure_ascii=False))
