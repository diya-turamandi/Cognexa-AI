import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, aevaluate
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

from app.core.database import SessionLocal
from app.services.context_service import select_context
from app.services.llm_service import generate_answer
from app.services.reranker import rerank_chunks
from rag.hybrid_search import hybrid_search


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.json"
RESULTS_DIR = BASE_DIR / "results"

METRIC_NAMES = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "context_precision": "llm_context_precision_with_reference",
    "context_recall": "context_recall",
}


def _env_int(name: str, default: int, minimum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, value)


def load_evaluation_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Evaluation dataset must be a JSON list")

    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset item {index} must be an object")
        missing = [
            field
            for field in ("document_id", "question", "ground_truth")
            if field not in item or not isinstance(item[field], str) or not item[field].strip()
        ]
        if missing:
            raise ValueError(
                f"Dataset item {index} is missing valid fields: {', '.join(missing)}"
            )

    return dataset


def get_ollama_evaluator():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    answer_model = os.getenv("OLLAMA_MODEL")
    evaluator_model = os.getenv("RAGAS_EVALUATOR_MODEL") or answer_model
    embedding_model = os.getenv("RAGAS_EMBEDDING_MODEL")
    request_timeout = _env_int("RAGAS_REQUEST_TIMEOUT", 300, 30)
    num_ctx = _env_int("RAGAS_NUM_CTX", 4096, 1024)
    num_predict = _env_int("RAGAS_NUM_PREDICT", 2048, 256)
    keep_alive = os.getenv("RAGAS_KEEP_ALIVE", "30m")

    if not evaluator_model:
        raise ValueError(
            "Set RAGAS_EVALUATOR_MODEL or OLLAMA_MODEL before running RAGAS evaluation"
        )
    if not embedding_model:
        raise ValueError(
            "Set RAGAS_EMBEDDING_MODEL before running RAGAS evaluation"
        )

    return (
        ChatOllama(
            base_url=base_url,
            model=evaluator_model,
            temperature=0,
            format="json",
            num_ctx=num_ctx,
            num_predict=num_predict,
            keep_alive=keep_alive,
            seed=42,
            top_p=1.0,
            client_kwargs={"timeout": request_timeout},
            async_client_kwargs={"timeout": request_timeout},
        ),
        HuggingFaceEmbeddings(
            model_name=embedding_model,
        ),
    )


def create_metrics(evaluator_llm, evaluator_embeddings):
    answer_relevancy_strictness = int(
        os.getenv("RAGAS_ANSWER_RELEVANCY_STRICTNESS", "1")
    )
    answer_relevancy_strictness = max(
        1,
        answer_relevancy_strictness,
    )

    return [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            strictness=answer_relevancy_strictness,
        ),
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]


def build_ragas_sample(
    question: str,
    retrieved_contexts: list[str],
    reference: str,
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
    summary = {}
    for metric_name in METRIC_NAMES:
        values = [
            normalize_metric_value(row.get(metric_name))
            for row in rows
        ]
        values = [value for value in values if value is not None]
        summary[metric_name] = (
            sum(values) / len(values)
            if values
            else None
        )
    return summary


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)


async def evaluate_pipeline(
    dataset_path: Path = DATASET_PATH,
    results_dir: Path = RESULTS_DIR,
):
    dataset = load_evaluation_dataset(dataset_path)
    db = SessionLocal()
    evaluation_rows = []
    ragas_samples = []

    try:
        for item in dataset:
            question = item["question"]
            ground_truth = item["ground_truth"]
            document_id = item["document_id"]

            candidates = hybrid_search(
                db=db,
                query=question,
                document_id=document_id,
                limit=20,
                candidate_limit=20,
            )
            reranked = rerank_chunks(
                query=question,
                documents=candidates,
                top_k=5,
            )
            context, sources = select_context(reranked)

            if context:
                selected_source_ids = [
                    source["source_id"]
                    for source in sources
                ]
                try:
                    answer = await generate_answer(
                        question=question,
                        context=context,
                        history="No previous conversation.",
                        selected_source_ids=selected_source_ids,
                    )
                except Exception as error:
                    answer = ""
                    source_error = (
                        f"Answer generation failed: {type(error).__name__}: {error}"
                    )
            else:
                answer = (
                    "The uploaded documents do not contain sufficient "
                    "information to answer this question."
                )
                source_error = "No valid context fits the configured context budget"

            retrieved_contexts = [
                source["content"]
                for source in sources
                if isinstance(source.get("content"), str)
                and source["content"].strip()
            ]

            row = {
                "question": question,
                "document_id": document_id,
                "generated_answer": answer,
                "answer": answer,
                "ground_truth": ground_truth,
                "reference": ground_truth,
                "retrieved_contexts": retrieved_contexts,
                "contexts": retrieved_contexts,
                "source_ids": [
                    source["source_id"]
                    for source in sources
                ],
                "sources": sources,
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
                "error": None,
            }

            if not context:
                row["error"] = source_error
            elif answer == "":
                row["error"] = source_error
            else:
                ragas_samples.append(
                    build_ragas_sample(
                        question=question,
                        retrieved_contexts=retrieved_contexts,
                        reference=ground_truth,
                        answer=answer,
                    )
                )
                row["_ragas_index"] = len(ragas_samples) - 1

            evaluation_rows.append(row)

    finally:
        db.close()

    write_json(
        results_dir / "generated_responses.json",
        [
            {
                key: value
                for key, value in row.items()
                if key != "_ragas_index"
            }
            for row in evaluation_rows
        ],
    )

    successful_rows = [
        row for row in evaluation_rows
        if row.get("_ragas_index") is not None
    ]
    failed_evaluations = len(evaluation_rows) - len(successful_rows)
    metric_errors = {}

    if ragas_samples:
        try:
            evaluator_llm, evaluator_embeddings = get_ollama_evaluator()
            metrics = create_metrics(evaluator_llm, evaluator_embeddings)
            ragas_dataset = EvaluationDataset.from_list([
                sample.model_dump()
                for sample in ragas_samples
            ])

            request_timeout = max(
                30,
                int(os.getenv("RAGAS_REQUEST_TIMEOUT", "300")),
            )
            max_retries = max(
                1,
                int(os.getenv("RAGAS_MAX_RETRIES", "2")),
            )

            metric_result_keys = [
                ("faithfulness", "faithfulness"),
                ("answer_relevancy", "answer_relevancy"),
                ("context_precision", "llm_context_precision_with_reference"),
                ("context_recall", "context_recall"),
            ]

            for (metric_field, ragas_name), metric in zip(
                metric_result_keys,
                metrics,
            ):
                try:
                    metric_result = await aevaluate(
                        dataset=ragas_dataset,
                        metrics=[metric],
                        llm=evaluator_llm,
                        embeddings=evaluator_embeddings,
                        raise_exceptions=False,
                        show_progress=False,
                        batch_size=1,
                        run_config=RunConfig(
                            timeout=request_timeout,
                            max_retries=max_retries,
                            max_wait=30,
                            max_workers=1,
                            log_tenacity=True,
                        ),
                    )

                    for result_row_index, row in enumerate(metric_result.scores):
                        ragas_index = (
                            successful_rows[result_row_index].get("_ragas_index")
                        )
                        if ragas_index is None:
                            continue

                        target = evaluation_rows[
                            next(
                                index
                                for index, item in enumerate(evaluation_rows)
                                if item.get("_ragas_index") == ragas_index
                            )
                        ]
                        target[metric_field] = normalize_metric_value(
                            row.get(ragas_name)
                        )
                        if target[metric_field] is None:
                            target["error"] = (
                                f"RAGAS metric '{metric_field}' returned "
                                "null or a non-numeric score"
                            )
                            metric_errors.setdefault(
                                "metric_failures",
                                [],
                            ).append({
                                "metric": metric_field,
                                "question": target["question"],
                                "error": target["error"],
                            })
                except Exception as error:
                    message = (
                        f"RAGAS metric '{metric_field}' failed: "
                        f"{type(error).__name__}: {error}"
                    )
                    metric_errors.setdefault("metric_failures", []).append({
                        "metric": metric_field,
                        "error": message,
                    })
                    for row in successful_rows:
                        row["error"] = message
        except Exception as error:
            message = f"RAGAS evaluation failed: {type(error).__name__}: {error}"
            metric_errors["ragas"] = message
            for row in successful_rows:
                row["error"] = message

    for row in evaluation_rows:
        row.pop("_ragas_index", None)

    averages = aggregate_metric_scores(evaluation_rows)

    ragas_rows = []
    for row in evaluation_rows:
        ragas_rows.append({
            "question": row["question"],
            "document_id": row["document_id"],
            "generated_answer": row["generated_answer"],
            "ground_truth": row["ground_truth"],
            "retrieved_contexts": row["retrieved_contexts"],
            "source_ids": row["source_ids"],
            "faithfulness": row["faithfulness"],
            "answer_relevancy": row["answer_relevancy"],
            "context_precision": row["context_precision"],
            "context_recall": row["context_recall"],
            "error": row["error"],
        })

    write_json(results_dir / "ragas_results.json", ragas_rows)

    total = len(evaluation_rows)
    successful_metrics = sum(
        1
        for row in evaluation_rows
        if row["error"] is None
        and all(
            row[name] is not None
            for name in METRIC_NAMES
        )
    )

    summary = {
        "total_evaluated_questions": total,
        "successful_evaluations": successful_metrics,
        "failed_evaluations": total - successful_metrics,
        "average_scores": averages,
        "overall_status": (
            "completed"
            if ragas_samples and successful_metrics == len(successful_rows)
            else "completed_with_errors"
        ),
        "metric_errors": metric_errors,
    }

    write_json(results_dir / "evaluation_summary.json", summary)

    return {
        "rows": ragas_rows,
        "summary": summary,
    }


if __name__ == "__main__":
    result = asyncio.run(evaluate_pipeline())
    print(json.dumps(result["summary"], indent=4, ensure_ascii=False))
