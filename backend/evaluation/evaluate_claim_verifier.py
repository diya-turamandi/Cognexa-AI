import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.claim_verification import (
    DEFAULT_VERIFIER_MODEL,
    VERDICT_LABELS,
    verify_claim_batch,
)


logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "claim_verification_dataset.json"
RESULTS_DIR = BASE_DIR / "results" / "batch10"
VERDICT_ORDER = (
    "SUPPORTED",
    "UNSUPPORTED",
    "CONTRADICTED",
    "UNCERTAIN",
)


def load_claim_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError("Claim verification dataset must be a JSON object")
    annotation_status = dataset.get("annotation_status")
    human_adjudicated = annotation_status == "human_adjudicated"
    if annotation_status == "assistant_authored_unreviewed":
        if dataset.get("human_adjudicated", False) is not False:
            raise ValueError("Provisional labels must not be marked human-adjudicated")
    elif human_adjudicated:
        if dataset.get("human_adjudicated") is not True:
            raise ValueError("Human-adjudicated datasets require explicit provenance")
        if not isinstance(dataset.get("annotation_note"), str) or not dataset[
            "annotation_note"
        ].strip():
            raise ValueError("Human-adjudicated datasets require a provenance note")
        if not isinstance(dataset.get("source_review_worksheet"), str) or not dataset[
            "source_review_worksheet"
        ].strip():
            raise ValueError("Human-adjudicated datasets must identify their review worksheet")
    else:
        raise ValueError("Claim dataset annotation_status is not an allowed provenance")
    examples = dataset.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("Claim verification dataset must contain examples")

    seen_ids = set()
    for example in examples:
        if not isinstance(example, dict):
            raise ValueError("Claim examples must be objects")
        for field in ("id", "claim", "cited_source_ids", "evidence", "explanation"):
            if field not in example:
                raise ValueError(
                    f"Claim example is missing required field: {field}"
                )
        example_id = example["id"]
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError("Claim examples require a non-empty id")
        if example_id in seen_ids:
            raise ValueError(f"Duplicate claim example id: {example_id}")
        seen_ids.add(example_id)
        if not isinstance(example["claim"], str) or not example["claim"].strip():
            raise ValueError(f"Claim {example_id} has invalid claim text")
        if not isinstance(example["cited_source_ids"], list):
            raise ValueError(f"Claim {example_id} cited_source_ids must be a list")
        if not isinstance(example["evidence"], list):
            raise ValueError(f"Claim {example_id} evidence must be a list")
        expected_verdict = example.get("expected_verdict")
        if not isinstance(expected_verdict, str) or expected_verdict not in VERDICT_LABELS:
            raise ValueError(f"Claim {example_id} has an invalid expected verdict")
        if not isinstance(example["explanation"], str) or not example["explanation"].strip():
            raise ValueError(f"Claim {example_id} requires a label explanation")
        if human_adjudicated:
            _validate_human_example(example, example_id)
    return dataset


def _validate_human_example(example: dict[str, Any], example_id: str) -> None:
    review_status = example.get("review_status")
    if not isinstance(review_status, str) or review_status not in {"APPROVED", "REJECTED"}:
        raise ValueError(f"Human-adjudicated claim {example_id} is not resolved")
    if example.get("human_verdict") != example.get("expected_verdict"):
        raise ValueError(f"Human-adjudicated claim {example_id} must retain its human verdict")
    provisional_labels = example.get("provisional_labels")
    if not isinstance(provisional_labels, dict):
        raise ValueError(f"Human-adjudicated claim {example_id} must retain provisional labels")
    atomic_provisional_verdict = provisional_labels.get("atomic_expected_verdict")
    if (
        not isinstance(atomic_provisional_verdict, str)
        or atomic_provisional_verdict not in VERDICT_LABELS
    ):
        raise ValueError(f"Human-adjudicated claim {example_id} has invalid provisional label")
    source_verdict = provisional_labels.get("source_example_verdict")
    if source_verdict is not None and (
        not isinstance(source_verdict, str) or source_verdict not in VERDICT_LABELS
    ):
        raise ValueError(f"Human-adjudicated claim {example_id} has invalid source label")

    reviewer = example.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError(f"Human-adjudicated claim {example_id} needs reviewer identity")
    reviewed_at = example.get("reviewed_at")
    if not isinstance(reviewed_at, str) or not reviewed_at.strip():
        raise ValueError(f"Human-adjudicated claim {example_id} needs reviewed_at")
    try:
        parsed_timestamp = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            f"Human-adjudicated claim {example_id} has invalid reviewed_at"
        ) from error
    if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() is None:
        raise ValueError(
            f"Human-adjudicated claim {example_id} reviewed_at needs a timezone"
        )
    if not isinstance(example.get("reviewer_notes"), str) or not example[
        "reviewer_notes"
    ].strip():
        raise ValueError(f"Human-adjudicated claim {example_id} needs reviewer notes")

    cited_ids = example["cited_source_ids"]
    if any(
        not isinstance(source_id, str)
        or not re.fullmatch(r"S[1-5]", source_id)
        for source_id in cited_ids
    ):
        raise ValueError(f"Human-adjudicated claim {example_id} has invalid cited source IDs")
    evidence = example["evidence"]
    evidence_by_id = {}
    for evidence_item in evidence:
        if not isinstance(evidence_item, dict):
            raise ValueError(f"Human-adjudicated claim {example_id} has invalid evidence")
        source_id = evidence_item.get("source_id")
        text = evidence_item.get("text")
        if (
            not isinstance(source_id, str)
            or not re.fullmatch(r"S[1-5]", source_id)
            or source_id not in cited_ids
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(f"Human-adjudicated claim {example_id} has invalid evidence source")
        if source_id in evidence_by_id:
            raise ValueError(f"Human-adjudicated claim {example_id} repeats an evidence source")
        evidence_by_id[source_id] = text

    reviewer_evidence = example.get("reviewer_evidence")
    if not isinstance(reviewer_evidence, list):
        raise ValueError(f"Human-adjudicated claim {example_id} needs reviewer evidence records")
    relations = set()
    for evidence_item in reviewer_evidence:
        if not isinstance(evidence_item, dict):
            raise ValueError(f"Human-adjudicated claim {example_id} has invalid reviewer evidence")
        source_id = evidence_item.get("source_id")
        quote = evidence_item.get("quote")
        relation = evidence_item.get("relation")
        if not isinstance(source_id, str) or source_id not in evidence_by_id or not isinstance(
            quote, str
        ):
            raise ValueError(f"Human-adjudicated claim {example_id} cites missing evidence")
        if quote not in evidence_by_id[source_id]:
            raise ValueError(f"Human-adjudicated claim {example_id} has a non-verbatim quote")
        if not isinstance(relation, str):
            raise ValueError(f"Human-adjudicated claim {example_id} has invalid evidence relation")
        if relation not in {"supports", "contradicts", "does_not_establish", "partial"}:
            raise ValueError(f"Human-adjudicated claim {example_id} has invalid evidence relation")
        relations.add(relation)
    verdict = example["expected_verdict"]
    required_relation = {
        "SUPPORTED": "supports",
        "CONTRADICTED": "contradicts",
    }.get(verdict)
    if required_relation and required_relation not in relations:
        raise ValueError(
            f"Human-adjudicated claim {example_id} needs {required_relation} evidence"
        )


def classification_metrics(
    rows: list[dict[str, Any]],
    annotation_status: str = "assistant_authored_unreviewed",
) -> dict[str, Any]:
    scored = [
        row
        for row in rows
        if row.get("verification_status") == "completed"
        and row.get("predicted_verdict") in VERDICT_LABELS
    ]
    confusion = {
        actual: {predicted: 0 for predicted in VERDICT_ORDER}
        for actual in VERDICT_ORDER
    }
    for row in scored:
        confusion[row["expected_verdict"]][row["predicted_verdict"]] += 1

    per_class = {}
    for label in VERDICT_ORDER:
        true_positive = confusion[label][label]
        predicted_count = sum(confusion[actual][label] for actual in VERDICT_ORDER)
        actual_count = sum(confusion[label].values())
        precision = true_positive / predicted_count if predicted_count else None
        recall = true_positive / actual_count if actual_count else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None
            and recall is not None
            and precision + recall
            else 0.0
            if precision == 0 or recall == 0
            else None
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual_count,
        }

    scored_count = len(scored)
    prediction_counts = {
        verdict: sum(row["predicted_verdict"] == verdict for row in scored)
        for verdict in VERDICT_ORDER
    }
    negative_rows = [
        row for row in scored
        if row["expected_verdict"] != "SUPPORTED"
    ]
    correct = sum(
        row["expected_verdict"] == row["predicted_verdict"]
        for row in scored
    )
    return {
        "accuracy": correct / scored_count if scored_count else None,
        "precision_macro": (
            sum(metric["precision"] for metric in per_class.values()
                if metric["precision"] is not None)
            / sum(metric["precision"] is not None for metric in per_class.values())
            if any(metric["precision"] is not None for metric in per_class.values())
            else None
        ),
        "recall_macro": (
            sum(metric["recall"] for metric in per_class.values()
                if metric["recall"] is not None)
            / sum(metric["recall"] is not None for metric in per_class.values())
            if any(metric["recall"] is not None for metric in per_class.values())
            else None
        ),
        "f1_macro": (
            sum(metric["f1"] for metric in per_class.values()
                if metric["f1"] is not None)
            / sum(metric["f1"] is not None for metric in per_class.values())
            if any(metric["f1"] is not None for metric in per_class.values())
            else None
        ),
        "false_supported_rate": (
            sum(row["predicted_verdict"] == "SUPPORTED" for row in negative_rows)
            / len(negative_rows)
            if negative_rows
            else None
        ),
        "prediction_rates": {
            verdict: prediction_counts[verdict] / scored_count
            if scored_count
            else None
            for verdict in VERDICT_ORDER
        },
        "confusion_matrix": confusion,
        "per_class": per_class,
        "scored_examples": scored_count,
        "unscored_examples": len(rows) - scored_count,
        "annotation_status": annotation_status,
        "is_human_adjudicated": annotation_status == "human_adjudicated",
    }


def _result_row(
    example: dict[str, Any],
    prediction: dict[str, Any] | None,
    status: str,
    latency: float,
    error: str | None = None,
    error_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": example["id"],
        "scenario": example.get("scenario"),
        "claim": example["claim"],
        "cited_source_ids": example["cited_source_ids"],
        "expected_verdict": example["expected_verdict"],
        "expected_explanation": example["explanation"],
        "predicted_verdict": prediction.get("verdict") if prediction else None,
        "verifier_explanation": prediction.get("explanation") if prediction else None,
        "evidence_quotes": prediction.get("evidence_quotes", []) if prediction else [],
        "verification_status": status,
        "model_used": prediction.get("model_used", True) if prediction else False,
        "verification_latency_seconds": latency,
        "error": error,
        "error_audit": error_audit,
        "correct": (
            prediction.get("verdict") == example["expected_verdict"]
            if status == "completed" and prediction
            else None
        ),
    }


def _write_results(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


async def evaluate_dataset(
    dataset: dict[str, Any],
    output_path: Path,
    model: str,
    timeout_seconds: float,
    batch_size: int,
    limit: int | None = None,
    example_ids: list[str] | None = None,
) -> dict[str, Any]:
    examples = dataset["examples"]
    if example_ids is not None:
        by_id = {example["id"]: example for example in examples}
        unknown_ids = sorted(set(example_ids) - set(by_id))
        if unknown_ids:
            raise ValueError(f"Unknown claim example ID(s): {', '.join(unknown_ids)}")
        if len(set(example_ids)) != len(example_ids):
            raise ValueError("Claim example IDs must be unique")
        examples = [by_id[example_id] for example_id in example_ids]
    if limit is not None:
        examples = examples[:limit]
    if not examples:
        raise ValueError("No claim examples selected")
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing verifier results: {output_path}"
        )
    rows = []
    batch_latencies = []
    started = time.perf_counter()
    for offset in range(0, len(examples), batch_size):
        batch = examples[offset:offset + batch_size]
        batch_started = time.perf_counter()
        try:
            batch_result = await verify_claim_batch(
                batch,
                model=model,
                timeout_seconds=timeout_seconds,
            )
            elapsed = batch_result["execution_time_seconds"]
            batch_latencies.append(elapsed)
            predictions = {
                prediction["id"]: prediction
                for prediction in batch_result["results"]
            }
            if set(predictions) != {example["id"] for example in batch}:
                raise ValueError("Verifier batch results do not match input IDs")
            for example in batch:
                prediction = predictions[example["id"]]
                rows.append(_result_row(
                    example,
                    prediction,
                    "completed",
                    elapsed / len(batch) if batch else 0.0,
                ))
        except (httpx.TimeoutException, TimeoutError) as error:
            elapsed = round(time.perf_counter() - batch_started, 3)
            batch_latencies.append(elapsed)
            logger.exception("Verifier timed out for batch starting at %s", offset)
            for example in batch:
                rows.append(_result_row(
                    example,
                    None,
                    "timeout",
                    elapsed / len(batch) if batch else 0.0,
                    f"{type(error).__name__}: {error}",
                    getattr(error, "audit_record", None),
                ))
        except Exception as error:
            elapsed = round(time.perf_counter() - batch_started, 3)
            batch_latencies.append(elapsed)
            logger.exception("Verifier failed for batch starting at %s", offset)
            for example in batch:
                rows.append(_result_row(
                    example,
                    None,
                    "failed",
                    elapsed / len(batch) if batch else 0.0,
                    f"{type(error).__name__}: {error}",
                    getattr(error, "audit_record", None),
                ))
        payload = {
            "model": model,
            "timeout_seconds": timeout_seconds,
            "batch_size": batch_size,
            "annotation_status": dataset["annotation_status"],
            "is_human_adjudicated": dataset.get("human_adjudicated", False) is True,
            "metrics": classification_metrics(rows, dataset["annotation_status"]),
            "latency": {
                "total_verification_seconds": round(time.perf_counter() - started, 3),
                "completed_example_count": sum(
                    row["verification_status"] == "completed" for row in rows
                ),
                "mean_batch_latency_seconds": (
                    sum(batch_latencies) / len(batch_latencies)
                    if batch_latencies
                    else None
                ),
                "answer_generation_latency_seconds": None,
            },
            "results": rows,
        }
        _write_results(output_path, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the local claim verifier against a provisional or adjudicated label set."
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "verifier_evaluation.json")
    parser.add_argument(
        "--model",
        default=os.getenv("CLAIM_VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("CLAIM_VERIFIER_TIMEOUT", "180")),
    )
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument(
        "--example-id",
        action="append",
        help="Evaluate a specific claim ID; may be supplied more than once.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N examples for an initial smoke test.",
    )
    return parser.parse_args(argv)


async def _main(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be greater than zero")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be greater than zero")
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero")
    dataset = load_claim_dataset(args.dataset)
    return await evaluate_dataset(
        dataset=dataset,
        output_path=args.output,
        model=args.model,
        timeout_seconds=args.timeout,
        batch_size=args.batch_size,
        limit=args.limit,
        example_ids=args.example_id,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    arguments = parse_args()
    output = asyncio.run(_main(arguments))
    print(json.dumps({
        "model": output["model"],
        "annotation_status": output["annotation_status"],
        "metrics": output["metrics"],
        "latency": output["latency"],
        "output": str(arguments.output),
    }, indent=2, ensure_ascii=False))
