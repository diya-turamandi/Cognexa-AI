import argparse
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import SessionLocal
from app.models import Document

DATASET_PATH = Path(__file__).resolve().with_name("dataset.json")
ALLOWED_METRICS = {
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
}


CATEGORIES = {
    "direct_factual",
    "summary",
    "multi_chunk",
    "cross_document",
    "reasoning",
    "unanswerable",
    "specific_detail",
}
UNANSWERABLE_REFERENCE_METRICS = {"context_precision", "context_recall"}


def _normalized_question(question: str) -> str:
    return re.sub(r"\W+", " ", question.casefold()).strip()


def validate_dataset(
    dataset: Any,
    available_documents: dict[str, dict[str, Any]],
) -> list[str]:
    errors = []
    if not isinstance(dataset, list):
        return ["Dataset must be a JSON list."]

    seen_ids = set()
    seen_questions: list[tuple[str, str]] = []
    for index, item in enumerate(dataset):
        prefix = f"Question at index {index}"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be an object.")
            continue

        question_id = item.get("id")
        if not isinstance(question_id, str) or not question_id.strip():
            errors.append(f"{prefix} must have a non-empty id.")
        elif question_id in seen_ids:
            errors.append(f"Duplicate question id: {question_id}.")
        else:
            seen_ids.add(question_id)

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{prefix} ({question_id}) must have a non-empty question.")
        else:
            normalized = _normalized_question(question)
            for other_id, other_question in seen_questions:
                ratio = SequenceMatcher(
                    None,
                    normalized,
                    other_question,
                    autojunk=False,
                ).ratio()
                if normalized == other_question or (
                    min(len(normalized), len(other_question)) >= 18
                    and ratio >= 0.92
                ):
                    errors.append(
                        f"Question {question_id} duplicates or closely resembles "
                        f"question {other_id}."
                    )
                    break
            seen_questions.append((question_id or f"index-{index}", normalized))

        answer_type = item.get("answer_type")
        ground_truth = item.get("ground_truth")
        if "ground_truth" not in item:
            errors.append(f"Question {question_id} must include ground_truth.")
        if answer_type not in {"answerable", "unanswerable"}:
            errors.append(
                f"Question {question_id} has invalid answer_type: {answer_type!r}."
            )
        elif answer_type == "answerable":
            if not isinstance(ground_truth, str) or not ground_truth.strip():
                errors.append(
                    f"Answerable question {question_id} needs a non-empty ground_truth."
                )
        elif ground_truth is not None:
            errors.append(
                f"Unanswerable question {question_id} must have ground_truth set to null."
            )

        category = item.get("category")
        if category not in CATEGORIES:
            errors.append(
                f"Question {question_id} has invalid category: {category!r}."
            )
        category_reason = item.get("category_reason")
        if not isinstance(category_reason, str) or not category_reason.strip():
            errors.append(f"Question {question_id} needs a category_reason.")

        exclusions = item.get("metric_exclusions", {})
        if not isinstance(exclusions, dict):
            errors.append(f"Question {question_id} metric_exclusions must be an object.")
            exclusions = {}
        for metric, reason in exclusions.items():
            if metric not in ALLOWED_METRICS:
                errors.append(
                    f"Question {question_id} excludes unknown metric {metric!r}."
                )
            if not isinstance(reason, str) or not reason.strip():
                errors.append(
                    f"Question {question_id} needs a reason for excluding {metric}."
                )
        if answer_type == "unanswerable":
            missing_reference_exclusions = (
                UNANSWERABLE_REFERENCE_METRICS - set(exclusions)
            )
            if missing_reference_exclusions:
                errors.append(
                    f"Unanswerable question {question_id} must exclude reference-based "
                    f"metrics: {', '.join(sorted(missing_reference_exclusions))}."
                )
            if "faithfulness" in exclusions or "answer_relevancy" in exclusions:
                errors.append(
                    f"Unanswerable question {question_id} should retain reference-free "
                    "faithfulness and answer relevancy metrics."
                )

        source_documents = item.get("source_documents")
        if not isinstance(source_documents, list) or not source_documents:
            errors.append(f"Question {question_id} needs source_documents.")
            continue

        source_ids = []
        for source_index, source in enumerate(source_documents):
            source_prefix = (
                f"Question {question_id} source_documents[{source_index}]"
            )
            if not isinstance(source, dict):
                errors.append(f"{source_prefix} must be an object.")
                continue
            document_id = source.get("document_id")
            filename = source.get("filename")
            pages = source.get("pages")
            if not isinstance(document_id, str) or not document_id.strip():
                errors.append(f"{source_prefix} needs a document_id.")
                continue
            source_ids.append(document_id)
            document = available_documents.get(document_id)
            if document is None:
                errors.append(
                    f"{source_prefix} references unavailable document {document_id}."
                )
                continue
            if document.get("status") != "processed":
                errors.append(
                    f"{source_prefix} references document {document_id} that is not processed."
                )
            if filename != document.get("filename"):
                errors.append(
                    f"{source_prefix} filename does not match document {document_id}."
                )
            page_count = document.get("page_count")
            if not isinstance(pages, list) or not pages:
                errors.append(f"{source_prefix} needs at least one source page.")
                continue
            valid_pages = [
                page
                for page in pages
                if type(page) is int and page >= 1
            ]
            if len(set(valid_pages)) != len(valid_pages):
                errors.append(f"{source_prefix} contains duplicate page numbers.")
            for page in pages:
                if type(page) is not int or page < 1:
                    errors.append(f"{source_prefix} has invalid page number {page!r}.")
                elif isinstance(page_count, int) and page > page_count:
                    errors.append(
                        f"{source_prefix} page {page} exceeds document page count "
                        f"{page_count}."
                    )

        if len(set(source_ids)) != len(source_ids):
            errors.append(f"Question {question_id} repeats a source document.")
        primary_document_id = item.get("document_id")
        if source_ids and primary_document_id != source_ids[0]:
            errors.append(
                f"Question {question_id} document_id must match its first source document."
            )
        if category == "cross_document" and len(set(source_ids)) < 2:
            errors.append(
                f"Cross-document question {question_id} must reference multiple documents."
            )
        if category != "cross_document" and len(set(source_ids)) != 1:
            errors.append(
                f"Non-cross-document question {question_id} must reference one document."
            )
        if (
            "id" not in item
            or "question" not in item
            or "ground_truth" not in item
            or "document_id" not in item
            or not source_ids
        ):
            errors.append(
                f"Question {question_id} is missing fields required by the evaluation runner."
            )

    return errors


def _load_available_documents() -> dict[str, dict[str, Any]]:
    db = SessionLocal()
    try:
        documents = db.query(Document).all()
        return {
            document.id: {
                "filename": document.filename,
                "page_count": document.page_count,
                "status": document.status,
            }
            for document in documents
        }
    finally:
        db.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the RAG evaluation dataset against processed documents."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Dataset JSON file (defaults to evaluation/dataset.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_args(argv)
    with open(arguments.dataset, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    errors = validate_dataset(dataset, _load_available_documents())
    if errors:
        raise SystemExit("Dataset validation failed:\n- " + "\n- ".join(errors))

    counts = Counter(item["category"] for item in dataset)
    answerable = sum(item["answer_type"] == "answerable" for item in dataset)
    unanswerable = len(dataset) - answerable
    print(
        f"Dataset valid: {len(dataset)} questions "
        f"({answerable} answerable, {unanswerable} unanswerable)."
    )
    for category in sorted(CATEGORIES):
        print(f"{category}: {counts[category]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
