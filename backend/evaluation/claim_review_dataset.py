import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


EVALUATION_DIR = Path(__file__).resolve().parent
REVIEW_DATASET_PATH = EVALUATION_DIR / "claim_verification_review.json"
SOURCE_DATASET_PATH = EVALUATION_DIR / "claim_verification_dataset.json"
DEFAULT_EXPORT_PATH = (
    EVALUATION_DIR / "reviewed_datasets" / "claim_verification_adjudicated.json"
)
RESULTS_DIR = EVALUATION_DIR / "results"
VERDICTS = {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"}
AUDIT_STATUSES = {"adjudication_ready", "needs_human_adjudication"}
CASE_CLASSIFICATIONS = {
    "adjudication_candidate",
    "ambiguous",
    "evidence_mapping_issue",
    "synthetic_challenge",
}
MAPPING_STATUSES = {"mapped", "unmapped", "uncited"}
REVIEW_STATUSES = {
    "PENDING",
    "APPROVED",
    "REJECTED",
    "NEEDS_DISCUSSION",
    "INSUFFICIENT_EVIDENCE",
}
RESOLVED_REVIEW_STATUSES = {"APPROVED", "REJECTED"}
EVIDENCE_RELATIONS = {
    "supports",
    "contradicts",
    "does_not_establish",
    "partial",
    "unavailable",
}
SOURCE_ID_PATTERN = re.compile(r"S[1-5]\Z")
ANSWER_CITATION_PATTERN = re.compile(r"\[(S[1-5])\]")
DECISION_ACTIONS = {
    "APPROVED": "APPROVE",
    "REJECTED": "REJECT",
    "NEEDS_DISCUSSION": "NEEDS_DISCUSSION",
    "INSUFFICIENT_EVIDENCE": "INSUFFICIENT_EVIDENCE",
}


def _aggregate_review_status(statuses: list[str]) -> str:
    if not statuses or "PENDING" in statuses:
        return "PENDING"
    if "NEEDS_DISCUSSION" in statuses:
        return "NEEDS_DISCUSSION"
    if "INSUFFICIENT_EVIDENCE" in statuses:
        return "INSUFFICIENT_EVIDENCE"
    if "REJECTED" in statuses:
        return "REJECTED"
    return "APPROVED"


def refresh_review_status_summaries(review_dataset: dict[str, Any]) -> None:
    """Refresh aggregate statuses only; this never changes a claim decision."""
    all_claim_statuses = []
    for example in review_dataset.get("examples", []):
        claims = example.get("claims", [])
        statuses = [
            claim.get("review_status", "PENDING")
            for claim in claims
            if isinstance(claim, dict)
        ]
        example["review_status"] = _aggregate_review_status(statuses)
        all_claim_statuses.extend(statuses)
    review_dataset["review_status"] = _aggregate_review_status(all_claim_statuses)


def _validate_source_ids(
    source_ids: Any,
    prefix: str,
    errors: list[str],
) -> set[str]:
    if not isinstance(source_ids, list):
        errors.append(f"{prefix} must be a list.")
        return set()
    valid_ids = set()
    for source_id in source_ids:
        if not isinstance(source_id, str) or not SOURCE_ID_PATTERN.fullmatch(source_id):
            errors.append(f"{prefix} contains invalid source ID {source_id!r}.")
        else:
            if source_id in valid_ids:
                errors.append(f"{prefix} contains duplicate source ID {source_id}.")
            valid_ids.add(source_id)
    return valid_ids


def _validate_evidence_records(
    records: Any,
    *,
    prefix: str,
    evidence_by_source: dict[str, dict[str, Any]],
    cited_source_ids: set[str],
    errors: list[str],
) -> set[str]:
    if not isinstance(records, list):
        errors.append(f"{prefix} must be a list.")
        return set()
    relations = set()
    for index, record in enumerate(records):
        record_prefix = f"{prefix}[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{record_prefix} must be an object.")
            continue
        source_id = record.get("source_id")
        relation = record.get("relation")
        quote = record.get("quote")
        note = record.get("note")

        if not isinstance(source_id, str) or not SOURCE_ID_PATTERN.fullmatch(source_id):
            errors.append(f"{record_prefix} has invalid source ID {source_id!r}.")
        elif source_id not in cited_source_ids:
            errors.append(f"{record_prefix} source ID is not cited by the claim.")
        if isinstance(relation, str):
            relations.add(relation)
        if not isinstance(relation, str) or relation not in EVIDENCE_RELATIONS:
            errors.append(f"{record_prefix} has invalid relation {relation!r}.")
        if not isinstance(note, str) or not note.strip():
            errors.append(f"{record_prefix} needs a non-empty note.")

        evidence = evidence_by_source.get(source_id) if isinstance(source_id, str) else None
        if evidence is None:
            errors.append(f"{record_prefix} references an evidence source that does not exist.")
        if relation == "unavailable":
            if quote is not None:
                errors.append(f"{record_prefix} unavailable evidence must not have a quote.")
            continue
        if not isinstance(quote, str) or not quote:
            errors.append(f"{record_prefix} needs an exact evidence quote.")
            continue
        if evidence is None or quote not in evidence.get("text", ""):
            errors.append(f"{record_prefix} quote is not exact source evidence.")
    return relations


def _validate_decision_timestamp(value: Any, prefix: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{prefix} needs a reviewed_at timestamp.")
        return
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"{prefix} reviewed_at must be an ISO 8601 timestamp.")
        return
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append(f"{prefix} reviewed_at must include a timezone.")


def _validate_reviewer_decision(
    claim: dict[str, Any],
    *,
    prefix: str,
    status: Any,
    expected_verdict: Any,
    evidence_by_source: dict[str, dict[str, Any]],
    cited_source_ids: set[str],
    errors: list[str],
) -> None:
    decision = claim.get("reviewer_decision")
    if status == "PENDING":
        if decision is not None:
            errors.append(f"{prefix} pending claim must not have a reviewer decision.")
        return
    if not isinstance(decision, dict):
        errors.append(f"{prefix} requires an explicit reviewer_decision.")
        return

    expected_action = DECISION_ACTIONS.get(status)
    if expected_action is None:
        errors.append(f"{prefix} has invalid review status {status!r}.")
    elif decision.get("action") != expected_action:
        errors.append(f"{prefix} reviewer action must be {expected_action}.")

    verdict = decision.get("verdict")
    if status in RESOLVED_REVIEW_STATUSES:
        if not isinstance(verdict, str) or verdict not in VERDICTS:
            errors.append(f"{prefix} resolved reviewer decision needs a valid verdict.")
        elif status == "APPROVED" and verdict != expected_verdict:
            errors.append(f"{prefix} approved verdict must match the expected verdict.")
        elif status == "REJECTED" and verdict == expected_verdict:
            errors.append(f"{prefix} rejected decision must correct the expected verdict.")
    elif verdict is not None:
        errors.append(
            f"{prefix} unresolved review status must not set a semantic verdict."
        )

    reviewer = decision.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        errors.append(f"{prefix} reviewer decision needs a reviewer identity.")
    _validate_decision_timestamp(decision.get("reviewed_at"), prefix, errors)
    for field in ("rationale", "notes"):
        value = decision.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{prefix} reviewer decision needs non-empty {field}.")

    relations = _validate_evidence_records(
        decision.get("evidence"),
        prefix=f"{prefix} reviewer evidence",
        evidence_by_source=evidence_by_source,
        cited_source_ids=cited_source_ids,
        errors=errors,
    )
    if isinstance(verdict, str) and verdict in {"SUPPORTED", "CONTRADICTED"}:
        required_relation = "supports" if verdict == "SUPPORTED" else "contradicts"
        if required_relation not in relations:
            errors.append(
                f"{prefix} reviewer verdict {verdict} needs {required_relation} evidence."
            )


def validate_review_dataset(
    review_dataset: Any,
    source_dataset: Any,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(review_dataset, dict):
        return ["Review dataset must be a JSON object."]
    if not isinstance(source_dataset, dict):
        return ["Source dataset must be a JSON object."]
    source_examples = source_dataset.get("examples")
    if not isinstance(source_examples, list):
        return ["Source dataset must contain an examples list."]
    if source_dataset.get("annotation_status") != "assistant_authored_unreviewed":
        errors.append("Source dataset must remain disclosed as assistant-authored and unreviewed.")
    if review_dataset.get("source_annotation_status") != "assistant_authored_unreviewed":
        errors.append("Source annotation status must disclose assistant-authored labels.")
    if review_dataset.get("annotation_status") != "human_review_worksheet":
        errors.append("Review worksheet must remain distinct from an adjudicated dataset.")
    if review_dataset.get("human_adjudicated") is not False:
        errors.append("Review worksheet must not claim human adjudication.")
    if review_dataset.get("source_dataset") != SOURCE_DATASET_PATH.name:
        errors.append("Review worksheet must identify the unchanged source dataset.")

    examples = review_dataset.get("examples")
    if not isinstance(examples, list) or not examples:
        return errors + ["Review worksheet must contain a non-empty examples list."]

    source_by_id: dict[str, dict[str, Any]] = {}
    for source_index, source_example in enumerate(source_examples):
        if not isinstance(source_example, dict):
            errors.append(f"Source example at index {source_index} must be an object.")
            continue
        source_id = source_example.get("id")
        if not isinstance(source_id, str) or not source_id:
            errors.append(f"Source example at index {source_index} needs an id.")
        elif source_id in source_by_id:
            errors.append(f"Source dataset contains duplicate id {source_id!r}.")
        else:
            source_by_id[source_id] = source_example

    seen_example_ids: set[str] = set()
    seen_claim_ids: set[str] = set()
    reviewed_source_ids: set[str] = set()
    all_claim_statuses: list[str] = []

    for index, example in enumerate(examples):
        prefix = f"Review example at index {index}"
        if not isinstance(example, dict):
            errors.append(f"{prefix} must be an object.")
            continue
        example_id = example.get("id")
        if not isinstance(example_id, str) or not example_id.strip():
            errors.append(f"{prefix} must have a non-empty id.")
            example_id = f"index-{index}"
        elif example_id in seen_example_ids:
            errors.append(f"Duplicate review example id {example_id!r}.")
        else:
            seen_example_ids.add(example_id)

        origin = example.get("origin")
        if origin == "source_dataset":
            source_example_id = example.get("source_example_id")
            source_record = (
                source_by_id.get(source_example_id)
                if isinstance(source_example_id, str)
                else None
            )
            if source_record is None:
                errors.append(
                    f"{prefix} references unknown source example {source_example_id!r}."
                )
            else:
                if source_example_id in reviewed_source_ids:
                    errors.append(f"Source example {source_example_id!r} appears more than once.")
                reviewed_source_ids.add(source_example_id)
                provisional = example.get("source_provisional_label")
                if not isinstance(provisional, dict):
                    errors.append(f"{prefix} needs its separate source provisional label.")
                else:
                    if provisional.get("verdict") != source_record.get("expected_verdict"):
                        errors.append(f"{prefix} source provisional verdict differs from source.")
                    if provisional.get("rationale") != source_record.get("explanation"):
                        errors.append(f"{prefix} source provisional rationale differs from source.")
                if example.get("source_claim") != source_record.get("claim"):
                    errors.append(f"{prefix} source claim differs from the original dataset.")
                if example.get("source_cited_source_ids") != source_record.get("cited_source_ids"):
                    errors.append(f"{prefix} source citations differ from the original dataset.")
                if example.get("source_evidence") != source_record.get("evidence"):
                    errors.append(f"{prefix} source evidence differs from the original dataset.")
                if example.get("original_answer") is not None:
                    errors.append(f"{prefix} must not invent an original answer.")
            original_answer_note = example.get("original_answer_note")
            if not isinstance(original_answer_note, str) or not original_answer_note.strip():
                errors.append(f"{prefix} must explain the absent original answer.")
            if example.get("challenge_answer") is not None:
                errors.append(f"{prefix} source example must not include challenge_answer.")
            answer_or_claim = example.get("source_claim")
        elif origin == "synthetic_challenge":
            if example.get("source_example_id") is not None:
                errors.append(f"{prefix} synthetic challenge must not claim a source ID.")
            if example.get("source_provisional_label") is not None:
                errors.append(f"{prefix} synthetic challenge must not claim a source label.")
            if example.get("source_claim") is not None:
                errors.append(f"{prefix} synthetic challenge must not claim source text.")
            if example.get("original_answer") is not None:
                errors.append(f"{prefix} synthetic challenge is not a historical answer.")
            challenge_answer = example.get("challenge_answer")
            if not isinstance(challenge_answer, str) or not challenge_answer.strip():
                errors.append(f"{prefix} needs explicit synthetic challenge text.")
                answer_or_claim = None
            else:
                answer_or_claim = challenge_answer
                parsed_citations = list(dict.fromkeys(
                    ANSWER_CITATION_PATTERN.findall(challenge_answer)
                ))
                if parsed_citations != example.get("source_cited_source_ids"):
                    errors.append(
                        f"{prefix} source citations must match challenge answer citations."
                    )
            original_answer_note = example.get("original_answer_note")
            if not isinstance(original_answer_note, str) or not original_answer_note.strip():
                errors.append(f"{prefix} must disclose synthetic answer provenance.")
        else:
            errors.append(f"{prefix} has invalid origin {origin!r}.")
            answer_or_claim = None

        audit_status = example.get("audit_status")
        if not isinstance(audit_status, str) or audit_status not in AUDIT_STATUSES:
            errors.append(f"{prefix} has invalid audit_status {audit_status!r}.")
        ambiguities = example.get("ambiguities")
        if not isinstance(ambiguities, list) or any(
            not isinstance(item, str) or not item.strip() for item in ambiguities
        ):
            errors.append(f"{prefix} ambiguities must be a list of non-empty strings.")
        elif audit_status == "needs_human_adjudication" and not ambiguities:
            errors.append(f"{prefix} needs an ambiguity note for human adjudication.")

        case_classification = example.get("case_classification")
        if not isinstance(case_classification, str) or case_classification not in CASE_CLASSIFICATIONS:
            errors.append(f"{prefix} has invalid case_classification.")
        elif origin == "synthetic_challenge":
            if case_classification != "synthetic_challenge":
                errors.append(f"{prefix} synthetic case must retain its synthetic classification.")
        elif case_classification == "ambiguous":
            if audit_status != "needs_human_adjudication" or not ambiguities:
                errors.append(f"{prefix} ambiguous classification needs an ambiguity note.")
        elif case_classification == "evidence_mapping_issue":
            if audit_status != "needs_human_adjudication" or not any(
                claim.get("source_mapping_status") == "unmapped"
                for claim in example.get("claims", [])
                if isinstance(claim, dict)
            ):
                errors.append(
                    f"{prefix} evidence mapping issue must retain an unmapped citation."
                )

        source_citations = _validate_source_ids(
            example.get("source_cited_source_ids"),
            f"{prefix} source citations",
            errors,
        )
        source_evidence = example.get("source_evidence")
        evidence_by_source: dict[str, dict[str, Any]] = {}
        if not isinstance(source_evidence, list):
            errors.append(f"{prefix} source_evidence must be a list.")
            source_evidence = []
        for evidence_index, evidence in enumerate(source_evidence):
            evidence_prefix = f"{prefix} source_evidence[{evidence_index}]"
            if not isinstance(evidence, dict):
                errors.append(f"{evidence_prefix} must be an object.")
                continue
            source_id = evidence.get("source_id")
            if not isinstance(source_id, str) or not SOURCE_ID_PATTERN.fullmatch(source_id):
                errors.append(f"{evidence_prefix} has invalid source ID {source_id!r}.")
                continue
            if source_id in evidence_by_source:
                errors.append(f"{prefix} repeats evidence source {source_id}.")
            evidence_by_source[source_id] = evidence
            if not isinstance(evidence.get("text"), str) or not evidence["text"].strip():
                errors.append(f"{evidence_prefix} needs non-empty evidence text.")
            if not isinstance(evidence.get("document_id"), str) or not evidence[
                "document_id"
            ].strip():
                errors.append(f"{evidence_prefix} needs a document_id.")

        claims = example.get("claims")
        if not isinstance(claims, list) or not claims:
            errors.append(f"{prefix} must contain at least one atomic claim.")
            continue
        claim_statuses: list[str] = []
        for claim_index, claim in enumerate(claims):
            claim_prefix = f"{prefix} claim at index {claim_index}"
            if not isinstance(claim, dict):
                errors.append(f"{claim_prefix} must be an object.")
                continue
            claim_id = claim.get("id")
            if not isinstance(claim_id, str) or not claim_id.strip():
                errors.append(f"{claim_prefix} must have a non-empty id.")
            elif claim_id in seen_claim_ids:
                errors.append(f"Duplicate review claim id {claim_id!r}.")
            else:
                seen_claim_ids.add(claim_id)

            text = claim.get("text")
            segment = claim.get("original_answer_segment")
            segment_source = claim.get("original_answer_segment_source")
            expected_segment_source = (
                "source_claim" if origin == "source_dataset" else "challenge_answer"
            )
            if not isinstance(text, str) or not text.strip():
                errors.append(f"{claim_prefix} needs non-empty atomic claim text.")
            if not isinstance(segment, str) or not segment.strip():
                errors.append(f"{claim_prefix} needs an original answer segment.")
            elif not isinstance(answer_or_claim, str) or segment not in answer_or_claim:
                errors.append(f"{claim_prefix} answer segment is not in its recorded origin.")
            if segment_source != expected_segment_source:
                errors.append(f"{claim_prefix} has invalid answer segment provenance.")

            expected_verdict = claim.get("expected_verdict")
            if not isinstance(expected_verdict, str) or expected_verdict not in VERDICTS:
                errors.append(f"{claim_prefix} has invalid expected verdict.")
            if claim.get("expected_verdict_provenance") != "assistant_proposed_unreviewed":
                errors.append(f"{claim_prefix} must disclose the expected verdict as provisional.")

            cited_source_ids = _validate_source_ids(
                claim.get("cited_source_ids"),
                f"{claim_prefix} citations",
                errors,
            )
            if not cited_source_ids.issubset(source_citations):
                errors.append(f"{claim_prefix} uses a source not cited by its answer.")

            mapping_status = claim.get("source_mapping_status")
            if not isinstance(mapping_status, str) or mapping_status not in MAPPING_STATUSES:
                errors.append(f"{claim_prefix} has invalid source_mapping_status.")
            elif mapping_status == "mapped":
                if not cited_source_ids or not cited_source_ids.issubset(evidence_by_source):
                    errors.append(f"{claim_prefix} mapped citations need matching evidence.")
            elif mapping_status == "unmapped":
                if not cited_source_ids or cited_source_ids.issubset(evidence_by_source):
                    errors.append(f"{claim_prefix} unmapped status needs a missing source.")
                if expected_verdict != "UNCERTAIN":
                    errors.append(f"{claim_prefix} unmapped citation must expect UNCERTAIN.")
            elif mapping_status == "uncited":
                if cited_source_ids:
                    errors.append(f"{claim_prefix} marked uncited must have no citations.")
                if expected_verdict != "UNCERTAIN":
                    errors.append(f"{claim_prefix} uncited claim must expect UNCERTAIN.")

            proposal_relations = _validate_evidence_records(
                claim.get("evidence_review"),
                prefix=f"{claim_prefix} proposed evidence",
                evidence_by_source=evidence_by_source,
                cited_source_ids=cited_source_ids,
                errors=errors,
            )
            if isinstance(expected_verdict, str) and expected_verdict in {
                "SUPPORTED",
                "CONTRADICTED",
            }:
                required = "supports" if expected_verdict == "SUPPORTED" else "contradicts"
                if required not in proposal_relations:
                    errors.append(f"{claim_prefix} expected verdict needs {required} evidence.")

            status = claim.get("review_status")
            if not isinstance(status, str) or status not in REVIEW_STATUSES:
                errors.append(f"{claim_prefix} has invalid review_status {status!r}.")
                status = "PENDING"
            claim_statuses.append(status)
            _validate_reviewer_decision(
                claim,
                prefix=claim_prefix,
                status=status,
                expected_verdict=expected_verdict,
                evidence_by_source=evidence_by_source,
                cited_source_ids=cited_source_ids,
                errors=errors,
            )
            rationale = claim.get("rationale")
            if not isinstance(rationale, str) or not rationale.strip():
                errors.append(f"{claim_prefix} needs its proposed adjudication rationale.")
            claim_ambiguities = claim.get("ambiguities")
            if not isinstance(claim_ambiguities, list) or any(
                not isinstance(item, str) or not item.strip()
                for item in claim_ambiguities
            ):
                errors.append(f"{claim_prefix} ambiguities must be a list of strings.")

        expected_example_status = _aggregate_review_status(claim_statuses)
        if example.get("review_status") != expected_example_status:
            errors.append(
                f"{prefix} review_status must summarize its claim statuses as "
                f"{expected_example_status}."
            )
        all_claim_statuses.extend(claim_statuses)

    missing_source_ids = set(source_by_id) - reviewed_source_ids
    if missing_source_ids:
        errors.append(
            "Review worksheet is missing source examples: "
            + ", ".join(sorted(missing_source_ids))
            + "."
        )
    if reviewed_source_ids - set(source_by_id):
        errors.append("Review worksheet has unknown source examples.")
    expected_dataset_status = _aggregate_review_status(all_claim_statuses)
    if review_dataset.get("review_status") != expected_dataset_status:
        errors.append(
            "Review worksheet review_status must summarize all claims as "
            f"{expected_dataset_status}."
        )
    return errors


def load_review_dataset(
    review_path: Path = REVIEW_DATASET_PATH,
    source_path: Path = SOURCE_DATASET_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with review_path.open(encoding="utf-8") as file:
        review_dataset = json.load(file)
    with source_path.open(encoding="utf-8") as file:
        source_dataset = json.load(file)
    errors = validate_review_dataset(review_dataset, source_dataset)
    if errors:
        raise ValueError("Review dataset validation failed:\n- " + "\n- ".join(errors))
    return review_dataset, source_dataset


def build_reviewed_dataset(
    review_dataset: dict[str, Any],
    source_dataset: dict[str, Any],
    review_worksheet_name: str = REVIEW_DATASET_PATH.name,
) -> dict[str, Any]:
    errors = validate_review_dataset(review_dataset, source_dataset)
    if errors:
        raise ValueError("Review dataset validation failed:\n- " + "\n- ".join(errors))

    unresolved = [
        claim["id"]
        for example in review_dataset["examples"]
        for claim in example["claims"]
        if claim["review_status"] not in RESOLVED_REVIEW_STATUSES
    ]
    if unresolved:
        raise ValueError(
            "Cannot export a reviewed dataset while claims are pending or unresolved: "
            + ", ".join(unresolved)
        )

    exported_examples = []
    for example in review_dataset["examples"]:
        for claim in example["claims"]:
            decision = claim["reviewer_decision"]
            cited_ids = set(claim["cited_source_ids"])
            evidence = [
                item
                for item in example["source_evidence"]
                if item["source_id"] in cited_ids
            ]
            exported_examples.append(
                {
                    "id": claim["id"],
                    "scenario": example.get("scenario"),
                    "claim": claim["text"],
                    "original_answer_segment": claim["original_answer_segment"],
                    "cited_source_ids": claim["cited_source_ids"],
                    "evidence": evidence,
                    "expected_verdict": decision["verdict"],
                    "human_verdict": decision["verdict"],
                    "explanation": decision["rationale"],
                    "provisional_labels": {
                        "source_example_verdict": (
                            example["source_provisional_label"]["verdict"]
                            if example["source_provisional_label"]
                            else None
                        ),
                        "atomic_expected_verdict": claim["expected_verdict"],
                    },
                    "review_status": claim["review_status"],
                    "reviewer": decision["reviewer"],
                    "reviewed_at": decision["reviewed_at"],
                    "reviewer_notes": decision["notes"],
                    "reviewer_evidence": decision["evidence"],
                }
            )
    return {
        "schema_version": 1,
        "dataset_id": "batch10-claim-verification-human-adjudicated",
        "annotation_status": "human_adjudicated",
        "human_adjudicated": True,
        "source_dataset": review_dataset["source_dataset"],
        "source_review_worksheet": review_worksheet_name,
        "annotation_note": (
            "Each expected_verdict is the explicit reviewer decision. Original "
            "assistant-authored provisional labels are retained separately in "
            "provisional_labels and are not used as ground truth."
        ),
        "examples": exported_examples,
    }


def export_reviewed_dataset(
    review_dataset: dict[str, Any],
    source_dataset: dict[str, Any],
    output_path: Path,
    review_path: Path = REVIEW_DATASET_PATH,
) -> Path:
    resolved_output = output_path.resolve()
    protected_paths = {review_path.resolve(), SOURCE_DATASET_PATH.resolve()}
    if resolved_output in protected_paths:
        raise ValueError("Export path must not overwrite a source or review worksheet.")
    try:
        resolved_output.relative_to(RESULTS_DIR.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("Reviewed datasets must not be written under historical results.")

    exported = build_reviewed_dataset(
        review_dataset,
        source_dataset,
        review_worksheet_name=review_path.name,
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(exported, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return resolved_output


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate or export the Batch 10 claim-review worksheet."
    )
    parser.add_argument("--review", type=Path, default=REVIEW_DATASET_PATH)
    parser.add_argument("--source", type=Path, default=SOURCE_DATASET_PATH)
    parser.add_argument(
        "--export-reviewed",
        type=Path,
        help="Export only when every claim has an explicit resolved human decision.",
    )
    arguments = parser.parse_args(argv)
    review_dataset = _load_json(arguments.review)
    source_dataset = _load_json(arguments.source)
    errors = validate_review_dataset(review_dataset, source_dataset)
    if errors:
        raise SystemExit("Review dataset validation failed:\n- " + "\n- ".join(errors))

    if arguments.export_reviewed:
        output_path = export_reviewed_dataset(
            review_dataset,
            source_dataset,
            arguments.export_reviewed,
            review_path=arguments.review,
        )
        print(f"Human-adjudicated dataset exported to {output_path}.")
        return 0

    claim_status_counts = Counter(
        claim["review_status"]
        for example in review_dataset["examples"]
        for claim in example["claims"]
    )
    print(
        f"Review worksheet valid: {len(review_dataset['examples'])} examples, "
        f"{sum(claim_status_counts.values())} claims. "
        f"Claim statuses: {dict(sorted(claim_status_counts.items()))}. "
        "This worksheet is not a human-adjudicated dataset."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
