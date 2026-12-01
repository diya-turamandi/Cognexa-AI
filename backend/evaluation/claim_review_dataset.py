import argparse
import json
import os
import re
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EVALUATION_DIR = Path(__file__).resolve().parent
REVIEW_DATASET_PATH = EVALUATION_DIR / "claim_verification_review.json"
SOURCE_DATASET_PATH = EVALUATION_DIR / "claim_verification_dataset.json"
DEFAULT_EXPORT_PATH = (
    EVALUATION_DIR / "reviewed_datasets" / "claim_verification_adjudicated.json"
)
RESULTS_DIR = EVALUATION_DIR / "results"
ANNOTATION_SCHEMA_VERSION = 2
VERDICTS = {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"}
DISPOSITIONS = {
    "SUPPORTED",
    "CONTRADICTED",
    "NOT_ENOUGH_INFORMATION",
    "NOT_APPLICABLE",
    "NEEDS_ADJUDICATION",
}
DISPOSITION_TO_VERDICT = {
    "SUPPORTED": "SUPPORTED",
    "CONTRADICTED": "CONTRADICTED",
    "NOT_ENOUGH_INFORMATION": "UNCERTAIN",
}
AUDIT_STATUSES = {"adjudication_ready", "needs_human_adjudication"}
CASE_CLASSIFICATIONS = {
    "adjudication_candidate",
    "ambiguous",
    "evidence_mapping_issue",
    "synthetic_challenge",
}
MAPPING_STATUSES = {"mapped", "unmapped", "uncited"}
ADJUDICATION_STATUSES = {
    "PENDING",
    "REVIEWED",
    "DISAGREEMENT",
    "NEEDS_ADJUDICATION",
    "RESOLVED",
}
EVIDENCE_RELATIONS = {
    "supports",
    "contradicts",
    "does_not_establish",
    "partial",
    "unavailable",
}
SOURCE_ID_PATTERN = re.compile(r"S[1-5]\Z")
ANSWER_CITATION_PATTERN = re.compile(r"\[(S[1-5])\]")


def derive_adjudication_status(claim: dict[str, Any]) -> str:
    if claim.get("adjudication") is not None:
        return "RESOLVED"
    annotations = claim.get("reviewer_annotations", [])
    if not annotations:
        return "PENDING"
    dispositions = {
        item.get("disposition")
        for item in annotations
        if isinstance(item, dict)
        and isinstance(item.get("disposition"), str)
    }
    if not dispositions:
        return "PENDING"
    if "NEEDS_ADJUDICATION" in dispositions:
        return "NEEDS_ADJUDICATION"
    if len(dispositions) > 1:
        return "DISAGREEMENT"
    return "REVIEWED"


def refresh_adjudication_summaries(review_dataset: dict[str, Any]) -> None:
    """Refresh derived status summaries without changing reviewer annotations."""
    all_statuses = []
    for example in review_dataset.get("examples", []):
        claims = example.get("claims", [])
        statuses = []
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            status = derive_adjudication_status(claim)
            claim["adjudication_status"] = status
            statuses.append(status)
        example["adjudication_status"] = _aggregate_statuses(statuses)
        all_statuses.extend(statuses)
    review_dataset["adjudication_status"] = _aggregate_statuses(all_statuses)


def _aggregate_statuses(statuses: list[str]) -> str:
    if not statuses or "PENDING" in statuses:
        return "PENDING"
    if "NEEDS_ADJUDICATION" in statuses:
        return "NEEDS_ADJUDICATION"
    if "DISAGREEMENT" in statuses:
        return "DISAGREEMENT"
    if "RESOLVED" in statuses:
        return "RESOLVED"
    return "REVIEWED"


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
        if relation == "unavailable":
            if quote is not None:
                errors.append(f"{record_prefix} unavailable evidence must not have a quote.")
            if evidence is not None:
                errors.append(
                    f"{record_prefix} marks an available source as unavailable."
                )
            continue
        if evidence is None:
            errors.append(f"{record_prefix} references an evidence source that does not exist.")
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


def _validate_reviewer_annotation(
    annotation: Any,
    *,
    prefix: str,
    evidence_by_source: dict[str, dict[str, Any]],
    cited_source_ids: set[str],
    seen_annotation_ids: set[str],
    reviewer_ids: set[str],
    errors: list[str],
) -> None:
    if not isinstance(annotation, dict):
        errors.append(f"{prefix} must be an object.")
        return
    annotation_id = annotation.get("annotation_id")
    if not isinstance(annotation_id, str) or not annotation_id.strip():
        errors.append(f"{prefix} needs a unique annotation_id.")
    elif annotation_id in seen_annotation_ids:
        errors.append(f"Duplicate reviewer annotation id {annotation_id!r}.")
    else:
        seen_annotation_ids.add(annotation_id)

    reviewer_id = annotation.get("reviewer_id")
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        errors.append(f"{prefix} needs a reviewer identity.")
    elif reviewer_id in reviewer_ids:
        errors.append(
            f"{prefix} has duplicate annotations from reviewer {reviewer_id!r}."
        )
    else:
        reviewer_ids.add(reviewer_id)
    _validate_decision_timestamp(annotation.get("reviewed_at"), prefix, errors)

    disposition = annotation.get("disposition")
    if not isinstance(disposition, str) or disposition not in DISPOSITIONS:
        errors.append(f"{prefix} has invalid disposition {disposition!r}.")
    relations = _validate_evidence_records(
        annotation.get("evidence"),
        prefix=f"{prefix} evidence",
        evidence_by_source=evidence_by_source,
        cited_source_ids=cited_source_ids,
        errors=errors,
    )
    if not isinstance(annotation.get("rationale"), str) or not annotation[
        "rationale"
    ].strip():
        errors.append(f"{prefix} needs a non-empty reviewer rationale.")

    has_support = "supports" in relations
    has_contradiction = "contradicts" in relations
    if has_support and has_contradiction and disposition != "NEEDS_ADJUDICATION":
        errors.append(
            f"{prefix} has conflicting evidence and must use NEEDS_ADJUDICATION."
        )
    if disposition == "SUPPORTED":
        required_relation = "supports"
        if has_contradiction:
            errors.append(f"{prefix} cannot be SUPPORTED with contradicting evidence.")
    elif disposition == "CONTRADICTED":
        required_relation = "contradicts"
        if has_support:
            errors.append(f"{prefix} cannot be CONTRADICTED with supporting evidence.")
    else:
        required_relation = None
        if disposition == "NOT_ENOUGH_INFORMATION" and (
            has_support or has_contradiction
        ):
            errors.append(
                f"{prefix} NOT_ENOUGH_INFORMATION evidence must not establish or "
                "contradict the complete claim."
            )
    if required_relation:
        if required_relation not in relations:
            errors.append(
                f"{prefix} disposition {disposition} needs {required_relation} evidence."
            )


def _validate_adjudication(
    adjudication: Any,
    *,
    prefix: str,
    annotations: list[dict[str, Any]],
    evidence_by_source: dict[str, dict[str, Any]],
    cited_source_ids: set[str],
    seen_adjudication_ids: set[str],
    errors: list[str],
) -> None:
    if adjudication is None:
        return
    if not isinstance(adjudication, dict):
        errors.append(f"{prefix} adjudication must be an object or null.")
        return

    dispositions = {
        item.get("disposition")
        for item in annotations
        if isinstance(item.get("disposition"), str)
    }
    if not ("NEEDS_ADJUDICATION" in dispositions or len(dispositions) > 1):
        errors.append(f"{prefix} adjudication requires a disagreement or escalation.")

    adjudication_id = adjudication.get("adjudication_id")
    if not isinstance(adjudication_id, str) or not adjudication_id.strip():
        errors.append(f"{prefix} needs an adjudication_id.")
    elif adjudication_id in seen_adjudication_ids:
        errors.append(f"Duplicate adjudication id {adjudication_id!r}.")
    else:
        seen_adjudication_ids.add(adjudication_id)
    adjudicator_id = adjudication.get("adjudicator_id")
    reviewer_ids = {
        item.get("reviewer_id")
        for item in annotations
        if isinstance(item.get("reviewer_id"), str)
    }
    if not isinstance(adjudicator_id, str) or not adjudicator_id.strip():
        errors.append(f"{prefix} needs an adjudicator identity.")
    elif adjudicator_id in reviewer_ids:
        errors.append(f"{prefix} adjudicator must be independent of the reviewers.")
    _validate_decision_timestamp(adjudication.get("adjudicated_at"), prefix, errors)

    annotation_ids = [
        item.get("annotation_id") for item in annotations
        if isinstance(item.get("annotation_id"), str)
    ]
    considered_ids = adjudication.get("review_annotation_ids")
    if (
        not isinstance(considered_ids, list)
        or any(not isinstance(item, str) for item in considered_ids)
        or set(considered_ids) != set(annotation_ids)
    ):
        errors.append(
            f"{prefix} adjudication must cite every reviewer annotation exactly."
        )
    elif len(considered_ids) != len(set(considered_ids)):
        errors.append(f"{prefix} adjudication repeats a reviewer annotation.")

    disposition = adjudication.get("disposition")
    if not isinstance(disposition, str) or disposition not in DISPOSITIONS - {
        "NEEDS_ADJUDICATION"
    }:
        errors.append(f"{prefix} adjudication has invalid or unresolved disposition.")
    if not isinstance(adjudication.get("rationale"), str) or not adjudication[
        "rationale"
    ].strip():
        errors.append(f"{prefix} adjudication needs a non-empty rationale.")

    relations = _validate_evidence_records(
        adjudication.get("evidence"),
        prefix=f"{prefix} adjudication evidence",
        evidence_by_source=evidence_by_source,
        cited_source_ids=cited_source_ids,
        errors=errors,
    )
    required_relation = {
        "SUPPORTED": "supports",
        "CONTRADICTED": "contradicts",
    }.get(disposition)
    if required_relation and required_relation not in relations:
        errors.append(
            f"{prefix} adjudication disposition {disposition} needs "
            f"{required_relation} evidence."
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
    if review_dataset.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        errors.append(
            f"Review worksheet schema_version must be {ANNOTATION_SCHEMA_VERSION}."
        )
    if review_dataset.get("annotation_schema_version") != ANNOTATION_SCHEMA_VERSION:
        errors.append(
            "Review worksheet annotation_schema_version does not match the current schema."
        )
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
    seen_annotation_ids: set[str] = set()
    seen_adjudication_ids: set[str] = set()
    reviewed_source_ids: set[str] = set()
    all_adjudication_statuses: list[str] = []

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

            annotations = claim.get("reviewer_annotations")
            if not isinstance(annotations, list):
                errors.append(f"{claim_prefix} reviewer_annotations must be a list.")
                annotations = []
            reviewer_ids: set[str] = set()
            for annotation_index, annotation in enumerate(annotations):
                _validate_reviewer_annotation(
                    annotation,
                    prefix=f"{claim_prefix} reviewer annotation {annotation_index}",
                    evidence_by_source=evidence_by_source,
                    cited_source_ids=cited_source_ids,
                    seen_annotation_ids=seen_annotation_ids,
                    reviewer_ids=reviewer_ids,
                    errors=errors,
                )
            _validate_adjudication(
                claim.get("adjudication"),
                prefix=claim_prefix,
                annotations=annotations,
                evidence_by_source=evidence_by_source,
                cited_source_ids=cited_source_ids,
                seen_adjudication_ids=seen_adjudication_ids,
                errors=errors,
            )
            status = derive_adjudication_status(claim)
            if status not in ADJUDICATION_STATUSES:
                errors.append(f"{claim_prefix} has invalid adjudication status {status!r}.")
            if claim.get("adjudication_status") != status:
                errors.append(
                    f"{claim_prefix} adjudication_status must be {status}."
                )
            claim_statuses.append(status)
            rationale = claim.get("rationale")
            if not isinstance(rationale, str) or not rationale.strip():
                errors.append(f"{claim_prefix} needs its proposed adjudication rationale.")
            claim_ambiguities = claim.get("ambiguities")
            if not isinstance(claim_ambiguities, list) or any(
                not isinstance(item, str) or not item.strip()
                for item in claim_ambiguities
            ):
                errors.append(f"{claim_prefix} ambiguities must be a list of strings.")

        expected_example_status = _aggregate_statuses(claim_statuses)
        if example.get("adjudication_status") != expected_example_status:
            errors.append(
                f"{prefix} adjudication_status must summarize its claim statuses as "
                f"{expected_example_status}."
            )
        all_adjudication_statuses.extend(claim_statuses)

    missing_source_ids = set(source_by_id) - reviewed_source_ids
    if missing_source_ids:
        errors.append(
            "Review worksheet is missing source examples: "
            + ", ".join(sorted(missing_source_ids))
            + "."
        )
    if reviewed_source_ids - set(source_by_id):
        errors.append("Review worksheet has unknown source examples.")
    expected_dataset_status = _aggregate_statuses(all_adjudication_statuses)
    if review_dataset.get("adjudication_status") != expected_dataset_status:
        errors.append(
            "Review worksheet adjudication_status must summarize all claims as "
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
        if claim["adjudication_status"] not in {"REVIEWED", "RESOLVED"}
    ]
    if unresolved:
        raise ValueError(
            "Cannot export while claims are pending, disputed, or need adjudication: "
            + ", ".join(unresolved)
        )

    exported_examples = []
    not_applicable_examples = []
    for example in review_dataset["examples"]:
        for claim in example["claims"]:
            annotations = claim["reviewer_annotations"]
            adjudication = claim["adjudication"]
            if adjudication is not None:
                disposition = adjudication["disposition"]
                rationale = adjudication["rationale"]
                final_evidence = adjudication["evidence"]
                decision_provenance = "independent_adjudicator"
                reviewer_ids = [item["reviewer_id"] for item in annotations]
                adjudicator_id = adjudication["adjudicator_id"]
            else:
                disposition = annotations[0]["disposition"]
                rationale = annotations[0]["rationale"]
                final_evidence = []
                seen_evidence = set()
                for annotation in annotations:
                    for item in annotation["evidence"]:
                        signature = (
                            item["source_id"],
                            item["relation"],
                            item.get("quote"),
                        )
                        if signature not in seen_evidence:
                            seen_evidence.add(signature)
                            final_evidence.append(item)
                decision_provenance = (
                    "single_reviewer" if len(annotations) == 1 else "reviewer_agreement"
                )
                reviewer_ids = [item["reviewer_id"] for item in annotations]
                adjudicator_id = None

            cited_ids = set(claim["cited_source_ids"])
            evidence = [
                item
                for item in example["source_evidence"]
                if item["source_id"] in cited_ids
            ]
            expected_verdict = DISPOSITION_TO_VERDICT.get(disposition)
            source_provisional_label = (
                example["source_provisional_label"]["verdict"]
                if example["source_provisional_label"]
                else None
            )
            exported_example = {
                "id": claim["id"],
                "example_id": example["id"],
                "source_example_id": example["source_example_id"],
                "claim_id": claim["id"],
                "origin": example["origin"],
                "scenario": example.get("scenario"),
                "claim": claim["text"],
                "original_answer_segment": claim["original_answer_segment"],
                "original_answer_segment_source": claim[
                    "original_answer_segment_source"
                ],
                "cited_source_ids": claim["cited_source_ids"],
                "evidence": evidence,
                "source_evidence": example["source_evidence"],
                "expected_verdict": expected_verdict,
                "human_verdict": expected_verdict,
                "reviewer_disposition": disposition,
                "explanation": rationale,
                "provisional_labels": {
                    "source_example_verdict": source_provisional_label,
                    "atomic_expected_verdict": claim["expected_verdict"],
                },
                "adjudication_status": claim["adjudication_status"],
                "decision_provenance": decision_provenance,
                "reviewer_ids": reviewer_ids,
                "adjudicator_id": adjudicator_id,
                "reviewer_annotations": annotations,
                "adjudication": adjudication,
                "reviewer_evidence": final_evidence,
                "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
            }
            if disposition == "NOT_APPLICABLE":
                not_applicable_examples.append(exported_example)
            else:
                exported_examples.append(exported_example)

    if not exported_examples:
        raise ValueError("Cannot export a verifier dataset with no scoreable claims.")
    return {
        "schema_version": 1,
        "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
        "dataset_id": "batch10-claim-verification-human-adjudicated",
        "annotation_status": "human_adjudicated",
        "human_adjudicated": True,
        "source_dataset": review_dataset["source_dataset"],
        "source_review_worksheet": review_worksheet_name,
        "annotation_note": (
            "Human dispositions SUPPORTED and CONTRADICTED map to those verifier "
            "labels. NOT_ENOUGH_INFORMATION maps to UNCERTAIN. NOT_APPLICABLE "
            "claims are preserved in excluded_examples and are not scored. "
            "NEEDS_ADJUDICATION and unresolved disagreements block export. "
            "Assistant-authored provisional labels are retained separately."
        ),
        "reviewed_claim_count": len(exported_examples) + len(not_applicable_examples),
        "scoreable_claim_count": len(exported_examples),
        "excluded_not_applicable_count": len(not_applicable_examples),
        "examples": exported_examples,
        "excluded_examples": not_applicable_examples,
    }


def export_reviewed_dataset(
    review_dataset: dict[str, Any],
    source_dataset: dict[str, Any],
    output_path: Path,
    review_path: Path = REVIEW_DATASET_PATH,
    source_path: Path = SOURCE_DATASET_PATH,
) -> Path:
    resolved_output = output_path.resolve()
    protected_paths = {
        review_path.resolve(),
        source_path.resolve(),
        REVIEW_DATASET_PATH.resolve(),
        SOURCE_DATASET_PATH.resolve(),
    }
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


def append_reviewer_annotation(
    claim: dict[str, Any],
    annotation: dict[str, Any],
) -> None:
    if claim.get("adjudication") is not None:
        raise ValueError("Cannot append a review after final adjudication.")
    reviewer_id = annotation.get("reviewer_id")
    if any(item.get("reviewer_id") == reviewer_id for item in claim["reviewer_annotations"]):
        raise ValueError(f"Reviewer {reviewer_id!r} already annotated this claim.")
    claim["reviewer_annotations"].append(annotation)


def record_adjudication(
    claim: dict[str, Any],
    adjudication: dict[str, Any],
) -> None:
    if claim.get("adjudication") is not None:
        raise ValueError("An adjudication is already recorded; it cannot be overwritten.")
    claim["adjudication"] = adjudication


def _iter_claim_records(review_dataset: dict[str, Any]):
    for example in review_dataset["examples"]:
        for claim in example["claims"]:
            yield example, claim


def _print_claim_packet(example: dict[str, Any], claim: dict[str, Any]) -> None:
    print(f"\n{'=' * 76}")
    print(f"Example: {example['id']} | origin: {example['origin']}")
    print(f"Source example ID: {example['source_example_id']}")
    print(
        "Original answer/claim segment "
        f"({claim['original_answer_segment_source']}): "
        f"{claim['original_answer_segment']}"
    )
    print(f"Atomic claim: {claim['text']}")
    print(f"Cited source IDs: {claim['cited_source_ids']}")
    print(f"Evidence mapping: {claim['source_mapping_status']}")
    print(f"AI-proposed verdict (unreviewed): {claim['expected_verdict']}")
    print(f"AI rationale (unreviewed): {claim['rationale']}")
    if claim["ambiguities"] or example["ambiguities"]:
        print(f"Ambiguity notes: {claim['ambiguities']}; {example['ambiguities']}")
    print("Source evidence:")
    for source in example["source_evidence"]:
        citation_state = (
            "cited" if source["source_id"] in claim["cited_source_ids"]
            else "available but uncited"
        )
        print(
            f"  [{source['source_id']}] {source['document_id']} "
            f"({citation_state}):\n{source['text']}"
        )
    if claim["reviewer_annotations"]:
        print("Existing independent reviews:")
        for annotation in claim["reviewer_annotations"]:
            print(
                f"  {annotation['reviewer_id']} at {annotation['reviewed_at']}: "
                f"{annotation['disposition']} — {annotation['rationale']}"
            )
    print(f"Adjudication status: {claim['adjudication_status']}")


def _write_review_atomically(path: Path, review_dataset: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(review_dataset, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _prepare_review_output_path(
    review_path: Path,
    output_path: Path,
    source_path: Path,
) -> None:
    resolved_review = review_path.resolve()
    resolved_output = output_path.resolve()
    if resolved_output in {
        REVIEW_DATASET_PATH.resolve(),
        SOURCE_DATASET_PATH.resolve(),
        source_path.resolve(),
    }:
        raise ValueError(
            "Interactive review must write to a separate copy, never the source worksheet."
        )
    if resolved_output.exists() and resolved_output != resolved_review:
        raise FileExistsError(
            "Review output already exists; use it as both --review and --output-review "
            "to continue an existing annotation copy."
        )


def _read_evidence_input(prompt: str) -> list[dict[str, Any]]:
    while True:
        raw = input(prompt).strip()
        try:
            evidence = json.loads(raw)
        except json.JSONDecodeError as error:
            print(f"Enter a JSON array of evidence records ({error}).")
            continue
        if isinstance(evidence, list):
            return evidence
        print("Evidence must be a JSON array; enter [] when no quote applies.")


def _read_required_text(prompt: str) -> str:
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("This field is required.")


def run_annotation_workflow(
    review_dataset: dict[str, Any],
    source_dataset: dict[str, Any],
    reviewer_id: str,
    output_path: Path,
    review_path: Path = REVIEW_DATASET_PATH,
    source_path: Path = SOURCE_DATASET_PATH,
) -> int:
    if not reviewer_id.strip():
        raise ValueError("Reviewer identity must not be empty.")
    reviewer_id = reviewer_id.strip()
    _prepare_review_output_path(review_path, output_path, source_path)
    disposition_options = (
        "SUPPORTED",
        "CONTRADICTED",
        "NOT_ENOUGH_INFORMATION",
        "NOT_APPLICABLE",
        "NEEDS_ADJUDICATION",
    )
    saved = 0
    for example, claim in _iter_claim_records(review_dataset):
        reviewer_ids = {
            annotation["reviewer_id"]
            for annotation in claim["reviewer_annotations"]
        }
        if reviewer_id in reviewer_ids or claim["adjudication"] is not None:
            continue
        while True:
            _print_claim_packet(example, claim)
            print("Disposition: " + " | ".join(
                f"{index + 1}={value}"
                for index, value in enumerate(disposition_options)
            ))
            choice = input("Choose a disposition (Enter skips, q quits): ").strip()
            if choice.lower() == "q":
                return saved
            if not choice:
                break
            if not choice.isdigit() or not 1 <= int(choice) <= len(disposition_options):
                print("Choose one of the listed disposition numbers.")
                continue
            disposition = disposition_options[int(choice) - 1]
            rationale = _read_required_text("Reviewer rationale: ")
            evidence = _read_evidence_input(
                "Evidence JSON array (include exact quotes; [] if none): "
            )
            annotation = {
                "annotation_id": str(uuid.uuid4()),
                "reviewer_id": reviewer_id,
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
                "disposition": disposition,
                "rationale": rationale,
                "evidence": evidence,
            }
            try:
                append_reviewer_annotation(claim, annotation)
                refresh_adjudication_summaries(review_dataset)
                errors = validate_review_dataset(review_dataset, source_dataset)
                if errors:
                    claim["reviewer_annotations"].pop()
                    refresh_adjudication_summaries(review_dataset)
                    print("Annotation not recorded:\n- " + "\n- ".join(errors))
                    continue
                _write_review_atomically(output_path, review_dataset)
                saved += 1
                break
            except ValueError as error:
                print(f"Annotation not recorded: {error}")
                continue
    return saved


def run_adjudication_workflow(
    review_dataset: dict[str, Any],
    source_dataset: dict[str, Any],
    adjudicator_id: str,
    output_path: Path,
    review_path: Path = REVIEW_DATASET_PATH,
    source_path: Path = SOURCE_DATASET_PATH,
) -> int:
    if not adjudicator_id.strip():
        raise ValueError("Adjudicator identity must not be empty.")
    adjudicator_id = adjudicator_id.strip()
    _prepare_review_output_path(review_path, output_path, source_path)
    options = (
        "SUPPORTED",
        "CONTRADICTED",
        "NOT_ENOUGH_INFORMATION",
        "NOT_APPLICABLE",
    )
    saved = 0
    for example, claim in _iter_claim_records(review_dataset):
        if claim["adjudication_status"] not in {"DISAGREEMENT", "NEEDS_ADJUDICATION"}:
            continue
        if claim["adjudication"] is not None:
            continue
        _print_claim_packet(example, claim)
        for annotation in claim["reviewer_annotations"]:
            print(json.dumps(annotation, ensure_ascii=False, indent=2))
        print("Final disposition: " + " | ".join(
            f"{index + 1}={value}" for index, value in enumerate(options)
        ))
        choice = input("Choose final disposition (Enter skips, q quits): ").strip()
        if choice.lower() == "q":
            return saved
        if not choice:
            continue
        if not choice.isdigit() or not 1 <= int(choice) <= len(options):
            print("Invalid disposition; claim remains unresolved.")
            continue
        disposition = options[int(choice) - 1]
        rationale = _read_required_text("Adjudication rationale: ")
        evidence = _read_evidence_input(
            "Adjudication evidence JSON array (exact quotes; [] if none): "
        )
        adjudication = {
            "adjudication_id": str(uuid.uuid4()),
            "adjudicator_id": adjudicator_id,
            "adjudicated_at": datetime.now(timezone.utc).isoformat(),
            "disposition": disposition,
            "rationale": rationale,
            "evidence": evidence,
            "review_annotation_ids": [
                item["annotation_id"] for item in claim["reviewer_annotations"]
            ],
        }
        try:
            record_adjudication(claim, adjudication)
            refresh_adjudication_summaries(review_dataset)
            errors = validate_review_dataset(review_dataset, source_dataset)
            if errors:
                claim["adjudication"] = None
                refresh_adjudication_summaries(review_dataset)
                print("Adjudication not recorded:\n- " + "\n- ".join(errors))
                continue
            _write_review_atomically(output_path, review_dataset)
            saved += 1
        except ValueError as error:
            print(f"Adjudication not recorded: {error}")
    return saved


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Review, validate, adjudicate, or export Batch 10 claim annotations."
    )
    parser.add_argument("--review", type=Path, default=REVIEW_DATASET_PATH)
    parser.add_argument("--source", type=Path, default=SOURCE_DATASET_PATH)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--annotate",
        action="store_true",
        help="Interactively append one reviewer's annotations to a separate worksheet copy.",
    )
    modes.add_argument(
        "--adjudicate",
        action="store_true",
        help="Interactively resolve disagreements using an independent adjudicator.",
    )
    parser.add_argument("--reviewer-id")
    parser.add_argument("--adjudicator-id")
    parser.add_argument("--output-review", type=Path)
    parser.add_argument(
        "--export-reviewed",
        type=Path,
        help="Export only when every claim has genuine, resolved human annotations.",
    )
    arguments = parser.parse_args(argv)
    review_dataset = _load_json(arguments.review)
    source_dataset = _load_json(arguments.source)
    errors = validate_review_dataset(review_dataset, source_dataset)
    if errors:
        raise SystemExit("Review dataset validation failed:\n- " + "\n- ".join(errors))

    if arguments.annotate or arguments.adjudicate:
        if arguments.output_review is None:
            parser.error("--annotate/--adjudicate requires --output-review")
        if arguments.annotate and not arguments.reviewer_id:
            parser.error("--annotate requires --reviewer-id")
        if arguments.adjudicate and not arguments.adjudicator_id:
            parser.error("--adjudicate requires --adjudicator-id")
        if arguments.annotate:
            saved = run_annotation_workflow(
                review_dataset,
                source_dataset,
                arguments.reviewer_id,
                arguments.output_review,
                review_path=arguments.review,
                source_path=arguments.source,
            )
        else:
            saved = run_adjudication_workflow(
                review_dataset,
                source_dataset,
                arguments.adjudicator_id,
                arguments.output_review,
                review_path=arguments.review,
                source_path=arguments.source,
            )
        print(
            f"Recorded {saved} new human action(s). "
            f"Review copy: {arguments.output_review}"
        )
        return 0

    if arguments.export_reviewed:
        output_path = export_reviewed_dataset(
            review_dataset,
            source_dataset,
            arguments.export_reviewed,
            review_path=arguments.review,
            source_path=arguments.source,
        )
        print(f"Human-adjudicated dataset exported to {output_path}.")
        return 0

    claim_status_counts = Counter(
        claim["adjudication_status"]
        for example in review_dataset["examples"]
        for claim in example["claims"]
    )
    source_count = sum(
        example["origin"] == "source_dataset"
        for example in review_dataset["examples"]
    )
    synthetic_count = sum(
        example["origin"] == "synthetic_challenge"
        for example in review_dataset["examples"]
    )
    reviewed_count = (
        claim_status_counts.get("REVIEWED", 0)
        + claim_status_counts.get("RESOLVED", 0)
    )
    print(
        f"Review worksheet valid: {source_count} source examples, "
        f"{synthetic_count} synthetic challenges, "
        f"{sum(claim_status_counts.values())} claims; "
        f"{reviewed_count} reviewed, "
        f"{claim_status_counts.get('PENDING', 0)} pending, "
        f"{claim_status_counts.get('DISAGREEMENT', 0)} disagreements, "
        f"{claim_status_counts.get('NEEDS_ADJUDICATION', 0)} needing adjudication. "
        f"Statuses: {dict(sorted(claim_status_counts.items()))}. "
        "This worksheet is not a human-adjudicated dataset."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
