import asyncio
import json
import os
import re
import time
from typing import Any

import httpx


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_VERIFIER_MODEL = "qwen2.5:3b"
VERIFIER_TIMEOUT_SECONDS = 180.0
VERDICT_LABELS = {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"}

_CITATION_PATTERN = re.compile(r"\[([^\]]*)\]")
_CITATION_ID_PATTERN = re.compile(r"S\d+", re.IGNORECASE)
_CITATION_LIST_PATTERN = re.compile(
    r"\s*S\d+(?:\s*,\s*S\d+)*\s*",
    re.IGNORECASE,
)
_ABBREVIATIONS = {
    "apr", "aug", "dec", "dr", "e.g", "etc", "feb", "i.e", "jan", "jul",
    "jun", "mar", "mr", "mrs", "ms", "nov", "oct", "prof", "sep", "sept",
    "sr", "st", "vs",
}
_SOURCE_ID_PATTERN = re.compile(r"S[1-5]", re.IGNORECASE)


class ClaimVerificationOutputError(ValueError):
    def __init__(self, message: str, raw_model_output: Any = None):
        super().__init__(message)
        self.audit_record = {
            "error_type": type(self).__name__,
            "message": message,
        }
        if raw_model_output is not None:
            self.audit_record["raw_model_output"] = raw_model_output


def _citation_references(text: str, segment_id: str) -> list[dict[str, Any]]:
    references = []
    for match in _CITATION_PATTERN.finditer(text):
        if not _CITATION_LIST_PATTERN.fullmatch(match.group(1)):
            continue
        for source_id in _CITATION_ID_PATTERN.findall(match.group(1)):
            references.append({
                "reference_id": f"{segment_id}-citation-{len(references) + 1}",
                "source_id": source_id.upper(),
                "marker": match.group(0),
                "start": match.start(),
                "end": match.end(),
            })
    return references


def _is_sentence_boundary(text: str, index: int) -> bool:
    punctuation = text[index]
    if punctuation == "\n":
        return True
    if punctuation not in ".!?" or index + 1 >= len(text):
        return False
    if not text[index + 1].isspace():
        return False
    if punctuation != ".":
        return True
    line_prefix = text[text.rfind("\n", 0, index) + 1:index]
    if re.fullmatch(r"\s*\d+", line_prefix):
        return False
    if (
        index > 0
        and index + 1 < len(text)
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    ):
        return False
    prefix = text[:index + 1]
    previous_word = re.search(r"([A-Za-z]+)\.$", prefix)
    if previous_word and previous_word.group(1).lower() in _ABBREVIATIONS:
        return False
    if re.search(r"\b[A-Za-z]\.$", prefix):
        return False
    if re.search(r"(?:\b[A-Za-z]\.){2,}$", prefix):
        return False
    return True


def _split_answer_parts(answer: str) -> list[str]:
    parts = []
    start = 0
    for index, character in enumerate(answer):
        if not _is_sentence_boundary(answer, index):
            continue
        end = index + 1
        while end < len(answer) and answer[end].isspace():
            end += 1
        parts.append(answer[start:index + 1])
        start = end
    if start < len(answer):
        parts.append(answer[start:])
    return parts


def extract_answer_segments(answer: str) -> list[dict[str, Any]]:
    segments = []
    for part in _split_answer_parts(answer or ""):
        text = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", part).strip()
        if not text:
            continue
        segment_id = f"segment-{len(segments) + 1}"
        citation_references = _citation_references(text, segment_id)
        cited_source_ids = list(dict.fromkeys(
            reference["source_id"] for reference in citation_references
        ))
        segments.append({
            "id": segment_id,
            "text": text,
            "cited_source_ids": cited_source_ids,
            "citation_references": citation_references,
        })
    return segments


def _evidence_by_id(evidence: list[dict[str, Any]]) -> dict[str, str]:
    result = {}
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Evidence entries must be objects")
        source_id = item.get("source_id")
        text = item.get("text", item.get("content"))
        if (
            not isinstance(source_id, str)
            or not _SOURCE_ID_PATTERN.fullmatch(source_id)
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError("Evidence requires a valid source_id and non-empty text")
        source_id = source_id.upper()
        if source_id in result:
            raise ValueError(f"Duplicate evidence source ID: {source_id}")
        result[source_id] = text
    return result


def _prepare_case(case: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    case_id = case.get("id")
    claim = case.get("claim")
    cited_source_ids = case.get("cited_source_ids")
    evidence = case.get("evidence", [])
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("Claim cases require a non-empty id")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError(f"Claim {case_id} requires non-empty text")
    if (
        not isinstance(cited_source_ids, list)
        or any(not isinstance(value, str) for value in cited_source_ids)
    ):
        raise ValueError(f"Claim {case_id} cited_source_ids must be a list of strings")

    evidence_map = _evidence_by_id(evidence)
    citations = list(dict.fromkeys(value.upper() for value in cited_source_ids))
    missing_ids = [source_id for source_id in citations if source_id not in evidence_map]
    if not citations or missing_ids:
        reason = (
            "No source IDs were cited."
            if not citations
            else f"No evidence chunk is mapped to: {', '.join(missing_ids)}."
        )
        return None, {
            "id": case_id,
            "claim": claim.strip(),
            "cited_source_ids": citations,
            "verdict": "UNCERTAIN",
            "explanation": reason,
            "evidence_quotes": [],
            "verification_status": "completed",
            "model_used": False,
        }

    return {
        "id": case_id,
        "claim": claim.strip(),
        "cited_source_ids": citations,
        "evidence": [
            {"source_id": source_id, "text": evidence_map[source_id]}
            for source_id in citations
        ],
    }, None


def _build_claim_prompt(cases: list[dict[str, Any]]) -> str:
    payload = [
        {
            "id": case["id"],
            "claim": case["claim"],
            "cited_source_ids": case["cited_source_ids"],
            "evidence": case["evidence"],
        }
        for case in cases
    ]
    return f"""You are a closed-book claim verifier. Use only the evidence supplied
for each claim. Do not use outside knowledge, likely facts, or keyword overlap
as proof. A claim is SUPPORTED only when its complete meaning is entailed by
the cited evidence. Use CONTRADICTED only when the evidence directly conflicts
with it. Use UNSUPPORTED when the evidence does not establish the claim and
does not directly contradict it. Use UNCERTAIN when the evidence is ambiguous,
incomplete, or insufficient to decide. For a partially supported compound
claim, do not label the complete claim SUPPORTED.

Return JSON only, in this shape:
{{"results":[{{"id":"input id","verdict":"SUPPORTED|UNSUPPORTED|CONTRADICTED|UNCERTAIN","explanation":"brief evidence-based reason","evidence_quotes":[{{"source_id":"S1","quote":"an exact substring from that source"}}]}}]}}

For SUPPORTED and CONTRADICTED, include at least one exact evidence quote from
the cited source(s). Do not invent quotes. For UNSUPPORTED or UNCERTAIN, use
an empty evidence_quotes list when no exact quote is relevant. Return exactly
one result for every input id, without changing ids or adding claims.

INPUT:
{json.dumps(payload, ensure_ascii=False)}
"""


def _build_answer_prompt(segments: list[dict[str, Any]]) -> str:
    payload = [
        {
            "segment_id": segment["id"],
            "original_sentence": segment["text"],
            "citation_references": segment["citation_references"],
            "evidence": segment["evidence"],
        }
        for segment in segments
    ]
    return f"""You are a closed-book atomic-claim extractor and verifier. Use
only the answer and evidence supplied in this request. Do not use outside
knowledge or keyword overlap as proof.

For each original sentence:
- Split independently verifiable factual propositions into separate claims.
  Split compound clauses when they can be checked independently; do not treat
  sentence segmentation as claim extraction.
- Do not omit factual clauses. Preserve names, dates, quantities, units,
  negation, and technical terms exactly. For every claim, return an
  original_span copied verbatim from the original sentence.
- If you cannot confidently extract every factual claim, set
  extraction_complete=false and explain what remains ambiguous in
  extraction_note. Never silently omit the unresolved portion.
- Set factual=false and return no claims only when there is no factual
  proposition in the sentence.

For each claim, map only citation reference IDs that actually support that
claim. A reference ID identifies one citation occurrence in the original
sentence. Do not copy all sentence citations onto every claim. Use
citation_mapping_status="uncertain" if the link between a claim and its
citation cannot be established. If more than one source supports one claim,
include each relevant citation reference. Only evaluate evidence from the
claim's mapped citation references. A missing, invalid, or ambiguous
relationship must not be marked SUPPORTED.

Use SUPPORTED only when the complete claim is entailed by its mapped evidence;
CONTRADICTED only for a direct conflict; UNSUPPORTED when mapped evidence
neither establishes nor directly contradicts it; and UNCERTAIN for ambiguity,
partial support, or insufficient evidence. For SUPPORTED or CONTRADICTED,
provide an exact quote from a source mapped to that claim. Do not invent
quotes or citations.

Return JSON only in this exact shape (no extra keys):
{{"results":[{{"id":"segment id","factual":true,"extraction_complete":true,"extraction_note":"","claims":[{{"id":"unique claim id","claim":"one atomic claim","original_span":"verbatim text from original_sentence","citation_reference_ids":["segment-1-citation-1"],"citation_mapping_status":"mapped|uncertain","citation_mapping_explanation":"why these references do or do not map to the claim","verdict":"SUPPORTED|UNSUPPORTED|CONTRADICTED|UNCERTAIN","explanation":"brief evidence-based reason","evidence_quotes":[{{"source_id":"S1","quote":"exact substring"}}]}}]}}]}}

Use each input segment_id as the result id. Each claim id must be unique across
the entire response. extraction_note must be an empty string when extraction
is complete and a non-empty explanation otherwise. A factual=false segment
must have an empty claims list. Return exactly one result for every input
segment, and exactly one claim object per independently verifiable factual
statement.

INPUT:
{json.dumps(payload, ensure_ascii=False)}
"""


async def _call_ollama(
    prompt: str,
    model: str,
    timeout_seconds: float,
) -> tuple[dict[str, Any], float]:
    timeout = httpx.Timeout(
        timeout_seconds,
        connect=min(10.0, timeout_seconds),
    )
    started = time.perf_counter()
    async with asyncio.timeout(timeout_seconds):
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0},
                },
            )
            response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ClaimVerificationOutputError(
                "Ollama response body must be an object",
                raw_model_output=body,
            )
        raw_response = body.get("response")
        if not isinstance(raw_response, str):
            raise ClaimVerificationOutputError(
                "Ollama verifier response is missing its response text",
                raw_model_output=body,
            )
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError as error:
            raise ClaimVerificationOutputError(
                "Ollama verifier returned invalid JSON",
                raw_model_output=raw_response,
            ) from error
        if not isinstance(parsed, dict):
            raise ClaimVerificationOutputError(
                "Ollama verifier JSON must be an object",
                raw_model_output=raw_response,
            )
    elapsed = round(time.perf_counter() - started, 3)
    return parsed, elapsed


def _validated_quotes(
    quotes: Any,
    allowed_evidence: list[dict[str, str]],
) -> list[dict[str, str]]:
    if not isinstance(quotes, list):
        return []
    evidence_map = {
        item["source_id"]: item["text"]
        for item in allowed_evidence
    }
    valid = []
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        source_id = quote.get("source_id")
        text = quote.get("quote")
        if (
            not isinstance(source_id, str)
            or not isinstance(text, str)
            or source_id.upper() not in evidence_map
            or not text.strip()
            or text not in evidence_map[source_id.upper()]
        ):
            continue
        valid.append({
            "source_id": source_id.upper(),
            "quote": text,
        })
    return valid


def _require_exact_keys(
    value: Any,
    expected: set[str],
    description: str,
    raw_model_output: Any,
) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ClaimVerificationOutputError(
            f"{description} must contain exactly these fields: "
            f"{', '.join(sorted(expected))}",
            raw_model_output=raw_model_output,
        )


def _validate_quote_schema(quotes: Any, raw_model_output: Any) -> None:
    if not isinstance(quotes, list):
        raise ClaimVerificationOutputError(
            "Verifier evidence_quotes must be a list",
            raw_model_output=raw_model_output,
        )
    for quote in quotes:
        _require_exact_keys(
            quote,
            {"source_id", "quote"},
            "Evidence quote",
            raw_model_output,
        )
        if not isinstance(quote["source_id"], str) or not isinstance(quote["quote"], str):
            raise ClaimVerificationOutputError(
                "Evidence quote source_id and quote must be strings",
                raw_model_output=raw_model_output,
            )


def _normalize_verdict(
    verdict: Any,
    explanation: Any,
    evidence_quotes: Any,
    allowed_evidence: list[dict[str, str]],
    raw_model_output: Any = None,
) -> dict[str, Any]:
    verdict = verdict.upper() if isinstance(verdict, str) else ""
    if verdict not in VERDICT_LABELS:
        raise ValueError(f"Verifier returned an invalid verdict: {verdict!r}")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("Verifier results require a non-empty explanation")
    _validate_quote_schema(evidence_quotes, raw_model_output)
    quotes = _validated_quotes(evidence_quotes, allowed_evidence)
    if verdict in {"SUPPORTED", "CONTRADICTED"} and not quotes:
        verdict = "UNCERTAIN"
        explanation = (
            f"{explanation.strip()} The verifier did not provide an exact "
            "quote from the cited evidence, so this verdict was downgraded."
        )
    if not allowed_evidence and verdict == "SUPPORTED":
        verdict = "UNCERTAIN"
        explanation = (
            "No cited evidence was available; the claim cannot be marked supported."
        )
        quotes = []
    return {
        "verdict": verdict,
        "explanation": explanation.strip(),
        "evidence_quotes": quotes,
    }


async def verify_claim_batch(
    cases: list[dict[str, Any]],
    model: str | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    if not cases:
        raise ValueError("At least one claim case is required")
    model = model or os.getenv("CLAIM_VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL)
    timeout_seconds = (
        timeout_seconds
        if timeout_seconds is not None
        else float(os.getenv(
            "CLAIM_VERIFIER_TIMEOUT",
            str(VERIFIER_TIMEOUT_SECONDS),
        ))
    )
    if timeout_seconds <= 0:
        raise ValueError("Verifier timeout must be greater than zero")

    prepared = []
    completed = {}
    seen_ids = set()
    for case in cases:
        candidate, immediate_result = _prepare_case(case)
        case_id = immediate_result["id"] if immediate_result else candidate["id"]
        if case_id in seen_ids:
            raise ValueError(f"Duplicate claim case id: {case_id}")
        seen_ids.add(case_id)
        if immediate_result:
            completed[case_id] = immediate_result
        else:
            prepared.append(candidate)

    latency = 0.0
    if prepared:
        payload, latency = await _call_ollama(
            _build_claim_prompt(prepared),
            model,
            timeout_seconds,
        )
        _require_exact_keys(
            payload,
            {"results"},
            "Verifier response",
            payload,
        )
        results = payload.get("results")
        if not isinstance(results, list):
            raise ClaimVerificationOutputError(
                "Verifier JSON must include a results list",
                raw_model_output=payload,
            )
        parsed_by_id = {}
        for result in results:
            _require_exact_keys(
                result,
                {"id", "verdict", "explanation", "evidence_quotes"},
                "Verifier result",
                payload,
            )
            result_id = result.get("id")
            if not isinstance(result_id, str) or not result_id.strip():
                raise ClaimVerificationOutputError(
                    "Verifier result IDs must be non-empty strings",
                    raw_model_output=payload,
                )
            if result_id in parsed_by_id:
                raise ClaimVerificationOutputError(
                    "Verifier result IDs must be unique strings",
                    raw_model_output=payload,
                )
            parsed_by_id[result_id] = result
        if set(parsed_by_id) != {case["id"] for case in prepared}:
            raise ClaimVerificationOutputError(
                "Verifier results do not match the submitted claim IDs",
                raw_model_output=payload,
            )

        for case in prepared:
            raw = parsed_by_id[case["id"]]
            try:
                normalized = _normalize_verdict(
                    raw.get("verdict"),
                    raw.get("explanation"),
                    raw.get("evidence_quotes"),
                    case["evidence"],
                    raw_model_output=payload,
                )
            except ValueError as error:
                if isinstance(error, ClaimVerificationOutputError):
                    raise
                raise ClaimVerificationOutputError(
                    str(error),
                    raw_model_output=payload,
                ) from error
            completed[case["id"]] = {
                **case,
                **normalized,
                "verification_status": "completed",
                "model_used": True,
            }

    return {
        "model": model,
        "execution_time_seconds": latency,
        "results": [completed[case["id"]] for case in cases],
    }


async def verify_answer_claims(
    answer: str,
    sources: list[dict[str, Any]],
    model: str | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    if not isinstance(answer, str):
        raise ValueError("Answer must be a string")
    source_entries = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Source entries must be objects")
        source_entries.append({
            "source_id": source.get("source_id"),
            "text": source.get("content", source.get("text")),
        })
    source_map = _evidence_by_id(source_entries)
    segments = extract_answer_segments(answer)
    if not segments:
        return {
            "answer": answer,
            "status": "completed",
            "extraction_status": "complete",
            "model": model or os.getenv(
                "CLAIM_VERIFIER_MODEL",
                DEFAULT_VERIFIER_MODEL,
            ),
            "execution_time_seconds": 0.0,
            "segments": [],
            "claims": [],
        }

    prepared_segments = []
    for segment in segments:
        prepared_segments.append({
            **segment,
            "evidence": [
                {"source_id": source_id, "text": source_map[source_id]}
                for source_id in segment["cited_source_ids"]
                if source_id in source_map
            ],
        })

    model = model or os.getenv("CLAIM_VERIFIER_MODEL", DEFAULT_VERIFIER_MODEL)
    timeout_seconds = (
        timeout_seconds
        if timeout_seconds is not None
        else float(os.getenv(
            "CLAIM_VERIFIER_TIMEOUT",
            str(VERIFIER_TIMEOUT_SECONDS),
        ))
    )
    if timeout_seconds <= 0:
        raise ValueError("Verifier timeout must be greater than zero")
    payload, latency = await _call_ollama(
        _build_answer_prompt(prepared_segments),
        model,
        timeout_seconds,
    )
    return _validate_answer_claim_response(
        payload=payload,
        segments=prepared_segments,
        source_map=source_map,
        answer=answer,
        model=model,
        latency=latency,
    )


def _validate_answer_claim_response(
    payload: dict[str, Any],
    segments: list[dict[str, Any]],
    source_map: dict[str, str],
    answer: str,
    model: str,
    latency: float,
) -> dict[str, Any]:
    _require_exact_keys(payload, {"results"}, "Verifier response", payload)
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ClaimVerificationOutputError(
            "Verifier JSON must include a results list",
            raw_model_output=payload,
        )
    by_id = {}
    for result in raw_results:
        _require_exact_keys(
            result,
            {"id", "factual", "extraction_complete", "extraction_note", "claims"},
            "Verifier segment result",
            payload,
        )
        result_id = result.get("id")
        if not isinstance(result_id, str) or not result_id.strip():
            raise ClaimVerificationOutputError(
                "Verifier segment IDs must be non-empty strings",
                raw_model_output=payload,
            )
        if result_id in by_id:
            raise ClaimVerificationOutputError(
                "Verifier segment IDs must be unique strings",
                raw_model_output=payload,
            )
        by_id[result_id] = result
    if set(by_id) != {segment["id"] for segment in segments}:
        raise ClaimVerificationOutputError(
            "Verifier results do not match the submitted segment IDs",
            raw_model_output=payload,
        )

    claims = []
    segment_records = []
    seen_claim_ids = set()
    extraction_complete = True
    for segment in segments:
        raw = by_id[segment["id"]]
        raw_claims = raw.get("claims")
        is_factual = raw.get("factual")
        segment_complete = raw.get("extraction_complete")
        extraction_note = raw.get("extraction_note")
        if (
            not isinstance(is_factual, bool)
            or not isinstance(segment_complete, bool)
            or not isinstance(extraction_note, str)
            or not isinstance(raw_claims, list)
        ):
            raise ClaimVerificationOutputError(
                "Verifier segments require factual, extraction_complete, "
                "extraction_note, and claims fields of the expected types",
                raw_model_output=payload,
            )
        if segment_complete and extraction_note:
            raise ClaimVerificationOutputError(
                "Complete extraction must have an empty extraction_note",
                raw_model_output=payload,
            )
        if not segment_complete and not extraction_note.strip():
            raise ClaimVerificationOutputError(
                "Incomplete extraction requires a non-empty extraction_note",
                raw_model_output=payload,
            )
        if not is_factual and raw_claims:
            raise ClaimVerificationOutputError(
                "Non-factual segments cannot contain claims",
                raw_model_output=payload,
            )
        if is_factual and not raw_claims and segment_complete:
            raise ClaimVerificationOutputError(
                "A factual segment cannot have no claims and be marked complete",
                raw_model_output=payload,
            )

        reference_map = {
            reference["reference_id"]: reference
            for reference in segment["citation_references"]
        }
        claim_ids = []
        for raw_claim in raw_claims:
            _require_exact_keys(
                raw_claim,
                {
                    "id",
                    "claim",
                    "original_span",
                    "citation_reference_ids",
                    "citation_mapping_status",
                    "citation_mapping_explanation",
                    "verdict",
                    "explanation",
                    "evidence_quotes",
                },
                "Extracted claim",
                payload,
            )
            claim_id = raw_claim.get("id")
            if not isinstance(claim_id, str) or not claim_id.strip():
                raise ClaimVerificationOutputError(
                    "Extracted claims require non-empty IDs",
                    raw_model_output=payload,
                )
            if claim_id in seen_claim_ids:
                raise ClaimVerificationOutputError(
                    "Extracted claim IDs must be unique",
                    raw_model_output=payload,
                )
            seen_claim_ids.add(claim_id)
            claim_ids.append(claim_id)
            claim_text = raw_claim.get("claim")
            original_span = raw_claim.get("original_span")
            if not isinstance(claim_text, str) or not claim_text.strip():
                raise ClaimVerificationOutputError(
                    "Extracted claims require non-empty text",
                    raw_model_output=payload,
                )
            if (
                not isinstance(original_span, str)
                or not original_span
                or original_span not in segment["text"]
            ):
                raise ClaimVerificationOutputError(
                    "Each claim original_span must be a non-empty exact substring "
                    "of its original sentence",
                    raw_model_output=payload,
                )

            reference_ids = raw_claim.get("citation_reference_ids")
            if (
                not isinstance(reference_ids, list)
                or any(not isinstance(value, str) for value in reference_ids)
                or len(reference_ids) != len(set(reference_ids))
                or any(value not in reference_map for value in reference_ids)
            ):
                raise ClaimVerificationOutputError(
                    "Claim citation_reference_ids must be unique references from "
                    "the original sentence",
                    raw_model_output=payload,
                )
            mapping_status = raw_claim.get("citation_mapping_status")
            mapping_explanation = raw_claim.get("citation_mapping_explanation")
            if (
                not isinstance(mapping_status, str)
                or mapping_status not in {"mapped", "uncertain"}
            ):
                raise ClaimVerificationOutputError(
                    "Claim citation_mapping_status must be mapped or uncertain",
                    raw_model_output=payload,
                )
            if (
                not isinstance(mapping_explanation, str)
                or not mapping_explanation.strip()
            ):
                raise ClaimVerificationOutputError(
                    "Claims require a non-empty citation_mapping_explanation",
                    raw_model_output=payload,
                )
            claim_references = [
                reference_map[reference_id]
                for reference_id in reference_ids
            ]
            cited_source_ids = list(dict.fromkeys(
                reference["source_id"] for reference in claim_references
            ))
            unavailable_ids = [
                source_id for source_id in cited_source_ids
                if source_id not in source_map
            ]
            claim_evidence = [
                {"source_id": source_id, "text": source_map[source_id]}
                for source_id in cited_source_ids
                if source_id in source_map
            ]
            try:
                normalized = _normalize_verdict(
                    raw_claim.get("verdict"),
                    raw_claim.get("explanation"),
                    raw_claim.get("evidence_quotes"),
                    claim_evidence,
                    raw_model_output=payload,
                )
            except ValueError as error:
                if isinstance(error, ClaimVerificationOutputError):
                    raise
                raise ClaimVerificationOutputError(
                    str(error),
                    raw_model_output=payload,
                ) from error

            if mapping_status == "uncertain":
                mapping_status = "uncertain"
                mapping_reason = mapping_explanation.strip()
            elif unavailable_ids:
                mapping_status = "unavailable_source"
                mapping_reason = (
                    "No selected evidence is available for citation source(s): "
                    + ", ".join(unavailable_ids)
                    + "."
                )
            elif not reference_ids:
                mapping_status = (
                    "missing" if not segment["citation_references"] else "unmapped"
                )
                mapping_reason = (
                    "The claim has no citation reference mapped to it."
                    if mapping_status == "unmapped"
                    else "The original sentence contains no citation reference."
                )
            else:
                mapping_status = "mapped"
                mapping_reason = mapping_explanation.strip()

            if mapping_status != "mapped":
                normalized = {
                    **normalized,
                    "verdict": "UNCERTAIN",
                    "explanation": (
                        f"{normalized['explanation']} Citation mapping is uncertain: "
                        f"{mapping_reason}"
                    ),
                }
            claims.append({
                "claim_id": claim_id,
                "segment_id": segment["id"],
                "original_sentence": segment["text"],
                "original_span": original_span,
                "claim": claim_text.strip(),
                "citation_references": claim_references,
                "cited_source_ids": cited_source_ids,
                "citation_mapping_status": mapping_status,
                "citation_mapping_explanation": mapping_reason,
                "evidence": claim_evidence,
                **normalized,
            })
        if not segment_complete:
            extraction_complete = False
        segment_records.append({
            "segment_id": segment["id"],
            "original_sentence": segment["text"],
            "citation_references": segment["citation_references"],
            "factual": is_factual,
            "extraction_complete": segment_complete,
            "extraction_note": extraction_note,
            "claim_ids": claim_ids,
        })

    return {
        "answer": answer,
        "status": "completed",
        "extraction_status": "complete" if extraction_complete else "incomplete",
        "model": model,
        "execution_time_seconds": latency,
        "segments": segment_records,
        "claims": claims,
    }
