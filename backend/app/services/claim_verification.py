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
_SEGMENT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_SOURCE_ID_PATTERN = re.compile(r"S[1-5]", re.IGNORECASE)


def extract_answer_segments(answer: str) -> list[dict[str, Any]]:
    segments = []
    for part in _SEGMENT_PATTERN.split(answer or ""):
        text = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", part).strip()
        if not text:
            continue
        cited_source_ids = []
        for citation_text in _CITATION_PATTERN.findall(text):
            source_ids = _CITATION_ID_PATTERN.findall(citation_text)
            remaining_text = _CITATION_ID_PATTERN.sub("", citation_text)
            if source_ids and not re.sub(r"[\s,]", "", remaining_text):
                for source_id in source_ids:
                    source_id = source_id.upper()
                    if source_id not in cited_source_ids:
                        cited_source_ids.append(source_id)
        segments.append({
            "id": f"segment-{len(segments) + 1}",
            "text": text,
            "cited_source_ids": cited_source_ids,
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
            **segment,
            "evidence": segment["evidence"],
        }
        for segment in segments
    ]
    return f"""You are a closed-book claim extractor and verifier. For each
answer segment, first split its factual content into the smallest independent
claims that can be checked separately. Do not omit a factual clause. You may
return factual=false only when the segment contains no factual claim (for
example, a greeting). Then verify each claim using only the evidence chunks
listed for the source IDs cited in that segment. Do not use outside knowledge
or keyword overlap as proof. A claim is SUPPORTED only when its complete
meaning is entailed; use CONTRADICTED only for a direct conflict; use
UNSUPPORTED when evidence does not establish it and does not directly
contradict it; use UNCERTAIN for ambiguity, partial support, or insufficient
evidence. Never turn missing or ambiguous evidence into SUPPORTED.

Return JSON only:
{{"results":[{{"id":"segment id","factual":true,"claims":[{{"claim":"one atomic claim","verdict":"SUPPORTED|UNSUPPORTED|CONTRADICTED|UNCERTAIN","explanation":"brief reason","evidence_quotes":[{{"source_id":"S1","quote":"exact substring"}}]}}]}}]}}

Use the segment's original id. For factual=false, claims must be empty. For a
SUPPORTED or CONTRADICTED claim, provide at least one exact quote from a
cited source. Do not invent evidence or source IDs. Return exactly one result
for every segment.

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
    elapsed = round(time.perf_counter() - started, 3)
    body = response.json()
    raw_response = body.get("response")
    if not isinstance(raw_response, str):
        raise ValueError("Ollama verifier response is missing its response text")
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError("Ollama verifier returned invalid JSON") from error
    if not isinstance(parsed, dict):
        raise ValueError("Ollama verifier JSON must be an object")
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


def _normalize_verdict(
    verdict: Any,
    explanation: Any,
    evidence_quotes: Any,
    allowed_evidence: list[dict[str, str]],
) -> dict[str, Any]:
    verdict = verdict.upper() if isinstance(verdict, str) else ""
    if verdict not in VERDICT_LABELS:
        raise ValueError(f"Verifier returned an invalid verdict: {verdict!r}")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("Verifier results require a non-empty explanation")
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
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("Verifier JSON must include a results list")
        parsed_by_id = {}
        for result in results:
            if not isinstance(result, dict):
                raise ValueError("Verifier result entries must be objects")
            result_id = result.get("id")
            if not isinstance(result_id, str) or result_id in parsed_by_id:
                raise ValueError("Verifier result IDs must be unique strings")
            parsed_by_id[result_id] = result
        if set(parsed_by_id) != {case["id"] for case in prepared}:
            raise ValueError("Verifier results do not match the submitted claim IDs")

        for case in prepared:
            raw = parsed_by_id[case["id"]]
            normalized = _normalize_verdict(
                raw.get("verdict"),
                raw.get("explanation"),
                raw.get("evidence_quotes"),
                case["evidence"],
            )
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
            "model": model or os.getenv(
                "CLAIM_VERIFIER_MODEL",
                DEFAULT_VERIFIER_MODEL,
            ),
            "execution_time_seconds": 0.0,
            "claims": [],
        }

    prepared_segments = []
    for segment in segments:
        cited_ids = segment["cited_source_ids"]
        prepared_segments.append({
            **segment,
            "evidence": [
                {"source_id": source_id, "text": source_map[source_id]}
                for source_id in cited_ids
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
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("Verifier JSON must include a results list")
    by_id = {}
    for result in raw_results:
        if not isinstance(result, dict):
            raise ValueError("Verifier segment results must be objects")
        result_id = result.get("id")
        if not isinstance(result_id, str) or result_id in by_id:
            raise ValueError("Verifier segment IDs must be unique strings")
        by_id[result_id] = result
    if set(by_id) != {segment["id"] for segment in prepared_segments}:
        raise ValueError("Verifier results do not match the submitted segment IDs")

    claims = []
    for segment in prepared_segments:
        raw = by_id[segment["id"]]
        raw_claims = raw.get("claims")
        if not isinstance(raw.get("factual"), bool) or not isinstance(raw_claims, list):
            raise ValueError("Verifier segments require factual and claims fields")
        if not raw["factual"] and raw_claims:
            raise ValueError("Non-factual segments cannot contain claims")
        for raw_claim in raw_claims:
            if not isinstance(raw_claim, dict):
                raise ValueError("Extracted claims must be objects")
            claim_text = raw_claim.get("claim")
            if not isinstance(claim_text, str) or not claim_text.strip():
                raise ValueError("Extracted claims require non-empty text")
            normalized = _normalize_verdict(
                raw_claim.get("verdict"),
                raw_claim.get("explanation"),
                raw_claim.get("evidence_quotes"),
                segment["evidence"],
            )
            if (
                not segment["cited_source_ids"]
                or any(
                    source_id not in source_map
                    for source_id in segment["cited_source_ids"]
                )
            ):
                normalized = {
                    "verdict": "UNCERTAIN",
                    "explanation": (
                        "A cited source ID could not be mapped to selected evidence."
                    ),
                    "evidence_quotes": [],
                }
            claims.append({
                "segment_id": segment["id"],
                "segment_text": segment["text"],
                "claim": claim_text.strip(),
                "cited_source_ids": segment["cited_source_ids"],
                **normalized,
            })

    return {
        "answer": answer,
        "status": "completed",
        "model": model,
        "execution_time_seconds": latency,
        "claims": claims,
    }
