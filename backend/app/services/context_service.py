import os
import re

from rag.vector_store import deduplicate_chunks


DEFAULT_CONTEXT_MAX_CHARS = 12000
DEFAULT_HISTORY_RESERVE_CHARS = 3000
DEFAULT_PROMPT_RESERVE_CHARS = 2000


def _non_negative_env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return max(0, default)

    try:
        return max(0, int(raw_value))
    except (TypeError, ValueError):
        return max(0, default)


def get_context_budget():
    max_chars = _non_negative_env_int(
        "COGNEXA_CONTEXT_MAX_CHARS",
        DEFAULT_CONTEXT_MAX_CHARS,
    )
    history_reserve = _non_negative_env_int(
        "COGNEXA_CONTEXT_HISTORY_RESERVE_CHARS",
        DEFAULT_HISTORY_RESERVE_CHARS,
    )
    prompt_reserve = _non_negative_env_int(
        "COGNEXA_CONTEXT_PROMPT_RESERVE_CHARS",
        DEFAULT_PROMPT_RESERVE_CHARS,
    )

    effective_budget = max(
        0,
        max_chars - history_reserve - prompt_reserve,
    )

    return {
        "max_chars": max_chars,
        "history_reserve_chars": history_reserve,
        "prompt_reserve_chars": prompt_reserve,
        "effective_budget": effective_budget,
    }


def format_context_block(source_id: str, chunk: dict) -> str:
    return (
        f"[{source_id}]\n"
        f"Filename: {chunk.get('filename')}\n"
        f"Page: {chunk.get('page')}\n"
        f"Content:\n{chunk.get('text', '')}"
    )


def select_context(reranked_chunks: list, effective_budget: int | None = None):
    budget = (
        get_context_budget()["effective_budget"]
        if effective_budget is None
        else max(0, effective_budget)
    )

    chunks = deduplicate_chunks(
        reranked_chunks,
        score_field="rerank_score",
    )

    context_parts = []
    sources = []
    used_chars = 0

    for chunk in chunks:
        if len(sources) >= 5:
            break

        source_number = len(sources) + 1
        source_id = f"S{source_number}"
        block = format_context_block(source_id, chunk)

        separator_chars = 2 if context_parts else 0
        block_size = separator_chars + len(block)

        if used_chars + block_size > budget:
            continue

        context_parts.append(block)
        used_chars += block_size

        rerank_score = chunk.get("rerank_score")
        sources.append({
            "source_id": source_id,
            "document_id": chunk.get("document_id"),
            "filename": chunk.get("filename"),
            "page": chunk.get("page"),
            "chunk_index": chunk.get("chunk_index"),
            "score": rerank_score,
            "rerank_score": rerank_score,
            "content": chunk.get("text"),
        })

    context = "\n\n".join(context_parts)
    return context, sources


def extract_citation_ids(answer: str) -> list[str]:
    if not isinstance(answer, str):
        return []

    return sorted(set(re.findall(r"\[S(\d+)\]", answer, re.IGNORECASE)))


_CITATION_TOKEN_PATTERN = re.compile(r"\[S([^\]]*)\]", re.IGNORECASE)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_ABSTENTION_PATTERN = re.compile(
    r"^(?:"
    r"i (?:could not|couldn't|cannot|can't) (?:find|provide|answer)\b|"
    r"i (?:do not|don't) find\b|"
    r"the (?:uploaded )?documents? (?:do not|don't|does not|doesn't) contain\b|"
    r"the (?:uploaded )?documents? (?:do not|don't|does not|doesn't) "
    r"(?:provide|mention|identify|specify|state)\b|"
    r"[^.!?]+\b(?:is|are) not provided in the document context\b|"
    r"the document context (?:does not|doesn't) "
    r"(?:provide|mention|contain|identify|specify|state)\b|"
    r"the (?:resume|source) (?:does not|doesn't) "
    r"(?:provide|mention|identify|specify|state|include)\b|"
    r"there (?:is not|isn't) enough information\b|"
    r"insufficient information\b|"
    r"(?:this|that|it) is not available in\b|"
    r"i am unable to answer\b|"
    r"i don't know\b"
    r")",
    re.IGNORECASE,
)
_NON_FACTUAL_PATTERN = re.compile(
    r"^(?:\[not provided\]|"
    r"here (?:is|are)\b[^.!?]*[:.]?|"
    r"hi|hello|hey|thanks|thank you|you're welcome|"
    r"you are welcome|goodbye|bye)[.!?,\s]*$",
    re.IGNORECASE,
)


def _answer_sentences(answer: str) -> list[str]:
    return [
        re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", part).strip()
        for part in _SENTENCE_SPLIT_PATTERN.split(answer)
        if part.strip()
    ]


def retain_validly_cited_sentences(answer: str, sources: list[dict]) -> str:
    valid_ids = {
        str(source["source_id"])
        for source in sources
        if isinstance(source, dict)
        and isinstance(source.get("source_id"), str)
        and re.fullmatch(r"S[1-5]", source["source_id"])
    }
    retained = []
    for part in _SENTENCE_SPLIT_PATTERN.split(answer or ""):
        sentence = part.strip()
        if not sentence:
            continue
        tokens = _CITATION_TOKEN_PATTERN.findall(sentence)
        cited_ids = [
            f"S{suffix.strip()}"
            for suffix in tokens
            if re.fullmatch(r"\d+", suffix.strip())
        ]
        if tokens and cited_ids and all(
            citation_id in valid_ids for citation_id in cited_ids
        ) and len(cited_ids) == len(tokens):
            retained.append(sentence)
    return "\n".join(retained)


def validate_answer_citations(answer: str, sources: list[dict]):
    valid_ids = {
        str(source["source_id"])
        for source in sources
        if isinstance(source, dict)
        and isinstance(source.get("source_id"), str)
        and re.fullmatch(r"S[1-5]", source["source_id"])
    }
    citation_tokens = _CITATION_TOKEN_PATTERN.findall(answer or "")
    valid_citation_count = sum(
        1
        for suffix in citation_tokens
        if re.fullmatch(r"\d+", suffix.strip())
        and f"S{suffix.strip()}" in valid_ids
    )
    cited_ids = {
        f"S{suffix.strip()}"
        for suffix in citation_tokens
        if re.fullmatch(r"\d+", suffix.strip())
    }
    invalid_ids = sorted(
        {
            f"S{suffix.strip()}"
            for suffix in citation_tokens
            if not re.fullmatch(r"\d+", suffix.strip())
            or f"S{suffix.strip()}" not in valid_ids
        }
    )
    sentences = _answer_sentences(answer or "")
    factual_sentences = [
        sentence
        for sentence in sentences
        if not _ABSTENTION_PATTERN.match(sentence)
        and not _NON_FACTUAL_PATTERN.fullmatch(sentence)
    ]
    cited_claim_count = sum(
        1
        for sentence in factual_sentences
        if any(
            f"S{suffix.strip()}" in valid_ids
            for suffix in _CITATION_TOKEN_PATTERN.findall(sentence)
            if re.fullmatch(r"\d+", suffix.strip())
        )
    )
    uncited_claims = [
        sentence
        for sentence in factual_sentences
        if not any(
            f"S{suffix.strip()}" in valid_ids
            for suffix in _CITATION_TOKEN_PATTERN.findall(sentence)
            if re.fullmatch(r"\d+", suffix.strip())
        )
    ]
    citations_required = bool(valid_ids and factual_sentences)
    missing_citations = citations_required and bool(uncited_claims)

    if invalid_ids:
        status = "invalid"
    elif missing_citations:
        status = "missing"
    elif cited_ids:
        status = "valid"
    else:
        status = "not_required"

    return {
        "status": status,
        "has_citations": bool(citation_tokens),
        "citation_required": citations_required,
        "missing_citations": missing_citations,
        "valid_citation_ids": sorted(cited_ids & valid_ids),
        "invalid_citation_ids": invalid_ids,
        "uncited_claims": uncited_claims,
        "citation_count": len(citation_tokens),
        "valid_citation_count": valid_citation_count,
        "citation_validity": (
            valid_citation_count / len(citation_tokens)
            if citation_tokens
            else None
        ),
        "factual_claim_count": len(factual_sentences),
        "cited_claim_count": cited_claim_count,
        "citation_coverage": (
            cited_claim_count / len(factual_sentences)
            if factual_sentences
            else None
        ),
        "semantic_verification": {
            "status": "not_performed",
            "reason": (
                "Citation validation checks syntax and selected source IDs, "
                "not whether cited text supports each claim."
            ),
        },
        "is_valid": status in {"valid", "not_required"},
    }
