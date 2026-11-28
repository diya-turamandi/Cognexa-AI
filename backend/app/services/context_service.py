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
        f"document_id: {chunk.get('document_id')}\n"
        f"Filename: {chunk.get('filename')}\n"
        f"Page: {chunk.get('page')}\n"
        f"Chunk index: {chunk.get('chunk_index')}\n"
        f"Rerank score: {chunk.get('rerank_score')}\n"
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

    return sorted(set(re.findall(r"\[S(\d+)\]", answer)))


def validate_answer_citations(answer: str, sources: list[dict]):
    valid_ids = {
        str(source["source_id"])
        for source in sources
        if isinstance(source, dict)
        and isinstance(source.get("source_id"), str)
    }

    cited_numbers = extract_citation_ids(answer)
    cited_ids = {f"S{number}" for number in cited_numbers}
    invalid_ids = sorted(cited_ids - valid_ids)

    return {
        "has_citations": bool(cited_ids),
        "valid_citation_ids": sorted(cited_ids & valid_ids),
        "invalid_citation_ids": invalid_ids,
        "is_valid": not invalid_ids,
    }
