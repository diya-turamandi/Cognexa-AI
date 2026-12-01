
import os

import httpx
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2"
)
OLLAMA_REQUEST_TIMEOUT = float(
    os.getenv("OLLAMA_REQUEST_TIMEOUT", "300")
)

if OLLAMA_REQUEST_TIMEOUT <= 0:
    raise ValueError("OLLAMA_REQUEST_TIMEOUT must be greater than zero")


async def generate_answer(
    question: str,
    context: str,
    history: str = "No previous conversation.",
    selected_source_ids: list[str] | None = None,
    request_timeout: float = OLLAMA_REQUEST_TIMEOUT,
    previous_answer: str | None = None,
    citation_feedback: str | None = None,
):
    source_ids = selected_source_ids or []
    allowed_ids = (
        ", ".join(f"[{source_id}]" for source_id in source_ids)
        if source_ids
        else "none"
    )
    previous_draft_section = ""
    if previous_answer:
        previous_draft_section = (
            "PREVIOUS DRAFT TO CORRECT (do not preserve unsupported claims):\n"
            f"{previous_answer}\n\n"
        )
    citation_feedback_section = ""
    if citation_feedback:
        citation_feedback_section = (
            f"CITATION CORRECTION REQUIRED:\n{citation_feedback}\n\n"
        )

    prompt = f"""
You are Cognexa AI, an intelligent document assistant.

Answer the current question using only the supplied document context.
Conversation history may clarify a follow-up, but it is not evidence for
document facts.

RULES:

1. Treat the document context as the only evidence for factual claims. Do not
   use general knowledge to fill gaps or invent names, dates, numbers, facts,
   explanations, filenames, pages, or citations.
2. Cite every factual sentence with one or more source IDs that directly
   support that sentence. Put citations next to the supported claim, not only
   at the end of the answer. Use the exact square-bracket format, such as [S1].
3. Use only these source IDs, which are present in the supplied context: {allowed_ids}.
   Never invent, alter, or cite an ID that is not listed.
4. Keep evidence from different documents separate. Cite a claim with the
   source from the document that supports it; do not transfer facts between
   documents.
5. If only part of the question is answered by the context, answer that part
   with citations and explicitly state which requested information is not
   provided. Do not guess missing parts.
6. If the context does not answer the question, clearly say that the uploaded
   documents do not provide the answer. Do not attach fabricated citations.
   Do not use bracketed placeholders such as [Not Provided]; state missing
   information in plain language without a citation.
7. Distinguish direct statements from conclusions. Include a conclusion only
   when it follows from the supplied evidence, label it as an inference, and
   cite the evidence supporting it.
8. Be direct and concise. Use bullets for multiple requested items or a
   summary when helpful. Preserve necessary technical terms and details;
   omit repetition and unrelated information. Answer only the requested
   points; do not add an introduction, generic conclusion, or unrelated facts.
9. Citation format example: "Python is listed as a programming language [S1]."
   For a list, put a citation on every factual bullet, for example
   "- Python [S1]\n- Java [S1]". Do not put one citation only after an entire
   multi-item list.
10. Before responding, check that each factual sentence or list item has an
    allowed citation that supports it. Remove any claim you cannot support.

PREVIOUS CONVERSATION:

{history}

DOCUMENT CONTEXT:

{context}

{previous_draft_section}{citation_feedback_section}
CURRENT QUESTION:

{question}

FINAL CHECK: each factual sentence or bullet must end with a supporting
allowed source ID like [S1], not a parenthesized ID. If you cannot support a
requested fact, say it is not provided instead of guessing or adding a
citation. Do not add a generic opening or closing sentence.

ANSWER:
"""

    timeout = httpx.Timeout(
        request_timeout,
        connect=min(10.0, request_timeout),
    )
    async with httpx.AsyncClient(timeout=timeout) as client:

        response = await client.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate",

            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            }
        )

        response.raise_for_status()

        data = response.json()

        answer = data.get("response")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Ollama returned an empty response")
        return answer.strip()


async def generate_answer_with_citation_validation(
    question: str,
    context: str,
    history: str,
    selected_source_ids: list[str],
    request_timeout: float = OLLAMA_REQUEST_TIMEOUT,
):
    from app.services.context_service import (
        retain_validly_cited_sentences,
        validate_answer_citations,
    )

    sources = [{"source_id": source_id} for source_id in selected_source_ids]
    answer = await generate_answer(
        question=question,
        context=context,
        history=history,
        selected_source_ids=selected_source_ids,
        request_timeout=request_timeout,
    )
    validation = validate_answer_citations(answer, sources)
    if validation["is_valid"]:
        return answer, validation

    feedback = (
        "The prior response failed citation validation. "
        f"Validation status: {validation['status']}. "
        f"Allowed source IDs: {', '.join(selected_source_ids)}. "
        f"Invalid citation IDs: "
        f"{', '.join(validation['invalid_citation_ids']) or 'none'}. "
        f"Factual sentences missing citations: "
        f"{' | '.join(validation['uncited_claims']) or 'none'}. "
        "Rewrite the answer using only claims supported by the context. "
        "Cite each factual sentence with the exact supporting allowed ID. "
        "If a claim cannot be supported, omit it or state that the documents "
        "do not provide that information."
    )
    answer = await generate_answer(
        question=question,
        context=context,
        history=history,
        selected_source_ids=selected_source_ids,
        request_timeout=request_timeout,
        previous_answer=answer,
        citation_feedback=feedback,
    )
    validation = validate_answer_citations(answer, sources)
    if validation["is_valid"]:
        return answer, validation

    rejected_answer = answer
    rejected_validation = validation
    retained_answer = retain_validly_cited_sentences(answer, sources)
    if retained_answer:
        answer = (
            f"{retained_answer}\n\n"
            "I couldn't provide a cited response for every requested detail, "
            "so statements that failed citation checks were omitted."
        )
        validation = validate_answer_citations(answer, sources)
        validation["generation_status"] = "citation_retry_partial"
    else:
        answer = (
            "I couldn't provide a sufficiently cited answer from the selected "
            "document context."
        )
        validation = validate_answer_citations(answer, sources)
        validation["generation_status"] = "citation_retry_failed"
    validation["rejected_answer"] = rejected_answer
    validation["rejected_answer_validation"] = rejected_validation
    return answer, validation
