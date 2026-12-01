
from fastapi import APIRouter, Depends, HTTPException
import httpx
import os
import logging
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.core.database import get_db
from app.models import ChatSession
from app.schemas.chat import ChatRequest, ChatResponse

from app.services.reranker import rerank_chunks

from app.services.chat_service import (
    save_message,
    get_chat_history,
    format_chat_history,
    update_session_title
)

from app.services.llm_service import generate_answer_with_citation_validation
from app.services.context_service import (
    select_context,
    validate_answer_citations,
)
from rag.hybrid_search import hybrid_search


router = APIRouter(
    prefix="/api/chat",
    tags=["AI Chat"]
)
logger = logging.getLogger(__name__)


# ==========================================
# CHAT WITH DOCUMENTS + HISTORY
# ==========================================

@router.post("/", response_model=ChatResponse)
async def chat_with_documents(
    request: ChatRequest,
    db: Session = Depends(get_db)
):

    try:

        # 1. FIND CHAT SESSION

        session = (
            db.query(ChatSession)
            .filter(ChatSession.id == request.session_id)
            .first()
        )

        if not session:
            raise HTTPException(
                status_code=404,
                detail="Chat session not found"
            )

        # 2. GET PREVIOUS CONVERSATION

        previous_messages = get_chat_history(
            db=db,
            session_id=session.id,
            limit=10
        )

        history = format_chat_history(previous_messages)

        # 3. UPDATE SESSION TITLE

        update_session_title(
            db=db,
            session=session,
            question=request.question
        )

        # 4. HYBRID SEARCH - RETRIEVE 20 CANDIDATES

        candidates = hybrid_search(
            db=db,
            query=request.question,
            document_id=session.document_id,
            limit=20,
            candidate_limit=20
        )

        print(f"Hybrid search retrieved {len(candidates)} candidates")

        # 5. CROSS-ENCODER RERANKING - TOP 5

        results = rerank_chunks(
            query=request.question,
            documents=candidates,
            top_k=5
        )

        print(f"Cross-Encoder selected {len(results)} chunks")

        # 6. PREPARE BUDGETED DOCUMENT CONTEXT

        context, sources = select_context(results)

        if not context:
            answer = (
                "The uploaded documents do not contain sufficient "
                "information to answer this question."
            )
            citation_validation = validate_answer_citations(answer, sources)
        else:
            selected_source_ids = [
                source["source_id"]
                for source in sources
            ]

            # 7. GENERATE AI ANSWER USING OLLAMA

            answer, citation_validation = await generate_answer_with_citation_validation(
                question=request.question,
                context=context,
                history=history,
                selected_source_ids=selected_source_ids
            )

        # 8. SAVE USER MESSAGE

        save_message(
            db=db,
            session_id=session.id,
            role="user",
            content=request.question
        )

        # 9. SAVE AI RESPONSE

        save_message(
            db=db,
            session_id=session.id,
            role="assistant",
            content=answer
        )

        # 10. UPDATE SESSION TIMESTAMP

        session.updated_at = func.now()

        # 11. COMMIT CONVERSATION

        db.commit()

        return {
            "success": True,
            "session_id": session.id,
            "question": request.question,
            "answer": answer,
            "sources": sources,
            "citation_validation": citation_validation
        }

    except HTTPException:
        db.rollback()
        raise

    except httpx.TimeoutException:
        db.rollback()
        raise HTTPException(
            status_code=504,
            detail="The local Ollama request timed out. Try a shorter question or increase the timeout.",
        )

    except httpx.ConnectError:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Ollama is unavailable. Start Ollama and ensure it is running on "
                   f"{os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}.",
        )

    except httpx.HTTPStatusError as exc:
        db.rollback()
        status_code = exc.response.status_code
        if status_code == 404:
            detail = (
                f"Ollama model '{os.getenv('OLLAMA_MODEL', 'llama3.2')}' is not downloaded. "
                "Run `ollama pull` for the configured model."
            )
        else:
            detail = "Ollama returned an error while generating the answer."
        raise HTTPException(status_code=502, detail=detail)

    except Exception:
        db.rollback()
        logger.exception("Chat processing failed")
        raise HTTPException(
            status_code=500,
            detail="Chat processing failed. Please check backend logs.",
        )
