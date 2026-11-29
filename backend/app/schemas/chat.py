
from datetime import datetime
from typing import Optional, Literal

from pydantic import BaseModel, Field, ConfigDict


# ==========================================
# CREATE SESSION
# ==========================================

class SessionCreate(BaseModel):

    title: str = Field(
        default="New Chat",
        max_length=255
    )

    document_id: Optional[str] = None


# ==========================================
# SESSION RESPONSE
# ==========================================

class SessionResponse(BaseModel):

    id: str
    title: str
    document_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# MESSAGE RESPONSE
# ==========================================

class MessageResponse(BaseModel):

    id: int

    session_id: str

    role: Literal["user", "assistant"]

    content: str

    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# SESSION DETAIL RESPONSE
# ==========================================

class SessionDetailResponse(SessionResponse):

    messages: list[MessageResponse] = []


# ==========================================
# CHAT REQUEST
# ==========================================

class ChatRequest(BaseModel):

    session_id: str

    question: str = Field(
        min_length=2,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )


# ==========================================
# CHAT RESPONSE
# ==========================================

class ChatResponse(BaseModel):

    success: bool

    session_id: str

    question: str

    answer: str

    sources: list[dict] = []

    citation_validation: dict = {
        "status": "not_required",
        "has_citations": False,
        "citation_required": False,
        "missing_citations": False,
        "valid_citation_ids": [],
        "invalid_citation_ids": [],
        "uncited_claims": [],
        "citation_count": 0,
        "valid_citation_count": 0,
        "citation_validity": None,
        "factual_claim_count": 0,
        "cited_claim_count": 0,
        "citation_coverage": None,
        "semantic_verification": {
            "status": "not_performed",
            "reason": (
                "Citation validation checks syntax and selected source IDs, "
                "not whether cited text supports each claim."
            ),
        },
        "is_valid": True,
    }
