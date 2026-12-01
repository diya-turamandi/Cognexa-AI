
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
import httpx
import os
import logging

from app.core.database import Base, engine
from app import models
from app.routes import chat, sessions

from app.routes import documents


app = FastAPI(
    title="Cognexa AI",
    description="Your AI-powered personal knowledge management system",
    version="2.0.0"
)
logger = logging.getLogger(__name__)


@app.on_event("startup")
def initialize_database():
    Base.metadata.create_all(bind=engine)


@app.on_event("shutdown")
def close_vector_store():
    from rag.vector_store import close_vector_store as close_qdrant
    close_qdrant()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)



app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(sessions.router)

@app.get("/")
def home():
    return {
        "message": "Welcome to Cognexa AI",
        "status": "running"
    }


@app.get("/api/health")
def health_check():
    services = {}

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        services["postgresql"] = "connected"
    except Exception:
        logger.warning("PostgreSQL health check failed", exc_info=True)
        services["postgresql"] = "unavailable"

    try:
        from rag.vector_store import client
        client.get_collections()
        services["qdrant"] = "connected"
    except Exception:
        logger.warning("Qdrant health check failed", exc_info=True)
        services["qdrant"] = "unavailable"

    try:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        with httpx.Client(timeout=3.0) as client:
            response = client.get(f"{ollama_url.rstrip('/')}/api/tags")
            response.raise_for_status()
        services["ollama"] = "connected"
    except Exception:
        logger.warning("Ollama health check failed", exc_info=True)
        services["ollama"] = "unavailable"

    healthy = all(
        service == "connected"
        for service in services.values()
    )

    return {
        "success": healthy,
        "status": "healthy" if healthy else "degraded",
        "application": "Cognexa AI",
        "services": services,
    }
