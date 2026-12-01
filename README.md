# Cognexa AI

Cognexa AI is a local-first AI document intelligence application for uploading PDF documents, indexing their content, and asking document-grounded questions with source citations.

## Features

- Drag-and-drop PDF upload with type and 15 MB size validation
- PDF text extraction, cleaning, chunking, and page metadata
- PostgreSQL document, chunk, chat-session, and message persistence
- Local Qdrant vector storage
- Sentence-Transformer embeddings
- BM25 keyword search with reciprocal rank fusion
- Cross-encoder reranking and token-aware context selection
- Ollama answer generation using `llama3.2` or `qwen2.5:3b`
- Stable source IDs and citation validation
- Persistent chat history and document-associated sessions
- Claim-verification and RAG evaluation infrastructure
- Responsive public landing page, reusable Cognexa network logo, and dark-by-default persistent theme
- Two-way landing/workspace navigation with refresh and browser-history support
- React workspace with dashboard, document library, assistant, and chat history

## Architecture

```text
React/Vite UI
     |
     | REST API
     v
FastAPI
  ├── PostgreSQL       Document/chunk/chat metadata
  ├── PyMuPDF          PDF text extraction
  ├── SentenceTransformers + Qdrant
  ├── BM25 + RRF       Hybrid retrieval
  ├── CrossEncoder     Reranking
  └── Ollama           Local answer generation
```

### RAG Pipeline

1. Upload and validate a PDF.
2. Extract text and preserve page boundaries.
3. Create chunks and generate 384-dimensional embeddings.
4. Persist document metadata and chunks in PostgreSQL.
5. Store vectors and payloads in the local Qdrant database.
6. Retrieve candidates from Qdrant and PostgreSQL BM25.
7. Fuse rankings with reciprocal rank fusion.
8. Rerank candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
9. Select a stable, budgeted context and assign source IDs (`S1`-`S5`).
10. Generate a grounded answer with Ollama.
11. Validate citation syntax and evidence coverage.

## Technology Stack

- Frontend: React 19, Vite 8, Tailwind CSS, Axios, Lucide React
- Backend: Python 3.11, FastAPI, SQLAlchemy, Pydantic
- Data: PostgreSQL, Qdrant
- Retrieval: Sentence Transformers, rank-bm25, CrossEncoder
- Generation: Ollama
- PDF: PyMuPDF
- Evaluation: RAGAS, datasets, pandas

## Project Structure

```text
backend/
  app/
    core/          Database configuration
    routes/        Document, chat, and session APIs
    schemas/       Request and response models
    services/      PDF, retrieval support, Ollama, citations, chat
  rag/             Embeddings, Qdrant, BM25, hybrid search
  evaluation/      Claim verification and RAG evaluation
frontend/
  src/             Landing page, themed React workspace, and centralized API client
storage/           Local uploaded PDFs and Qdrant data
```

## Prerequisites

- Python 3.11
- Node.js and npm
- PostgreSQL
- Ollama
- Optional: Docker Desktop for PostgreSQL/Qdrant containers

## Environment Setup

Create the backend environment file:

```powershell
Copy-Item backend/.env.example backend/.env
```

Update `DATABASE_URL`, `OLLAMA_BASE_URL`, and `OLLAMA_MODEL`. The example is safe to commit and contains no real credentials.
`OLLAMA_REQUEST_TIMEOUT` sets the per-generation timeout in seconds (default
300); a chat may perform a second generation to repair citations. Set the
frontend chat timeout above twice that value to allow both attempts to finish.

Supported configured Ollama models include:

```text
llama3.2
qwen2.5:3b
```

Pull at least one model:

```powershell
ollama pull llama3.2
```

Frontend environment configuration is optional:

```text
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_CHAT_REQUEST_TIMEOUT_MS=630000
```

For local development, copy the frontend example with
`Copy-Item frontend/.env.example frontend/.env` before starting Vite.
The backend allows one process to use its local Qdrant data directory at a
time. Stop an existing backend process before starting another instance.
Starting a second backend against the same local Qdrant directory fails with
an explicit storage lock error. Use one Uvicorn worker and do not use
`--reload`: reload can overlap local-Qdrant workers and leave the API
unresponsive. Restart the backend manually after Python changes.

## PostgreSQL

Create a database and user, then set `DATABASE_URL` using SQLAlchemy/Psycopg format:

```text
postgresql+psycopg://postgres:password@localhost:5433/cognexa_db
```

The application creates tables automatically at startup. It does not delete existing records.

## Start the Backend

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If the virtual environment is not present:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation is available at `http://127.0.0.1:8000/docs`.

## Start the Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Application and external-service status |
| POST | `/api/documents/upload` | Upload and index a PDF |
| GET | `/api/documents/` | List documents |
| GET | `/api/documents/{id}/chunks` | Read document chunks |
| DELETE | `/api/documents/{id}` | Delete a document and vectors |
| POST | `/api/sessions/` | Create a chat session |
| GET | `/api/sessions/` | List chat sessions |
| GET | `/api/sessions/{id}` | Read a session and messages |
| DELETE | `/api/sessions/{id}` | Delete a chat session |
| POST | `/api/chat/` | Generate a document-grounded answer |

## Testing

Run from `backend/`:

```powershell
python -m pytest -q
python -m compileall -q app evaluation
python -m pip check
```

Run the frontend build:

```powershell
cd frontend
npm run build
npm run lint
```

## Evaluation

The existing evaluation scripts measure citation quality and claim-verification behavior. Historical evaluation artifacts and datasets must remain unchanged unless intentionally updated as part of a separate evaluation experiment.

RAGAS metric execution can be timeout-sensitive depending on the local environment. The repository preserves the evaluation infrastructure and records unavailable or failed metrics rather than inventing successful results.

## Screenshots

Add recruiter-facing screenshots here after running the application:

- Dashboard
- PDF document library
- Document detail
- Grounded AI chat
- Citation evidence cards

## Known Limitations

- Scanned PDFs require OCR because text extraction depends on embedded PDF text.
- Ollama must be running locally for answer generation.
- PostgreSQL and Qdrant must be available for full persistence and retrieval.
- The existing local Qdrant implementation uses local storage, not a separately managed Qdrant server.
- Document and chat operations are local and do not include production authentication.
