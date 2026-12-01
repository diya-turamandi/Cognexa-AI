# Cognexa AI

**Transform personal documents into searchable knowledge.**

Cognexa AI is a local-first document intelligence app for uploading PDFs, searching their contents, and asking questions answered with retrieved evidence and citations. It combines hybrid retrieval, reranking, and locally run Ollama models in a responsive React workspace.

## What it does

- Upload and index PDF files (up to 15 MB each), with page-aware text extraction and chunking.
- Persist documents, chunks, chat sessions, and messages in PostgreSQL.
- Store and search document embeddings in local Qdrant.
- Retrieve evidence with semantic search and BM25 keyword search, fuse rankings with reciprocal rank fusion, then rerank with a cross-encoder.
- Select a bounded context for Ollama and display source citations with answers.
- Browse documents, inspect extracted chunks, and return to persistent chat sessions.
- Use a responsive, dark-by-default interface with a saved theme preference.
- Evaluate retrieval, answer quality, citations, and claim verification with the existing evaluation tools.

## How the RAG pipeline works

```text
PDF upload
  → extract text and page metadata
  → chunk text and create 384-dimensional embeddings
  → save document data in PostgreSQL and vectors in Qdrant
  → retrieve semantic and BM25 candidates
  → fuse rankings (RRF) and rerank with a cross-encoder
  → select context and generate a local Ollama response
  → validate and display citations with the answer
```

## Technology

| Layer | Technologies |
|---|---|
| Frontend | React 19, Vite, Tailwind CSS, Axios, Lucide |
| API | Python 3.11, FastAPI, SQLAlchemy, Pydantic |
| Persistence | PostgreSQL, local Qdrant |
| Retrieval | Sentence Transformers, BM25, reciprocal rank fusion, CrossEncoder |
| Generation | Ollama (`llama3.2` or `qwen2.5:3b`) |
| PDF and evaluation | PyMuPDF, RAGAS, claim-verification tools |

## Requirements

- Python 3.11
- Node.js and npm
- PostgreSQL
- Ollama with a supported model

Qdrant uses local storage; a separate Qdrant server is not required. The embedding and reranking models may download their model files the first time they are used.

## Run locally (Windows PowerShell)

### 1. Configure services

Create a PostgreSQL database (the example configuration uses `cognexa_db`) and copy the environment templates from the repository root:

```powershell
Copy-Item backend\.env.example backend\.env
Copy-Item frontend\.env.example frontend\.env
```

Set `DATABASE_URL` to match your local PostgreSQL user, password, port, and database. The environment templates document these settings:

| Variable | Purpose | Example default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql+psycopg://postgres:change-me@localhost:5433/cognexa_db` |
| `OLLAMA_BASE_URL` | Local Ollama endpoint | `http://localhost:11434` |
| `OLLAMA_MODEL` | Answer-generation model | `llama3.2` |
| `OLLAMA_REQUEST_TIMEOUT` | Per-generation timeout in seconds | `300` |
| `COGNEXA_CONTEXT_MAX_CHARS` | Maximum selected context size | `12000` |
| `COGNEXA_CONTEXT_HISTORY_RESERVE_CHARS` | Context budget reserved for chat history | `3000` |
| `COGNEXA_CONTEXT_PROMPT_RESERVE_CHARS` | Context budget reserved for the prompt | `2000` |
| `VITE_API_BASE_URL` | Backend URL used by Vite | `http://127.0.0.1:8000` |
| `VITE_CHAT_REQUEST_TIMEOUT_MS` | Frontend chat request timeout | `630000` |

Start Ollama and pull a model if needed:

```powershell
ollama pull llama3.2
```

The frontend template uses `http://127.0.0.1:8000` for the API and configures a longer chat timeout for local generation.

### 2. Start the backend

In a PowerShell terminal from the repository root:

```powershell
Set-Location backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If `.venv` and the dependencies already exist, activate the environment and run only the final Uvicorn command.

### 3. Start the frontend

In a second terminal from the repository root:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and service status at [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health).

> **Local Qdrant note:** run one backend process against the local Qdrant data directory. Do not start multiple Uvicorn workers or use `--reload`; overlapping processes can lock the local vector store. Restart the backend manually after Python changes.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Check application and service status |
| `POST` | `/api/documents/upload` | Upload and index a PDF |
| `GET` | `/api/documents/` | List indexed documents |
| `GET` | `/api/documents/{id}/chunks` | Retrieve a document's chunks |
| `DELETE` | `/api/documents/{id}` | Delete a document and its vectors |
| `POST` | `/api/sessions/` | Create a chat session |
| `GET` | `/api/sessions/` | List chat sessions |
| `GET` | `/api/sessions/{id}` | Get a session and its messages |
| `DELETE` | `/api/sessions/{id}` | Delete a chat session |
| `POST` | `/api/chat/` | Generate a document-grounded answer |

## Development checks

Run backend commands from `backend/`:

```powershell
python -m pytest -q
python -m compileall -q app evaluation
python -m pip check
```

Run frontend commands from `frontend/`:

```powershell
npm run lint
npm run build
```

The configured frontend linter is Oxlint. The RAG evaluation utilities are under `backend/evaluation/`; see its README for dataset validation and RAGAS evaluation commands. Evaluation runs may require the source documents, local services, and configured Ollama models. Preserve existing datasets and historical evaluation results when running experiments.

## Project layout

```text
backend/
  app/          FastAPI routes, database models, and services
  rag/          PDF processing, embeddings, retrieval, and vector storage
  evaluation/   RAGAS and claim-verification evaluation
  migrations/   Database migrations
frontend/
  src/          React landing page, workspace, and API client
  public/       Static assets and Cognexa branding
```

## Notes and limitations

- Scanned PDFs without an embedded text layer require OCR, which is not currently included.
- PostgreSQL, Ollama, and the local Qdrant store must be available for the full application workflow.
- The project is local-first and does not currently include production authentication or multi-user access controls.
