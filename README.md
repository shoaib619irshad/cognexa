# Cognexa — Enterprise AI Knowledge & Workflow Assistant

Cognexa is a full-stack, text- and voice-enabled enterprise AI assistant that helps employees find answers grounded in internal documents and perform controlled support-ticket workflows with explicit human approval.

It combines **FastAPI**, **async PostgreSQL (SQLAlchemy 2.0 + Alembic)**, **Pinecone** semantic retrieval, **OpenRouter** (OpenAI-compatible LLM & embeddings), **LangGraph** orchestration, local **`faster-whisper`** speech-to-text, **`edge-tts`** neural speech playback, and a clean **Tailwind CSS** web interface served directly by FastAPI (no separate frontend build step required).

---

## Key Features

- **JWT Auth & Workspace RBAC:** Argon2id password hashing (`pwdlib`), typed short-lived access + rotating refresh JWTs (`pyjwt`), workspace-scoped tenant isolation, and `admin` vs `employee` permissions.
- **Document Ingestion Pipeline:** Admin-only PDF/TXT upload with validation (extension allowlist, size limit, `%PDF-` magic bytes, SHA-256 deduplication, path-traversal guards), background processing (`pending → processing → ready/failed`), page-preserving `cl100k_base` token chunking (`600` tokens / `100` overlap), deterministic Pinecone vector IDs, safe retries, and delete-vectors-before-DB consistency.
- **Built-in Read-Only Document Viewer:** Employees can preview `ready` PDF and TXT policies directly in-app via an authenticated streaming endpoint (`GET /documents/{id}/content`); admins also get job statuses, chunk counts, retries, and deletes.
- **Grounded RAG Chat with Strict Citation Validation:** Retrieves top-`k` chunks from the workspace's Pinecone namespace, wraps retrieved text inside escaped `<source>` tags (prompt-injection boundary), uses structured output, validates citations server-side against actually retrieved chunks, and refuses ungrounded questions instead of hallucinating.
- **Stateful LangGraph Agent Workflow:** Single bounded graph handling:
  - `knowledge` — RAG Q&A
  - `ticket_lookup` — single ticket lookup by UUID **or** authorized list/count with optional status filter (*"How many open tickets do I have?"*)
  - `create_ticket` & `mixed` — combines policy answers with ticket argument extraction, asks for missing details (rejects vague requests), pauses with a PostgreSQL-persisted `pending` action card supporting **inline title/description edits** before execution
  - `greeting` — natural greetings and capability overview
  - `unsupported` — honest refusal for out-of-scope requests (emails, refunds, live web/weather)
- **Human-in-the-Loop Approval & Idempotency:** Tickets are never written until the user clicks **Approve & Create Ticket** (`POST .../confirm`). Protected by `SELECT ... FOR UPDATE`, unique `idempotency_key`, owner verification, and `409 Conflict` on duplicate approvals. Admins can update ticket status (`open`, `in_progress`, `resolved`, `closed`).
- **Voice Input & Output:** Push-to-talk browser recording → local `faster-whisper` transcription into the editable chat input (same pipeline as typed chat); optional per-message **Listen / Stop** neural MP3 playback via `edge-tts`. Text chat stays fully usable if speech fails.

---

## Architecture

```mermaid
flowchart TD
    U[Web UI: Tailwind CSS + JS<br/>Text, Voice & Document Viewer] --> A[FastAPI REST API<br/>JWT Auth, RBAC & Static UI]
    A --> G[LangGraph Stateful Agent]
    A --> I[Background Ingestion<br/>PDF/TXT → Clean → Chunk]
    A --> S[Speech Adapters<br/>faster-whisper STT / edge-tts TTS]
    G --> R[RAG Retrieval &<br/>Citation Validator]
    G --> T[Authorized Ticket Tools<br/>get / list / create]
    R --> V[(Pinecone<br/>namespace = workspace_id)]
    R --> L[LLM & Embeddings<br/>OpenRouter / OpenAI]
    I --> L
    I --> V
    I --> F[Local File Storage<br/>storage/uploads]
    I --> D[(PostgreSQL<br/>9 tables, Alembic async)]
    T --> D
    A --> D
```

### LangGraph Turn Workflow

```mermaid
flowchart TD
    S[START: server-verified user/workspace/history] --> C[classify_intent]
    C -->|knowledge| R[retrieve_and_answer]
    C -->|ticket_lookup| K[lookup_ticket<br/>by ID or list/count]
    C -->|create_ticket / mixed| P[gather_ticket_and_policy]
    C -->|greeting| H[handle_greeting]
    C -->|unsupported| X[explain_limitation]
    P -->|missing details| Q[ask_for_details]
    P -->|complete args| W[save pending agent_action]
    R --> E[END]
    K --> E
    Q --> E
    W --> E
    H --> E
    X --> E
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend / API | Python 3.13, FastAPI, Pydantic v2, `pydantic-settings`, Uvicorn |
| Database | PostgreSQL 16, async SQLAlchemy 2.0 (`asyncpg`), Alembic |
| Auth & Security | Argon2id (`pwdlib`), JWT (`pyjwt`), workspace-scoped authorization |
| AI / RAG / Agent | LangGraph, `langchain-openai`, `langchain-text-splitters`, `tiktoken`, `pypdf` |
| Providers | OpenRouter (preferred) or OpenAI (`openai/text-embedding-3-small`, `openai/gpt-4o-mini`) |
| Vector Store | Pinecone (`1536` dims, `cosine`, serverless, dense manual vectors) |
| Voice | Local `faster-whisper` (STT via PyAV 16 kHz decoding) + `edge-tts` (neural MP3 TTS) |
| Frontend | Single-page HTML / vanilla JS + Tailwind CSS CDN (served by FastAPI) |
| Testing | `pytest`, `pytest-asyncio`, `httpx` (`ASGITransport`) |
| Packaging & Containers | `uv`, Docker, Docker Compose |

---

## Prerequisites

1. **OpenRouter API key** (or direct OpenAI API key)
2. **Pinecone API key** and a **manual dense serverless index**:
   - Dimensions: **`1536`** (matches `openai/text-embedding-3-small`)
   - Metric: **`cosine`**
   - Type: **Dense** (manual / bring-your-own-vectors — *not* integrated embedding)
3. Either **Docker Desktop** *(easiest)* **or** local **Python 3.13 + `uv` + PostgreSQL**

---

## Quick Start — Docker Compose

1. **Copy `.env.example` to `.env` and fill in your secrets:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Generate a strong `SECRET_KEY` (≥32 bytes):
   ```powershell
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
   Set at minimum: `SECRET_KEY`, `DEFAULT_WORKSPACE_NAME`, `SEED_ADMIN_EMAIL`, `SEED_ADMIN_PASSWORD`, `OPENROUTER_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_INDEX_NAME`.

   *(Note: inside Docker Compose, `DATABASE_URL` is automatically overridden to connect to the `db` container. You can optionally set `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `API_PORT` in `.env`.)*

2. **Build and start PostgreSQL + FastAPI:**
   ```powershell
   docker compose up --build -d
   ```
   Migrations (`alembic upgrade head`) and the idempotent workspace/admin seed (`python -m scripts.seed`) run automatically when the API container starts (`SEED_ADMIN_PASSWORD` must be set in `.env`).

3. **Open the app:**
   - Web UI: `http://localhost:8000/`
   - Swagger API Docs: `http://localhost:8000/docs`
   - Health Check: `http://localhost:8000/health`

4. **Stop services (keeps DB, uploads, and Whisper cache volumes):**
   ```powershell
   docker compose down
   ```

> **Note:** On the very first voice transcription, `faster-whisper` downloads the ~140 MB `base` model into the persistent `hf_cache` Docker volume.

---

## Quick Start — Local Development (`uv`)

1. **Install dependencies:**
   ```powershell
   uv sync
   ```
2. **Create `.env` from [.env.example](.env.example)** and ensure a local PostgreSQL database (e.g., `cognexa`) exists.
3. **Run database migrations:**
   ```powershell
   uv run alembic upgrade head
   ```
4. **Seed workspace and admin user:**
   ```powershell
   uv run python -m scripts.seed
   ```
5. **Start the dev server:**
   ```powershell
   uv run uvicorn app.main:app --reload
   ```

---

## Environment Variables

See [.env.example](.env.example) for all supported keys:

| Variable | Required | Default | Description |
|---|---|---|---|
| `DATABASE_URL` | Yes | — | `postgresql+asyncpg://user:pass@localhost:5432/cognexa` |
| `SECRET_KEY` | Yes | — | HS256 signing secret (use ≥32 random bytes) |
| `JWT_ALGORITHM` | No | `HS256` | JWT signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | No | `30` | Access token lifetime |
| `REFRESH_TOKEN_EXPIRE_DAYS` | No | `7` | Refresh token lifetime |
| `SQL_ECHO` | No | `false` | Log SQL queries when debugging |
| `DEFAULT_WORKSPACE_NAME` | Seed/Register | `Cognexa Demo` | Workspace assigned to demo users |
| `SEED_ADMIN_EMAIL` | Seed | `admin@cognexa.local` | Initial workspace admin email |
| `SEED_ADMIN_PASSWORD` | Seed | — | Initial admin password (≥6 chars, used only by `scripts/seed.py`) |
| `OPENROUTER_API_KEY` | For AI | — | Preferred key for LLM & embeddings |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | OpenRouter base URL |
| `OPENAI_API_KEY` | Fallback | — | Used only if `OPENROUTER_API_KEY` is unset |
| `EMBEDDING_MODEL` | No | `openai/text-embedding-3-small` | Must match Pinecone index dimension (`1536`) |
| `LLM_MODEL` | No | `openai/gpt-4o-mini` | Chat & routing model |
| `PINECONE_API_KEY` | For RAG | — | Pinecone API key |
| `PINECONE_INDEX_NAME` | No | `cognexa-docs` | Dense `1536`-dim `cosine` index |
| `RAG_TOP_K` | No | `5` | Retrieved chunks per query |
| `RAG_HISTORY_MESSAGES` | No | `6` | Recent messages passed for context |
| `UPLOAD_DIR` | No | `storage/uploads` | Local upload path outside static routes |
| `MAX_UPLOAD_SIZE_MB` | No | `10` | Max PDF/TXT upload size |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | No | `600` / `100` | `cl100k_base` chunking parameters |
| `STT_MODEL` / `STT_DEVICE` / `STT_COMPUTE_TYPE` | No | `base` / `cpu` / `int8` | `faster-whisper` configuration |
| `TTS_VOICE` | No | `en-US-AriaNeural` | `edge-tts` voice |

---

## REST API Overview

| Group | Method & Route | Access | Purpose |
|---|---|---|---|
| **Health** | `GET /health` | Public | API + PostgreSQL readiness (no secrets) |
| **Auth** | `POST /auth/register` | Public | Create employee account in demo workspace |
| | `POST /auth/login` | Public | JSON login → access + refresh JWTs |
| | `POST /auth/refresh` | Public | Rotate refresh + access JWT pair |
| | `GET /auth/me` | Auth | Authenticated user profile |
| **Documents** | `POST /documents` | Admin | Upload PDF/TXT & queue ingestion (`202`) |
| | `GET /documents` | Auth | List docs (`ready` only for employees) |
| | `GET /documents/{id}` | Auth | Metadata, chunk count & latest job |
| | `GET /documents/{id}/content` | Auth | Inline PDF/TXT preview (`nosniff`) |
| | `POST /documents/{id}/retry` | Admin | Retry failed ingestion (`202`) |
| | `DELETE /documents/{id}` | Admin | Delete Pinecone vectors, DB rows & file |
| **Chat & Agent** | `POST /conversations` | Auth | Create private conversation thread |
| | `GET /conversations` | Auth | List own conversations |
| | `GET /conversations/{id}/messages` | Auth | Load thread history |
| | `POST /conversations/{id}/messages` | Auth | Run LangGraph turn (`knowledge` / `ticket_lookup` / `create_ticket` / `mixed` / `greeting` / `unsupported`) |
| | `GET /conversations/{id}/actions` | Auth | Load pending/past confirmation cards |
| | `PATCH /conversations/{id}/actions/{action_id}` | Auth | Edit pending ticket args before approval |
| | `POST /conversations/{id}/actions/{action_id}/confirm` | Auth | Approve (idempotent write) or reject |
| | `DELETE /conversations/{id}` | Auth | Delete own conversation |
| **Tickets** | `GET /tickets` | Auth | List own tickets (all workspace tickets for admin) |
| | `GET /tickets/{id}` | Auth | Authorized ticket lookup |
| | `PATCH /tickets/{id}/status` | Admin | Update status (`open`, `in_progress`, `resolved`, `closed`) |
| **Speech** | `POST /speech/transcribe` | Auth | Transcribe recorded audio (`faster-whisper`) |
| | `POST /speech/synthesize` | Auth | Synthesize owned assistant reply to MP3 (`edge-tts`) |

---

## Testing

Run the automated test suite (uses isolated fakes/mocks — no paid API calls required):

```powershell
uv run pytest -v
```

Current status: **`46 passed`** covering auth/RBAC, typed JWT & refresh rotation, upload validation & traversal guards, extraction/chunking, ingestion & stale-vector cleanup, RAG citation filtering & prompt-injection escaping, LangGraph routing, mixed requests, inline pending-action editing, approval/duplicate/cross-user guards, ticket status controls, speech auth & resilience, document viewer authorization, and UI serving.

---