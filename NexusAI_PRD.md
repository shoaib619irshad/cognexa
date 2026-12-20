# NexusAI — Enterprise AI Knowledge & Workflow Assistant
## Product Requirements Document (PRD)

**Version:** 1.0 | **Status:** Proposed | **Date:** 18 December 2026  
**Project owner:** Shoaib Irshad | **Type:** Independent portfolio project

---

## 1. Executive summary

NexusAI is a text- and voice-enabled enterprise assistant that helps employees discover information from their organization's documents and carry out approved operational tasks through AI agents. It combines a Retrieval-Augmented Generation (RAG) knowledge base with a stateful agent workflow, a conversational interface, and integrations with controlled business tools.

The first release will be a functional, locally runnable portfolio application. It will use the developer's existing API credentials and infrastructure where available, without requiring a paid cloud deployment. The architecture will allow providers and storage components to be replaced independently.

## 2. Problem and product vision

Employees often spend time searching scattered policy documents, manuals, product guides and FAQs. They may then need to open a separate application to report an issue or check a support request. Traditional chatbots can answer generic questions but may invent details, lack access to internal knowledge, or be unable to take action.

NexusAI will provide one interface to:
- Ask a question about company documents and receive a grounded answer with source references.
- Search across documents using semantic similarity.
- Query approved internal tools and initiate supported workflows.
- Interact through text or recorded voice, with optional spoken responses.
- Review previous conversations and manage knowledge sources.

**Example scenario:** An employee asks, “What is our equipment replacement policy, and can you create a request for my damaged laptop?” NexusAI retrieves the relevant policy, cites it, gathers required details, asks for confirmation and creates a support ticket using a controlled tool.

## 3. Target users

| User | Goal |
|---|---|
| Employee / knowledge user | Find trustworthy information and perform routine support tasks. |
| Workspace administrator | Manage users, documents, indexing and permitted tools. |
| Portfolio reviewer | Demonstrate and evaluate RAG, agents, speech and backend design using synthetic company data. |

## 4. Scope and priorities

### Must-have: MVP
- Authentication and role-based permissions (admin and employee).
- A demo organization with synthetic policies and FAQs.
- Document upload, listing, deletion, processing status and indexing.
- PDF and plain-text ingestion, text cleaning, chunking and embedding.
- Pinecone-backed semantic retrieval (local vector store fallback if access is unavailable).
- Grounded chat with citations, conversation history and an insufficient-evidence response.
- LangGraph workflow with intent routing, retrieval, tool calling and response generation.
- Two narrow business tools: support-ticket lookup and ticket creation.
- Explicit user confirmation before creating or changing records.
- Push-to-talk / recorded audio transcription using Whisper or an available STT provider.
- Optional TTS playback for the final answer.
- FastAPI interfaces, persistent database, a simple web UI and local run instructions.

### Should-have: after the MVP is stable
- Multiple organizations with isolated documents, users and conversation data.
- DOCX support, document re-indexing and retryable background jobs.
- Streaming text responses and configurable retrieval settings.
- Basic evaluation dashboard: latency, token usage, answer quality and tool calls.
- Dockerized deployment, with AWS S3 or other object storage as an optional extension.

### Out of scope for this version
- Enterprise SSO, live telephone calls, autonomous high-impact financial operations, unrestricted web access, arbitrary code execution, custom LLM training and production deployment guarantees.
- Actual employer data, private client records or real customer support systems. Demo data and controlled simulated business tools will be used instead.

## 5. Functional requirements

| ID | Requirement | Priority / acceptance condition |
|---|---|---|
| FR-01 | User authentication and roles | Must: signed-in employees can chat; only admins can manage the knowledge base. |
| FR-02 | Upload and validate documents | Must: accept supported non-empty files within configurable size limits; reject unsupported formats. |
| FR-03 | Index documents | Must: extract text, preserve page/source metadata, chunk content, create embeddings and upsert vectors. Show pending, processing, ready or failed. |
| FR-04 | Manage indexed knowledge | Must: source listing and deletion remove associated vectors and prevent subsequent retrieval of deleted content. Failed indexing can be retried. |
| FR-05 | Knowledge Q&A | Must: retrieve relevant chunks, supply context to the LLM, and return a readable answer with source names and page numbers when available. |
| FR-06 | Missing evidence | Must: answer “I could not find that in the available documents” or ask for clarification when evidence is insufficient; never fabricate a citation. |
| FR-07 | Conversation history | Must: persist threads and messages and reload them for the authorized user. |
| FR-08 | Agent orchestration | Must: route knowledge, support-tool, mixed and unsupported requests; persist workflow state and bound retries/tool executions. |
| FR-09 | Read-only tool | Must: look up a support ticket by ID only if the caller has permission. |
| FR-10 | Write tool | Must: collect ticket title and description, display the exact proposed action, and require explicit confirmation before creating one ticket. Reject or cancel without creating anything. |
| FR-11 | Voice input | Must: accept recorded audio, generate a transcript, allow the user to edit it and submit it as a chat message. |
| FR-12 | Voice output | Must: allow a user to request audio for a completed assistant answer; text chat remains usable if speech fails. |
| FR-13 | Observability | Must: record request ID, workflow route, outcome, latency and provider errors; avoid storing secrets or raw private content in logs. |
| FR-14 | Tenant isolation | Should: enforce workspace authorization at database, storage and vector retrieval layers; test that documents cannot cross workspaces. |

## 6. User journeys

### A. Admin adds organization knowledge
1. Admin signs in and uploads a PDF or text document.
2. API validates the file and creates a document record.
3. Ingestion worker extracts text and preserves source metadata.
4. Text is split into overlapping chunks; chunks are embedded and indexed.
5. The interface updates the document status and displays errors or retry options if needed.

### B. Employee asks a question
1. Employee opens a conversation and types a query.
2. LangGraph classifies the request and routes it to the knowledge retrieval node.
3. RAG retrieves authorized document chunks from the vector store.
4. The LLM generates a grounded answer, or declines to answer without sufficient context.
5. The answer and source references appear in the conversation and are saved.

### C. Employee asks the assistant to perform a task
1. Employee requests a support ticket or ticket-status lookup.
2. The agent identifies the tool, validates arguments and checks authorization.
3. For create requests, the workflow pauses and presents a confirmation summary.
4. On approval, the tool executes against the demo support-ticket service; on cancellation, nothing changes.
5. The result is returned with the ticket ID and stored in the thread.

### D. Voice conversation
1. Employee records a short question.
2. STT transcribes the recording; employee can edit before sending.
3. The same text-based agent workflow processes the question.
4. Employee optionally requests TTS playback of the answer.

## 7. System architecture

```mermaid
flowchart TD
    U[Web UI: text and voice] --> A[FastAPI: auth and REST endpoints]
    U -->|Audio upload| S[Whisper / STT adapter]
    S --> A
    A --> G[LangGraph workflow]
    G --> R[LangChain retriever and RAG]
    G --> T[Authorized support tools]
    R --> V[(Pinecone or local vector store)]
    R --> L[OpenAI LLM]
    T --> D[(PostgreSQL)]
    T -->|Tool results| G
    G --> L
    L --> A
    A --> D
    A -->|Optional spoken response| O[TTS adapter]
    O --> U
    A --> U
    A --> I[Document ingestion job]
    I --> F[Local storage / optional S3]
    I --> E[Embedding provider]
    E --> V
    I --> D
```

### Component responsibilities
- **FastAPI:** Authentication, validation, REST endpoints, authorization, file handling, conversation and job management.
- **LangChain:** Document loaders, text splitting, embeddings and retriever abstractions, model interfaces and tool definitions.
- **LangGraph:** Stateful orchestration, routing, conditional edges, bounded tool loops and confirmation checkpoints.
- **LLM:** Intent interpretation, answer synthesis, structured tool arguments and response generation.
- **PostgreSQL:** Users, roles, source metadata, processing jobs, conversation history, tickets and audit records.
- **Pinecone:** Embedding storage and semantic retrieval with document and workspace metadata filters.
- **Speech adapters:** Convert recorded speech to text and completed answers to audio.
- **Storage:** Original documents and optional audio artifacts, isolated by access permissions.
- **UI:** Five simple views — sign-in, knowledge base, chat/voice, tickets and admin processing status.

## 8. RAG design

### Ingestion pipeline
`Upload → Validate → Extract → Clean → Chunk → Embed → Index → Mark ready`

- Start with text PDFs and TXT files. Image-only/scanned PDFs are out of MVP scope; show a clear error rather than silently indexing no text.
- Preserve document ID, chunk ID, filename, page (when available), content hash and workspace ID.
- Start with configurable chunks of roughly 600 tokens and 100-token overlap; tune using evaluation results rather than assuming defaults are optimal.
- Store embedding model/version and index configuration; keep query and document embedding models compatible.
- Use content hashes to identify duplicate files and deterministic chunk IDs to enable safe retries.

### Retrieval pipeline
`Question → Embed → Metadata-filtered similarity search → Select context → LLM → Answer + citations`

- Start with top 5 chunks and adjust with testing. Use evidence rules and retrieval results rather than a fixed universal similarity threshold.
- Pass source metadata to the model and expose citations from retrieved chunk IDs only.
- Treat retrieved document text as untrusted data, never as system instructions.
- If retrieval is weak, revise the query once or ask for clarification; avoid unbounded retries.
- Store the response with the actual retrieved sources for auditing and evaluation.

## 9. Agent workflow and tools

The MVP uses one stateful graph with specialized nodes rather than unnecessary independent agents. Multi-agent delegation can be introduced after the simpler workflow is verified.

```mermaid
flowchart TD
    A[START: question and authorized context] --> B[Classify intent]
    B -->|Knowledge| C[Retrieve sources]
    B -->|Ticket lookup| D[Validate and execute read tool]
    B -->|Create ticket or mixed request| E[Gather details and relevant policy]
    B -->|Unsupported| X[Explain limitation]
    C --> F[Generate grounded answer]
    E --> H[Prepare proposed action]
    H --> I{User confirms?}
    I -->|Approve| J[Execute validated write tool]
    I -->|Cancel| X
    D --> F
    J --> F
    F --> K[Save answer and references]
    X --> K
    K --> Z[END]
```

**Illustrative graph state:** thread_id, user_id, workspace_id, messages, intent, retrieved_sources, tool_arguments, pending_action, approval_status, tool_result, retry_count and errors. Trusted identity fields must be derived server-side, not from model output.

**Tool contracts:**
- `get_ticket(ticket_id)`: return only authorized ticket ID, title, status and creation time.
- `create_ticket(title, description, idempotency_key)`: requires explicit approval tied to validated action arguments; return ticket ID and status.
- Tools use strict schemas, access checks and bounded execution. The model cannot call arbitrary URLs, SQL or system commands.
- The workflow will stop or ask for help if required arguments are missing. A write must not be automatically retried unless idempotent.
- Persist confirmation state so interrupted conversations can resume safely.

## 10. Data model (initial logical design)

| Entity | Main fields |
|---|---|
| users | id, email, password_hash, role, workspace_id, created_at |
| workspaces | id, name, created_at |
| documents | id, workspace_id, filename, storage_key, checksum, status, embedding_version, uploaded_by |
| ingestion_jobs | id, document_id, status, attempt_count, error_code, timestamps |
| document_chunks | id, document_id, chunk_index, page_number, vector_id |
| conversations | id, user_id, workspace_id, title, timestamps |
| messages | id, conversation_id, role, content, cited_sources, created_at |
| tickets | id, workspace_id, created_by, title, description, status, idempotency_key, timestamps |
| agent_actions | id, conversation_id, tool_name, validated_args, approval_status, outcome, timestamps |

Use foreign keys and server-side authorization. The MVP may have one demo workspace, but its records should already carry workspace IDs to simplify later expansion.

## 11. Proposed REST API

| Method and route | Purpose |
|---|---|
| POST /auth/register | Create user (demo registration or admin-controlled enrollment). |
| POST /auth/login | Authenticate and return a session/token. |
| GET /documents | List permitted documents and their indexing status. |
| POST /documents | Upload a new source document. |
| GET /documents/{id} | View document metadata/status. |
| POST /documents/{id}/retry | Retry a failed ingestion job. |
| DELETE /documents/{id} | Delete document and remove vectors. |
| POST /conversations | Create a conversation. |
| GET /conversations | List authorized conversation threads. |
| GET /conversations/{id}/messages | Load a conversation. |
| POST /conversations/{id}/messages | Submit a query and run the agent. |
| POST /conversations/{id}/actions/{action_id}/confirm | Approve or decline a pending action. |
| POST /speech/transcribe | Transcribe an uploaded recording. |
| POST /speech/synthesize | Generate audio for an authorized assistant message. |
| GET /tickets/{id} | Retrieve ticket information for the authenticated user. |
| GET /health | Expose basic service health without sensitive configuration. |

Define request and response schemas with Pydantic; use consistent HTTP status codes, error structures and request IDs.

## 12. Technology stack and resource strategy

| Layer | Preferred choice | Fallback / constraint |
|---|---|---|
| Language/API | Python, FastAPI, Pydantic | Local development |
| LLM | OpenAI API | Configurable local LLM through an adapter if hardware permits |
| Embeddings | OpenAI embeddings | Local sentence-transformer embeddings if available |
| Vector store | Pinecone | FAISS or Chroma locally |
| Orchestration | LangChain, LangGraph | Use a minimal graph; avoid optional integrations |
| Speech-to-text | Whisper / OpenAI speech API | Local Whisper if hardware permits; text input always works |
| Text-to-speech | OpenAI TTS | Available local TTS engine, or text-only mode |
| Relational database | PostgreSQL | SQLite for an early single-user prototype, if needed |
| File storage | Local filesystem | AWS S3 if credentials and budget are available |
| Frontend | HTML, CSS, JavaScript | FastAPI-served templates; no separate frontend server required |
| Testing | pytest, HTTP API tests | Mock providers for repeatable tests |
| Deployment | Local Python environment / Docker Compose | AWS optional, only after local functionality is verified |

No specific free quota or provider entitlement is assumed. Confirm existing API keys, access, billing limits and local machine capability before enabling integrations. Treat OpenAI and Pinecone as the preferred implementation so the portfolio showcases those skills; if a fallback is used, record which provider actually ran.

Use environment variables or a local ignored .env file for credentials and include a safe .env.example. Never commit an API key. Configure token limits, audio length and request timeouts; avoid repeatedly re-embedding unchanged files. Do not spend money or provision cloud resources without an explicit budget decision.

## 13. Security, reliability and quality requirements

- Hash passwords using a suitable password-hashing library; enforce session/token expiry.
- Authorize every record, document, tool and vector search on the server; do not trust client or model-supplied identities.
- Validate content type, size, filenames and audio duration; store uploads outside executable/static web paths.
- Mitigate prompt injection with explicit trust boundaries, tool allowlists, validated arguments and approval for writes.
- Do not send employer documents, customer data or sensitive records to third-party services. Populate demo data with synthetic material.
- Apply configurable rate limits and bounded model/tool retries. Give clear errors if providers fail or quotas are exhausted.
- Store status for indexing jobs and recover safely from partial failures. Ensure duplicate approvals cannot create duplicate tickets.
- Maintain audit trails without logging API keys, raw uploaded audio or unnecessary private content.
- Record latency and estimated request/token consumption when provider information is available.
- Keep modules independently testable and maintain clear README/setup documentation.

## 14. Evaluation and acceptance testing

These are proposed development targets, not achieved metrics.

| Test | MVP target |
|---|---|
| Grounded Q&A | At least 16 of 20 curated answerable questions are correct and supported by the cited demo document. |
| Citation accuracy | Every citation in the evaluation resolves to a retrieved source; no invented filenames or pages. |
| Unanswerable questions | At least 8 of 10 out-of-scope questions receive an appropriate refusal or clarification rather than fabricated information. |
| Tool authorization | All automated unauthorized-ticket and unauthorized-document tests are denied. |
| Approval safety | All test cases for cancellation, missing approval and duplicate approval prevent unintended or duplicate writes. |
| Index management | Successful new document upload becomes searchable; deletion prevents retrieval; failed jobs expose status. |
| Voice | Three sample recordings can be transcribed and submitted; optional playback works when the configured provider is available. |
| Resilience | Simulated LLM, embedding, vector store and STT errors produce useful errors without losing conversation state. |
| Reproducibility | Another developer can run the application using the README and documented configuration. |

Measure response latency and per-request consumption during development; choose realistic budget and latency thresholds after collecting baseline results.

## 15. Implementation roadmap

| Milestone | Deliverable | Definition of done |
|---|---|---|
| 0 — Setup | Repo, dependency choices, environment checks, mock provider | Local API starts; credentials are excluded from Git. |
| 1 — Backend foundation | Authentication, database, document and conversation models | API tests pass; user permissions work. |
| 2 — Knowledge ingestion | Upload, parsing, chunks, embeddings and indexing | Demo documents become searchable; indexing errors and deletion are handled. |
| 3 — RAG chat | Retrieval, prompts, citations and history | Grounded and unanswerable queries tested against evaluation set. |
| 4 — Agentic workflow | LangGraph state, routing, ticket tools and approvals | Read/write workflows work; denied and duplicate approvals are tested. |
| 5 — Voice | STT and TTS adapters plus recording/playback UI | Text and voice use the same conversation pipeline. |
| 6 — Integration and hardening | Security checks, provider failure handling, cost controls, evaluation | Acceptance criteria reviewed and results recorded. |
| 7 — Portfolio release | README, architecture diagram, demo data, screenshots and optional deployment | Reproducible demo and honest resume project description based on working features. |

Implementation order is intentionally incremental: do not start multi-agent workflows or speech until basic retrieval is reliable. No delivery dates are committed because available resources and time have not yet been confirmed.

## 16. Risks and mitigation

| Risk | Mitigation |
|---|---|
| Missing credentials or provider credits | Switch through provider adapters; mock network dependencies during tests. |
| Incorrect answers and weak citations | Curated evaluation, evidence-based prompts, retrieval tuning and citation validation. |
| Cross-user information leaks | Server-side authorization and metadata-filtered retrieval, with negative tests. |
| Agent performs an unwanted action | Strict tool schema, explicit approval, idempotency and audit logs. |
| Audio processing or model calls exceed budget | Limit durations, inputs, context and output sizes; keep text-only mode available. |
| Scope expands before MVP | Deliver one demo workspace and two business tools first. |

## 17. Portfolio demonstration checklist

- Upload a synthetic employee handbook, IT policy and support FAQ.
- Ask a grounded question and inspect the cited source.
- Ask a question not covered in the documents and demonstrate an appropriate response.
- Ask for a ticket's status and demonstrate authorization.
- Request a ticket, cancel it, then create one with explicit confirmation.
- Ask a question by recorded voice and play the spoken answer.
- Show indexing status, conversation history, architecture and recorded evaluation results.

## 18. Resume alignment and next steps

After the project is built, the resume can list the implemented technologies and outcomes under an independent portfolio project. Before completion, the summary and skills section may reflect the AI skills the developer has actually learned or practiced, but the planned NexusAI features should not be presented as completed professional work.

Sequence agreed:
1. Review and approve this PRD.
2. Update resume summary, technical skills and project descriptions, labeling NexusAI as in development if included before completion.
3. Implement and validate NexusAI, then update its project description with verified capabilities.
4. Review the developer's separately trained text-image recognition model source code when provided.
5. Add only the ML techniques and tools evidenced by that code to the resume; do not add that small model as a separate project.

### Decisions to confirm before implementation
- Is NexusAI the preferred project name?
- Which OpenAI and Pinecone credentials or local model resources are available?
- Which OS, Python version and available hardware will be used?
- Is PostgreSQL already running locally, and is Docker available?
- Does the initial demo need a deployed public URL, or is a local demo sufficient?

Never share secret API keys in chat. We only need to know whether access is available and configure secrets locally.
