<div align="center">

 # Rem: Agent for Team Workspace (v0.2)
 
 <img width="1917" height="872" alt="Preview" src="https://github.com/user-attachments/assets/42bb1eb3-4ab1-4158-be19-a51c77004d3f" />

</div>


A production-oriented, **model, infrastructure, and environment-agnostic** multimodal RAG platform combining hybrid vector search, visual and tabular document understanding, MCP tool execution, and enterprise-grade authentication and tenant isolation.

### Quick Start

#### Option 1: One-Command Full-Stack Install (Recommended — Includes Web UI, Caddy HTTPS & Setup Wizard)

Requires [Docker](https://docs.docker.com/get-docker/) (Docker Desktop on Windows/macOS or Docker Engine + Compose v2 on Linux).

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/StarGazer-SI/star-cluster/main/packaging/scripts/install.ps1 | iex
```

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/StarGazer-SI/star-cluster/main/packaging/scripts/install.sh | sh
```

Once installed, **`remctl`** opens the guided Setup Wizard in your browser (`http://127.0.0.1:3001`, or interactive TUI over SSH on headless servers):
1. Choose your network address (`localhost` for this machine, a private LAN IP/hostname like `192.168.1.50` or `rem.local` for single-port shared LAN access over HTTP, or a public domain for automatic Let's Encrypt HTTPS) and create your initial SuperAdmin account.
2. Leave any backend (`Postgres`, `Redis`, `Qdrant`, `MinIO`, `Ollama`) on **Auto-Managed** to provision it locally, or plug in external cloud URLs. *(Missing local Ollama models always ask for confirmation before downloading.)*
3. Run live pre-flight checks (`remctl doctor`) and deploy (`remctl deploy`) — reboot recovery is registered automatically, and future online `remctl deploy` runs pull updated images without wiping data volumes or client connections.

> Prefer a clickable native installer (`.msi`, `.pkg`, `.deb`, `.rpm`)? Visit the [**Rem Download Page**](https://stargazer-rem.vercel.app) (or browse [**GitHub Releases**](https://github.com/StarGazer-SI/star-cluster/releases/latest)).

#### Option 2: Run Directly with Docker (API / Local Development)

**Using the pre-built GHCR image** *(against external Postgres/Redis/Qdrant/S3 in `.env`)*:
```bash
docker run -d --name rem-api -p 8000:8000 --env-file .env --restart unless-stopped ghcr.io/stargazer-si/rem:0.2.0
```
*(For air-gapped / preloaded model caches, use `ghcr.io/stargazer-si/rem:0.2.0-offline`.)*

**Or with Docker Compose from this repository:**
1. Copy [`.env.example`](.env.example) to `.env` and set your model provider keys (or point to local Ollama).
2. Start the full local stack: `docker compose --profile local-infra up -d` *(or `docker compose up -d api` against cloud services in `.env`)*.
3. Verify live readiness at `GET /ready` and explore interactive routes at `/docs` *(automatically disabled in `prod`)*.

---

## Table of Contents

1. **[System Architecture & Agnostic Design](#1-system-architecture--agnostic-design)**
2. **[Ingestion Pipeline](#2-ingestion-pipeline)**
3. **[Query Complexity Router](#3-query-complexity-router)**
4. **[Retrieval Pipeline](#4-retrieval-pipeline)**
5. **[System Security](#5-system-security)**

---

## 1. System Architecture & Agnostic Design

Every AI pipeline and system workflow is decoupled from specific model vendors, cloud providers, and deployment topologies behind thin client boundaries and normalized runtime configuration.

* **Model-Agnostic by Default:** Swap cloud APIs (OpenAI, OpenRouter, Cohere) and self-hosted runtimes (Ollama, vLLM, HuggingFace TEI, local cross-encoders) independently across generation, vision, embeddings, semantic chunking, sparse keywords, and reranking—without leaking credentials across providers or locking into fixed embedding dimensions.
* **Infrastructure-Agnostic Storage & Compute:** Move cleanly between local Docker services, embedded stores, self-hosted stacks, and managed cloud platforms—supporting native IAM/IRSA object storage, PgBouncer transaction poolers, TLS caches, and stateless S3 Parquet or cloud analytical backends.
* **Mixed-Setup & Network-Aware:** Combine local and cloud components safely in one deployment. Split-horizon object signing separates internal container traffic from browser-reachable presigned URLs, while topology-aware image delivery automatically inlines private storage images for public vision models without manual environment flags.
* **Environment-Agnostic & Modular:** Ship one container image across `dev`, `test`, and `prod` with capability toggles for optional backends, separate liveness and live readiness probes, production OpenAPI lock-down, and air-gap-friendly model caches.

### Read the Full Documentation
- **[Architecture & Client Design Decisions](docs/architecture/architecture-and-clients.md)**
- **[Client & Environment Configuration](docs/architecture/client-configuration.md)**

---

## 2. Ingestion Pipeline

<img width="3759" height="958" alt="Ingestion Pipeline Diagram" src="https://github.com/user-attachments/assets/6211f9c9-9f7c-404a-ab73-07f356ffda0c" />

 The ingestion pipeline begins by identifying the file's content type and routing it through the **Chunker Factory**, which selects the appropriate chunker and applies a format-specific parsing and chunking strategy. Before processing, the pipeline generates a content hash and checks it against previously ingested documents stored in PostgreSQL to detect duplicates content. Documents with sufficiently similar hashes are skipped to prevent redundant processing.

### 1. Format-Specific Chunking

Documents that pass the deduplication check are routed to their corresponding chunkers based on their file format:

* **TXT Chunker:** Processes plain-text files and divides their content into manageable text chunks.
* **MD Chunker:** Parses Markdown documents while preserving their structural organization.
* **PDF Chunker:** Uses LiteParse to analyze PDF documents and identify their content structure, including images, tables, and multi-column layouts.
* **XLSX/CSV Chunker:** Processes spreadsheet files and extracts structured tabular data.
* **Code Chunker:** Handles source code files using a format-appropriate chunking strategy.

### 2. PDF Analysis and Multimodal Extraction

PDF documents undergo an initial structural analysis using **LiteParse** to determine whether they contain non-text elements such as images or tables. Documents containing only extractable text can proceed through the regular text-processing path. However, PDFs containing images or tables are routed through the OCR-powered **Docling** pipeline.

Docling is configured with `do_ocr`, `do_table_structure`, and `generate_picture_images` to handle scanned content, reconstruct table structures, and extract embedded pictures. This allows the pipeline to retain information that would otherwise be lost through conventional text extraction.

### 3. Image and Table Processing

Extracted images are stored in the designated storage bucket, with their associated UUIDs and metadata maintained for asset identification and retrieval. Each image asset maintains a foreign key relationship to its corresponding chunked document, allowing the system to trace an extracted asset back to its source document.

Extracted images and tables are subsequently processed by a **Vision-Language Model (VLM)**, which generates textual transcriptions describing their visual and contextual information. These transcriptions convert otherwise non-embeddable visual content into meaningful textual representations that can participate in semantic retrieval.

### 4. Text Consolidation and Document Chunk Assembly

The textual outputs from the format-specific chunkers are consolidated with the transcriptions generated from extracted images and tables. This produces a unified textual representation of the original document, preserving both its native textual content and information derived from non-text elements.

The consolidated content is then organized into document chunks. Each chunk retains its association with the source document and relevant metadata, while extracted image assets maintain their respective relationships with the chunked documents.

### 5. Semantic Near-Duplicate Check

Chunk embeddings are queried against Vector store and scored using weighted similarity (80% vector cosine, 15% filename, 5% uploader). Documents scoring below 80% proceed to indexing; those at or above 80% are flagged as near-duplicates and skipped.

### 6. Metadata Persistence and Vector Embedding

Document and asset metadata are persisted in **PostgreSQL**, maintaining the relationships between source documents, generated chunks, and extracted assets. This provides a structured reference for document management, traceability, and subsequent retrieval operations.

Finally, the generated document chunks are passed to the configured **Text Embedding Model**, which transforms each chunk into a numerical vector representation. These embeddings are stored in the **Vector Database**, enabling semantic similarity search and retrieval during subsequent RAG operations.

### Read the Full Documentation
- **[Chunking Pipeline](docs/pipeline/chunking-pipeline.md)**
- **[Embedding Pipeline](docs/pipeline/embedding-pipeline.md)**

---

## 3. Query Complexity Router

<div align="center">
    <img width="375" height="755" alt="image" alt="Router High Level Diagram" src="https://github.com/user-attachments/assets/53372d9e-cd68-49e8-a4de-25ea9836894f" />
</div>

Before invoking vector search or spawning agents, every incoming request passes through a lightweight routing layer that matches query complexity to the least expensive execution tier capable of answering reliably.

* **Zero-Cost Fast-Path:** Everyday greetings and empty inputs are intercepted deterministically at zero model or retrieval cost, returning immediately without touching downstream search infrastructure.
* **Four-Tier Execution Escalation:** Substantive requests are classified into four progressive tiers—direct conversational replies, single-pass grounded retrieval, multi-document tool synthesis, and autonomous agentic workflows—so simple questions stay fast while complex tasks unlock full tool orchestration.
* **Zero Extra Model Footprint:** Classification reuses the primary language model through structured output contracts rather than hosting a separate local classifier, keeping deployment overhead lean while remaining context-aware for short conversational follow-ups.
* **Asymmetric Safety & Resilient Fallback:** Misrouting carries unequal risk—sending a general question through retrieval is harmlessly filtered out downstream, whereas answering an internal policy question without evidence risks hallucination. Low-confidence direct replies and transient routing failures therefore escalate safely into grounded retrieval by default.

### Read the Full Documentation
- **[Query Complexity Router](docs/pipeline/query-router.md)**
- **[Adaptive MCP Tool Retrieval](docs/pipeline/adaptive-tool-retrieval.md)**
- **[Turn Tracker & Stagnation Detection](docs/pipeline/turn-tracker-and-stagnation.md)**

---

## 4. Retrieval Pipeline

<img width="2879" height="448" alt="Retrieval Pipeline" src="https://github.com/user-attachments/assets/65b2b83f-ec47-4788-83f5-47755a8710c2" />

Once a query enters a grounded tier, retrieval operates as a **precision-recall funnel**: cast a broad hybrid net to avoid missing relevant evidence, then score, calibrate, and prune dynamically for grounded, token-efficient context.

* **Hybrid Recall (Semantic + Lexical):** Queries are encoded concurrently into dense semantic vectors and sparse BM25 keyword vectors, then fused via server-side weighted Reciprocal Rank Fusion (RRF)—capturing both conceptual intent and exact identifiers without maintaining a separate keyword index.
* **Model-Agnostic Score Calibration:** Different cross-encoder rerankers output incompatible score scales (bounded probabilities, compressed decimals, or unbounded logits). Two-anchor calibration projects any reranker onto a universal `0.0–1.0` scale so relevance cutoffs remain reliable when swapping models.
* **Dynamic Pruning & Asset Hydration:** Instead of forcing a fixed top-K into prompts, layered cutoffs (minimum score floor, relative drop-off, and token budget) eliminate noise early and fall back safely to RRF on transient reranker failures. Surviving chunks are deterministically hydrated with presigned visual links and structured tabular schemas. Evaluation results show Dynamic pruning successfully decouples context size from a hardcoded top_k, keeping prompts lean while filtering out off-topic noise before generation.
* **Adaptive MCP Tool Retrieval:** Applies the same hybrid search, Two-Anchor calibration, and Dynamic Top-K Pruning funnel (`max_k = 3`) to the post-RBAC MCP tool catalog—bypassing retrieval at `0 ms` when `<= 3` tools are authorized, pre-filtering Qdrant strictly by authorized `tool_id`s, hydrating full tool schemas for `single_step`, `multi_step`, and `agentic` routes, and binding exact schema-validated tool arguments at execution and HIL preview time.

### Read the Full Documentation
- **[Retrieval Pipeline](docs/pipeline/retrieval-pipeline.md)**
- **[Adaptive MCP Tool Retrieval](docs/pipeline/adaptive-tool-retrieval.md)**

---

## 5. System Security

Security follows a **defense-in-depth** architecture engineered to keep authenticated request latency near zero while maintaining strict session, credential, and multi-tenant isolation.

* **Zero-DB Edge Validation:** Private routes verify cryptographic JWT signatures purely in CPU memory before performing a sub-millisecond O(1) Redis session lookup—enforcing active session status, instant account suspension, and single-active access token hashes without hitting PostgreSQL on the request hot path.
* **Refresh Token Rotation & Reuse Detection:** Every token refresh rotates both access and refresh tokens simultaneously while offloading database synchronization to background tasks. Presenting a previously rotated token triggers automatic reuse detection and immediately revokes the session across both cache and database.
* **Brute-Force & Session Containment:** Failed logins are throttled per `(IP, username)` pair so credential-stuffing lockouts cannot be weaponized into cross-IP denial of service against legitimate users. Passwords use Argon2id, tokens are stored solely as SHA-256 hashes, and exclusive active-session locking prevents concurrent hijacking.
* **Hybrid RBAC + ABAC & Physical Tenant Isolation:** Static role-permission policies combine with dynamic account/profile state checks, audit trails, and physically isolated per-user vector collections—ensuring one tenant's knowledge base can never leak into another's retrieval scope.
* **2-Tier MCP Governance & Zero-Trust Model Scoping:** Admins register and risk-tier MCP servers behind SSRF guards and RBAC permission gates while users plug in Fernet-encrypted credentials. On every turn, live 4-gate tool resolution (`resolve_user_tools`) strips unauthorized or revoked tools before the LLM sees them, and server-side `ContextVar` scopes (`ToolRequestScope`) plus per-tool guardrails (SQLGlot AST, S3 active-chunk allowlists, thread locks) prevent prompt injection from crossing tenant boundaries.

### Read the Full Documentation
- **[Resource Gatekeeping: Hybrid RBAC/ABAC & Model Isolation](docs/pipeline/resource-access-and-abac.md)**
- **[MCP Tool Permission Registry & Runtime Scoping](docs/pipeline/mcp-tool-permission-registry.md)**
- **[Authentication & Authorization Blueprint](docs/system/authentication/AUTHENTICATION_README.md)**
- **[JWT Edge Validation Middleware](docs/system/JWTVALIDATOR_README.md)**
- **[System API Endpoints](docs/system/API_ENDPOINTS.md)**
- **[System ERD](docs/system/ERD.md)**

---

## Contributing & Connect

This project is **open source** and **open for contributions**—feel free to open an issue or submit a pull request.

- **Email:** [benjicanones6@gmail.com](mailto:benjicanones6@gmail.com)
- **LinkedIn:** [linkedin.com/in/benji-cañones](https://www.linkedin.com/in/benji-cañones)

---
