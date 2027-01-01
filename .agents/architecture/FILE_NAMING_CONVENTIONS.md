# File & Folder Naming Conventions

## 1. Standard Module Files (`src/modules/<domain>/<feature>/`)
- **N-Tier CRUD & Feature Modules:** `model.py`, `repository.py`, `schema.py`, `service.py`, `router.py` (FastAPI `APIRouter`).
  - *Legacy exception:* `src/modules/system/` uses domain-prefixed files (`auth_model.py`, `auth_service.py`); preserve existing prefix style when editing inside `system/`.
- **AI Sub-Engines:** Name strictly by domain responsibility (`topic_drift.py`, `summarizer.py`, `pruner.py`, `document_reranker.py`)—avoid vague suffixes like `*_engine.py` or `*_helper.py`.
- **LangGraph Pipelines:** Name by flow direction (`read_graph.py`, `write_graph.py`) or route tier (`single_step.py`, `multi_step.py`, `agentic.py`).
- **Vector Stores & MCP Domains:** `vector_store.py` for Qdrant access; `guardrail.py`, `repository.py`, `schema.py`, `service.py`, `tool.py` inside each `src/modules/mcp_server/<tool_domain>/`.

## 2. Avoiding Naming Collisions
- **HTTP `router.py` vs. AI `router/`:** FastAPI HTTP endpoint modules are always `router.py` inside a product/system feature folder; AI query-routing packages live under `src/modules/router/<scope>/` (`query_router.py`, `snapshot.py`, `single_step.py`, ...). Never create a nested `router/` folder inside a folder that already has an HTTP `router.py`.
- **Scoped Shared Enums (`src/shares/`):** Split enums by domain (`rbac_enums.py`, `route_enums.py`)—never accumulate unrelated enums in a monolithic `enums.py`.

## 3. Test, Plan & Docs Mirroring
- **Unit Tests:** Mirror `src/` 1:1 under `tests/units/` — e.g., `src/modules/router/shared/single_step.py` → `tests/units/modules/router/shared/test_single_step.py`.
- **Integration Tests:** Group by domain under `tests/integrations/<domain>/test_<feature>.py`.
- **Plans & Docs:** Use lowercase `snake_case.md` inside `.AGENTS.DEVELOPMENT.PLAN/` with navigation-only `README.md` indexes; use `kebab-case.md` or `snake_case.md` in `docs/pipeline/` and `docs/architecture/`.
