# Rem Overview

A collaborative AI workspace for daily office operations where users work with personal agents in chats or alongside team members in group channels—similar mirroring real-office member heirarchy with autonomous agents embedded inside. Built on a client- and environment-agnostic architecture, it supports pluggable LLM backends (e.g., OpenAI, llama.cpp) and runs identically across cloud, self-hosted, and hybrid deployments.

---

##  Agent Master Index

This document is the root entrypoint and navigation index for AI agents working in the Project repository. Follow the routing table below to dynamically load specialized domain knowledge on-demand to maintain high accuracy and prevent context saturation.

---

## 1. Always-On Directives & Persona

Read these on a fresh conversation start:
- **`.agents/rules/WORKFLOW_RULES.md`**: Read-only Git policy, artifact-first planning, explicit human approval gate, and code cleanliness.
- **`.agents/persona/ASSISTANT_BEHAVIOR_PATTERN.md`**: Grounding over assumption, premise verification, and `[CRITICAL NOTICE]` risk escalation.
- **`.AGENTS.DEVELOPMENT.PLAN/README.md`**: Master index of active and executed plans (for roadmap context; the user's current request always remains the primary task).

---

## 2. Task-to-Document Routing Matrix

Load only the index or document relevant to the current task:

| Task / Domain | Entrypoint Path | Core Scope |
| --- | --- | --- |
| **System Architecture & Patterns** | `.agents/architecture/README.md` | System design, modularity, orchestrator design, file naming conventions, and factory/DI patterns |
| **N-Tier Architecture** (Modules & Access Layers) | `.agents/n_tier_architecture/README.md` | Navigation hub for module separation and 5-layer design architecture |
| **Feature & Architecture Plans** | `.AGENTS.DEVELOPMENT.PLAN/README.md` | Active, pending, and archived implementation plans |
| **Framework & Tool Skills** | `.agents/skills/<skill>/SKILL.md` | Technical runbooks: `fastapi`, `sqlalchemy`, `alembic-migrations`, `pydantic`, `redis`, `uv`, `async-concurrency`, `qdrant-llamaindex`, `llm-clients`, `fastmcp`, `storage-duckdb`, `langgraph` |
| **Async Unit & Integration Tests** | `.agents/quality-assurance/PYTEST_ASYNC_STANDARDS.md` | Pytest-asyncio conventions, mocking, and test structure |
| **REST Client Specs** | `.agents/quality-assurance/REST_CLIENT_API_SPEC_STANDARDS.md` | `.http` API test specifications (`docs/api/`) |
| **System & Pipeline Docs** | `docs/architecture/`, `docs/pipeline/` | Client lifecycles, `.env` recipes, and RAG pipeline flows |

---

## 3. Agent Operational Loop

1. **Identify**: Determine the domain, module plane, and technical scope of the user request.
2. **Consult**: Follow the routing matrix above (and the target folder's `README.md`) to load only relevant specs, skills, or plans.
3. **Plan & Confirm**: Present a structured implementation plan and wait for explicit approval before modifying code or migrations.
4. **Execute & Verify**: Implement strictly within documented layer boundaries and verify with targeted tests.

---

## 4. Dynamic Extension Protocol

When adding new prompts, skills, or feature plans:
1. Place standards/skills under `.agents/<category>/` and feature roadmaps under `.AGENTS.DEVELOPMENT.PLAN/<module>/`.
2. Register the entry in the folder's `README.md` index (and add a row to the **Routing Matrix** above if introducing a new top-level category).
3. Keep individual prompt files focused, direct, and concise (<= 30 lines for layer/module specs).
