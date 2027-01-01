# Architecture Standards Navigation

## Overview
System-wide engineering standards governing macro module structure, separation of concerns, orchestrator control flow, file naming, and factory/DI patterns across Rem.

## Navigational Index

| Document | Core Scope | Load When |
| --- | --- | --- |
| [SYSTEM_DESIGN.md](./SYSTEM_DESIGN.md) | Macro planes, domain isolation, dependency flow, reuse-first & shallow abstraction | Designing new subsystems, placing code across `src/modules/`, or reviewing cross-module dependencies |
| [MODULARITY_AND_BOUNDARIES.md](./MODULARITY_AND_BOUNDARIES.md) | Pure engines vs. data access vs. pipelines/ports, avoiding wrapper bloat | Separating compute from I/O, refactoring modules, or deciding whether to split or reuse |
| [ORCHESTRATOR_DESIGN.md](./ORCHESTRATOR_DESIGN.md) | Top-level dispatchers, flow control (`QueryRouter`, graphs, chat orchestrators), lifecycle ownership | Designing routers, multi-route dispatchers, LangGraph orchestrators, or SSE streaming flows |
| [FILE_NAMING_CONVENTIONS.md](./FILE_NAMING_CONVENTIONS.md) | Canonical file, folder, enum, engine, graph, and mirrored test names | Creating new modules, files, schemas, enums, or test suites |
| [FACTORY_AND_DI_PATTERNS.md](./FACTORY_AND_DI_PATTERNS.md) | Lifespan client factories, compile-once graph factories, `Depends`/`Shared`, offline DI | Wiring DB sessions, AI/vector/cache clients, FastAPI/FastMCP DI, or testable constructors |

## Cross-Links
- **N-Tier CRUD Layer Specs:** [../n_tier_architecture/README.md](../n_tier_architecture/README.md)
- **LangGraph Standards:** [../skills/langgraph/SKILL.md](../skills/langgraph/SKILL.md)
- **Master Agent Index:** [../../AGENTS.md](../../AGENTS.md)
