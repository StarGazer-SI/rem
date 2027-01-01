---
name: langgraph-stategraph-pipelines
description: >-
  LangGraph StateGraph orchestration standards in Project Rem: TypedDict state, compile-once graphs, per-call RunnableConfig dependency injection for DB sessions and FastMCP clients, custom SSE event streaming via get_stream_writer, bounded tool loops, and HIL/lock boundaries.
---

# LangGraph `StateGraph` Pipeline Standards

---

## 1. When to Use LangGraph vs. Plain Async

- **Use `StateGraph` for multi-stage stateful orchestration:**
  - Conversational memory read/write pipelines (`src/modules/model_memory/shared/{read_graph,write_graph}.py`).
  - Grounded RAG + ReAct & agentic routes (`src/modules/router/shared/{single_step,multi_step,agentic,child_labourer,query_router}.py`).
- **Universal Dynamic Worker Pattern (`ChildLabourer`):**
  - Never hardcode domain-specific worker methods (e.g., `_run_research_worker`, `_run_document_edit_worker`). Route all dynamic tasks through the universal `ChildLabourer` subgraph (`Plan -> Discover Tools -> Propose -> HIL Gate -> Execute -> Observe -> Verify`) so adding new MCP tools requires zero router/worker changes.
- **Keep plain async for single-shot or pure compute components:**
  - `SnapshotRouter` (`snapshot.py` — single fast LLM call, zero branching).
  - Pure stateless engines (`topic_drift.py`, `summarizer.py`, `pruner.py`, `stagnation.py`) called *by* graph nodes.

---

## 2. State Modeling & Compile-Once Topology

- Define state as `class <Name>State(TypedDict, total=False)` carrying validated Pydantic DTOs (`request`, `result`/`response`, `chunks`, `messages`, counters).
- Always wire explicit `START` and `END` edges (`from langgraph.graph import END, START, StateGraph`) and type conditional routers with strict `Literal[...]` return annotations.
- **Compile once per service/router instance** (`self.graph = self._build_graph()` or lazy singleton), never re-compiling `StateGraph` on every HTTP request.

---

## 3. Per-Call `RunnableConfig` DI & Resource Ownership

- **Never bind a request-scoped `AsyncSession`, Redis lock, or live FastMCP `Client` inside a compiled graph closure.**
- Pass per-invocation handles via `config={"configurable": {...}}` and read them inside nodes from `config: RunnableConfig | None = None`:
  - `repository` (`PersonalMemoryRepository(db)` from a short-lived `postgres_session()()`).
  - `scope` (`ToolRequestScope`), `mcp_client`, and `openai_tools` (opened once around `astream(...)`).
- **Outer `try/finally` Ownership Rule:**
  - Acquire/release distributed Redis locks (Lua token release) in the outer service wrapper (`service.py`), never inside a graph node that could be skipped on error.
  - Open/close `async with tool_request_scope(scope):` and `async with Client(mcp):` around `graph.astream(...)` so every tool round shares one tenant-scoped session.
  - Close read DB sessions before LLM SSE streaming begins.

---

## 4. Custom SSE Event Streaming (`get_stream_writer`)

- Emit typed `RouterStreamEvent` envelopes (`route_selected`, `step_started`, `step_completed`, `token`, `citations`, `document_updated`, `hil_required`, `done`, `error`) directly from nodes via `from langgraph.config import get_stream_writer`.
- Stream to callers with `async for event in self.graph.astream(initial_state, config=..., stream_mode="custom"): yield event`.
- **Stream with `subgraphs=True` for composed graphs:** When outer routers (`MultiStepRouter`, `AgenticRouter`) invoke nested `ChildLabourer` subgraphs or parallel `Send()` branches, stream with `self.graph.astream(..., stream_mode="custom", subgraphs=True)` so inner `get_stream_writer()` events bubble up cleanly.
- Expose a thin `.run(request)` wrapper that consumes `stream(request)` and validates the final `done` payload for non-streaming callers and REST tests.

---

## 5. Checkpointing, Native `interrupt()`, `Send()`, Stagnation & HIL Safety

- **Durable Postgres Checkpointer (`src/clients/langgraph_checkpointer.py`):**
  - Compile `MultiStepRouter` and `AgenticRouter` with `get_langgraph_checkpointer()` (`AsyncPostgresSaver` on selector/uvloop; `ThreadedPostgresSaver` on Windows `ProactorEventLoop`; `InMemorySaver` offline).
  - Compile nested subgraphs (`ChildLabourer` inside `MultiStepRouter`/`AgenticRouter`) with `checkpointer=None` so the parent checkpointer owns and namespaces every inner node and parallel `Send()` branch automatically.
  - Keep graph state strictly JSON/msgpack-serializable; live handles (`mcp_client`, `scope`, `authorized_tools`, `tool_retriever`) stay in `config["configurable"]`.
- **Zero-Replay Native `interrupt()` / `Command(resume=...)`:**
  - Always place `interrupt()` in a pure, side-effect-free gate node (`hil_gate` or `pause_checkpoint`) *after* LLM tool proposal (`propose_action`) and *before* side-effect execution (`execute_actions`). That prevents LLM or tool replay on resume and allows exact-node resume after `ConnectionError` outages via `astream(None, config={"configurable": {"thread_id": str(run_id), ...}})`.
- **Stagnation Guard Instead of Low Fixed Tool Caps (`stagnation.py`):**
  - Apply `StagnationTracker` to **both** the Supervisor (`actor_id="supervisor"`) and every `ChildLabourer` (`actor_id=task_id`): inject an explicit `STAGNATION ALERT` prompt at 2× repeat, block cleanly at 3×, and pause cleanly at `soft_cycle_checkpoint` (default 40) via `interrupt()` instead of silently truncating after 3–5 tool calls.
  - Use LangGraph `RetryPolicy` on transient LLM nodes (`APIConnectionError`, `APITimeoutError`, `RateLimitError`, `InternalServerError`).
- **Atomic commits inside write graphs:** Keep Postgres writes flush-only in repositories, commit once in a dedicated `commit_postgres` node with `await repo.db.rollback()` on exception, and sync Qdrant/Redis *after* commit (non-fatal warnings on cache/vector hiccups).
- **HIL / Checkpoint Memory Boundary:** Never trigger `PersonalMemoryService.record_turn(...)` while a graph is paused at `waiting_hil` or `paused_checkpoint`.

---

## 6. Offline Unit Testing Conventions

- Assert compiled node topology directly (`{"retrieve_and_hydrate", "generate", ...}.issubset(router.graph.nodes.keys())`).
- Inject mock repositories, vector stores, and OpenAI streams via constructor or `config={"configurable": {...}}`, and zero out `tenacity` backoff with `wait_none()`.
