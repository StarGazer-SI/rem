# Adaptive MCP Tool Retrieval & Schema-Bound Execution

As users connect internal RAG tools alongside third-party or self-hosted MCP servers distributed to their accounts or roles, injecting every tool's full JSON schema into every LLM call causes severe context bloat and lowers tool-selection accuracy. Conversely, passing only bare tool names leaves planners guessing capabilities and parameter names.

**Adaptive MCP Tool Retrieval** solves both problems across all three tool-capable router tiers (`single_step`, `multi_step`, and `agentic`) using a **post-RBAC, post-assignment hybrid retrieval funnel**: index 1 vector point per tool, bypass retrieval at `0 ms` in **deterministic alphabetical order** (preserving provider KV-cache prefix stability) when `<= 12` tools are authorized for the user's agent, dynamically prune larger catalogs (`> 12` tools) to a hard ceiling of `3` tools per intent thought, hydrate full tool descriptions and schemas strictly by `tool_id`, and bind exact tool arguments at execution time—while keeping internal tool invocation names strictly server-side.

```mermaid
flowchart TD
    subgraph Ingest["1. Tool Catalog Ingestion (Sync Hooks -> Qdrant)"]
        Sync["MCPRegistryService\n(startup seed, sync-tools, update, delete)"]
        Card["Build Single Retrieval Card\n• Human-friendly display title & server\n• Enriched description (2-3 sentences)\n• Parameter NAMES only (no field descriptions)"]
        Hash{"SHA-256 hash &\ngovernance flags\nchanged?"}
        Upsert["Upsert 1 Hybrid Point / Tool\n(dense + BM25, point_id = tool_id)\nin shared mcp_tools_catalog"]
        Skip["Skip Re-Embedding"]
        Sync --> Card --> Hash
        Hash -- "Yes" --> Upsert
        Hash -- "No" --> Skip
    end

    subgraph Select["2. Post-RBAC & Post-Distribution Selection (select_route_tools)"]
        Auth["Authorized Tools for User's Agent\n(Passed all 5 Gates: Global + RBAC +\nUser/Role Distribution + Connection + Policy)"]
        Rule{"len(authorized_tools)\n<= 12?"}
        Bypass["0 ms Bypass\nReturn ALL Authorized Tools\n(Alphabetically sorted for KV cache)"]
        Intent["Intent / Thought Query\n• single_step: query + hydrated cues\n• multi_step: planned sub_queries + cues\n• agentic: 1-3 LLM capability thoughts"]
        Q["Qdrant Hybrid RRF Search\nPre-filter: tool_id IN authorized_ids"]
        Prune["DocumentReranker + Dynamic Top-K Pruning\n(Two-Anchor Calibration, Hard Ceiling max_k = 3)\n(Round-robin merge across multiple thoughts)"]
        Hyd["Hydrate Full Tool Specs by tool_id\nfrom In-Memory Authorized Catalog\n(Offline BM25-lite fallback if Qdrant unavailable)"]

        Auth --> Rule
        Rule -- "Yes" --> Bypass
        Rule -- "No (> 12 Tools)" --> Intent --> Q --> Prune --> Hyd
    end

    subgraph Exec["3. Route Consumption & Execution-Time Binding"]
        SSMS["single_step & multi_step\nBind <= 3 OpenAI function schemas\n(0 extra LLM calls)"]
        AG["agentic\n• Planner sees full hydrated specs\n• _sanitize_plan drops hallucinated tools\n• Single-tool native function-call binder\n  before call_tool() AND pause_for_hil()"]
        UI["Client-Facing Boundary\n• SSE events, HIL cards & Registry DTOs\n  expose friendly displayName only\n  (never raw internal tool identifiers)"]
    end

    Upsert -. "Indexed Catalog" .-> Q
    Bypass --> SSMS & AG
    Hyd --> SSMS & AG
    SSMS & AG -. "Sanitized Labels" .-> UI
```

---

## 1. Tool Catalog Ingestion (1 Point per Tool, No Field-Description Chunking)

**Source:** `src/modules/mcp_server/tool_retrieval/indexer.py`, `src/modules/mcp_server/tool_retrieval/vector_store.py`, `src/modules/mcp_server/registry/service.py`

### Why We Index Enriched Tool Descriptions Only (Never Chunk Field Descriptions)
- **Zero Parameter Noise:** Splitting field descriptions (`"Maximum number of chunks"`, `"Optional thread ID"`, `"limit"`, `"filter"`) into separate chunks causes false positives across unrelated tools and wastes slots inside the strict `max_k = 3` ceiling.
- **1 Qdrant Point = 1 MCP Tool (`point_id = str(tool.id)`):** The reranker and Dynamic Top-K Pruning compare whole tools directly apples-to-apples.
- **Single Retrieval Card (Internal Index Text Only):**
  Each Qdrant point indexes the tool's internal identifier + human-friendly `display_name` + server name + enriched 2–3 sentence description + top-level input parameter *names* (omitting boilerplate per-field descriptions). This preserves lexical anchors for terse third-party MCP tools while keeping each tool mapped cleanly to one hybrid vector (`dense` cosine + FastEmbed `bm25` `Modifier.IDF`).
- **Idempotent Sync & Hash Diffing:** `MCPRegistryService` automatically calls `ToolCatalogIndexer` during startup `seed_internal_mcp()`, `sync_server_tools()`, `update_tool()`, and `delete_server()`. Each point stores a SHA-256 `content_hash` + `risk_level` + `is_enabled_globally`, skipping unchanged tools on startup. When `ENABLE_QDRANT=False` or Qdrant is unreachable, indexing degrades safely without rolling back PostgreSQL commits.
- **Shared Index, Per-User Scoping:** Changing server or tool user/role assignments (`mcp_server_assignments`, `mcp_tool_assignments`) does **not** require re-embedding Qdrant—assignments are enforced dynamically on every turn via the `authorized_ids` pre-filter.

---

## 2. Post-RBAC & Post-Distribution Adaptive Retrieval

**Source:** `src/modules/mcp_server/tool_retrieval/retriever.py`, `src/core/runtime_config/sections.py`, `src/core/settings.py`

All three tool-capable routes consume the output of `MCPRegistryService.resolve_user_tools(user_id)`—which has already enforced all **5 live security gates** (Global Switch, Live RBAC, Server & Tool User/Role Distribution, User Connection, and User Policy)—and pass it into `build_authorized_catalog()` and `select_route_tools()`:

1. **Zero-Cost `<= 12` Bypass + Deterministic Sorting (`mcp_tool_bypass_threshold = 12`):**
   - If the user's agent has `<= 12` authorized tools for the route after RBAC and user/role distribution filtering, Qdrant, embedding, and reranking are skipped completely (`0 ms`) and all authorized tools are returned with full descriptions and input schemas, **sorted deterministically by `(tool_name, tool_id)`** so the OpenAI `tools` JSON prefix stays byte-identical across turns (maximizing provider KV-cache hits alongside Topic Bucket v2's Zone 1 / Zone 2 prompt layout).
   - Once a user's authorized catalog exceeds `12` tools (e.g., 20–100+ external MCP tools), dynamic retrieval engages automatically to prevent attention degradation.
2. **Zero-Leakage Pre-Filtering (`tool_id IN authorized_ids`):**
   - Because all tools share one `mcp_tools_catalog` collection (avoiding per-user embedding duplication), every Qdrant search enforces a mandatory `FieldCondition(key="tool_id", match=MatchAny(any=authorized_tool_ids))` pre-filter **before** dense/BM25 scoring, plus a strict hydration guard that drops any ID outside the caller's authorized map. Tools not distributed to the user (or their roles) can never leak into retrieval or LLM prompts.
3. **Reused Two-Anchor Reranker + Hard Ceiling (`mcp_tool_retrieval_max_k = 3`):**
   - Candidate hits are scored through the shared `DocumentReranker` (`Two-Anchor` `0.0–1.0` normalization, `mcp_tool_retrieval_min_score = 0.25`, `relative_ratio = 0.50`, hard ceiling `max_k = 3`).
   - When multiple thoughts/sub-queries run concurrently (`asyncio.Semaphore(3)`), results are merged **round-robin (rank-by-rank)** so every distinct capability need gets its #1 tool match inside the ceiling.
4. **Full Hydration & Offline Lexical Fallback:**
   - Surviving `tool_id`s are hydrated into complete internal `ToolCatalogItem` specs (`description`, full `input_schema`, `requires_approval`, and server-internal invocation identifier) from the in-memory authorized catalog.
   - If Qdrant is disabled, unindexed, or temporarily unavailable, `AdaptiveToolRetriever` seamlessly falls back to an in-memory BM25-lite lexical scorer over the retrieval cards, still capped at `max_k = 3`.

---

## 3. Unified Wiring & Client-Facing Name Isolation

**Source:** `src/modules/router/personal_chat/{single_step,multi_step,agentic}.py`, `src/modules/personal_chat/agent/{orchestrator,hil_service}.py`

| Route | Semantic Intent Source | Extra LLM Calls for Tool Selection | How Hydrated Tools Are Used |
| --- | --- | --- | --- |
| **`single_step`** | `request.query` + deterministic hydrated chunk cues (DuckDB `tabular_schema`, S3 `asset_metadata`, compacted Topic Bucket `summary_brief`) | **0** | Binds all `<= 12` sorted tools (or `<= 3` pruned tools when `> 12`) to `generate` |
| **`multi_step`** | Planned `sub_queries` from `plan_subqueries` + deterministic hydrated cues (round-robin merged) | **0** | Binds all `<= 12` sorted tools (or `<= 3` pruned tools when `> 12`) to `ChildLabourer` |
| **`agentic`** | `ChildLabourer` `discover_tools` node generates 1–3 concise capability thoughts when `> 12` tools exist (`0` calls when `<= 12`) | **0** (`<= 12` tools) / **1** (`> 12` tools) | Workers receive full hydrated specs + `requires_approval` |

### Execution-Time Schema-Bound Argument Binding (`AgenticRouter`)
In complex multi-step workflows, a `tool_action` subtask (`t2`) often depends on IDs, dates, or figures discovered by an earlier `research` subtask (`t1`). Instead of forcing the planner to guess JSON arguments up front:
- The planner may leave `tool_arguments_json = "{}"` for dependent subtasks.
- Right before invoking `mcp_client.call_tool(...)` **and** right before emitting `hil_required` (`pause_for_hil`), `AgenticRouter._bind_tool_arguments()` loads **only that single chosen tool's full `input_schema`** plus completed upstream outputs and invokes native function calling (`tool_choice={"type": "function", "function": {"name": ...}}`) so both tool execution and human-in-the-loop approval previews receive exact, schema-valid arguments.

### Strict Internal Tool Name Isolation
Internal invocation identifiers exist strictly inside the server-side runtime boundary (MCP protocol dispatch, Qdrant indexing, and LLM function-calling schemas). Whenever execution status, step audit trails, catalog entries, or HIL approval requests cross the HTTP/SSE boundary to a client, they are translated into human-friendly `displayName` / `toolDisplayName` labels and opaque `toolId` UUIDs.

---

## Related Documentation
- **[MCP Tool Permission Registry, Distribution & Runtime Scoping](mcp-tool-permission-registry.md)**
- **[Resource Gatekeeping: Hybrid RBAC/ABAC & Model Isolation](resource-access-and-abac.md)**
- **[Retrieval Pipeline](retrieval-pipeline.md)**
- **[Query Complexity Router](query-router.md)**
