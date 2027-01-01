# Summarization Pipeline & Memory Injection (Topic Bucket v2)

This document explains the two runtime halves of Project Rem's **Topic Bucket v2 Personal Conversational Memory**:
1. **Background Write, Routing & Compaction Pipeline** (`write_graph.py`) — immediate raw turn persistence with `action_trace`, hysteresis + Option B async LLM Topic Routing, pre-creation semantic dedup, strict `4,000`-token per-topic Two-Band compaction, and transactional outbox sync.
2. **Read & 3-Zone KV-Cache Memory Injection Pipeline** (`read_graph.py` + Router Zone 1/2/3) — `<= 1` topic 0ms short-circuit, Dynamic Topic RAG for multi-topic threads, KV-cache-friendly prompt assembly, and on-demand `inspect_prev_turns`.

---

## 1. Background Write, Routing & Compaction Pipeline

**Sources:** `src/modules/model_memory/shared/{schema,topic_drift,summarizer,vector_store,write_graph,service}.py`, `src/modules/model_memory/personal_chat/{model,repository,vector_store,service}.py`, `src/modules/model_memory/workspace_chat/{model,repository,vector_store,service}.py`, `src/modules/personal_chat/agent/orchestrator.py`

Raw messages are always committed synchronously to `chat.messages` first. After the assistant finishes streaming, `ChatOrchestratorService._schedule_background_memory_write()` builds a compact, secret-free `TurnActionTrace` (`route`, `tools`, `delegated_tasks`, `hil_decisions`, `documents_touched`) and triggers `PersonalMemoryService.record_turn()` asynchronously in an isolated `postgres_session()`—never blocking SSE streaming or holding the HTTP request's DB session.

### Concurrency Locking (Redis + PostgreSQL Fallback)
- When Redis is enabled, `PersonalMemoryService` acquires `memory:lock:{conv_id}` (`NX EX 30`) with token-safe Lua release.
- When Redis is disabled or unavailable, it falls back cleanly to PostgreSQL transaction-scoped advisory locks (`pg_advisory_xact_lock(hashtext(conversation_id))`), preventing concurrent write races in every deployment topology.

### Why Per-Topic `4,000`-Token Compaction (No Per-Turn Summaries)

Topic Bucket v2 eliminates per-turn LLM summaries and `structured_facts` JSONB completely:
1. **Raw Turns Stay Verbatim Until Compaction:** Every turn is immediately persisted into `memory.memory_turns` with its `topic_id`, `is_compacted = false`, `token_count`, and `action_trace`. While below threshold, the model reads the topic's exact verbatim raw turns in **Zone 2** (`messages[1..k]`).
2. **Strict `4,000`-Token Per-Topic Compaction Threshold:** Compaction fires **only** when a topic's `uncompacted_token_est >= 4000` (with a high `max_uncompacted_batch = 40` spam safety guard, or when `needs_recompaction = true` after a branch switch / mid-topic fork).
3. **Zero Unnecessary LLM Calls:** On clear sticky continuations (`similarity >= 0.78`) below `4,000` tokens, the background write runs with **0 LLM calls**—just 1 embedding lookup, 1 Postgres insert/touch + outbox row, 1 Qdrant topic upsert, and 1 Redis refresh.

### Background Write Flow Diagram

```mermaid
flowchart TD
    COMMIT["Sync Commit Done\n(chat.messages)"] --> BG["BackgroundTask\n(Isolated postgres_session +\nTurnActionTrace)"]
    BG --> LOCK["1. Acquire Lock\nRedis NX EX 30 (or PG advisory lock)"]
    LOCK --> IDEM["2. Idempotency Check\n(conversation_id, assistant_message_id)"]

    IDEM --> GREET{"2b. Focus Exists &\nTrivial Greeting/Social Turn?\n('Hi, rem what ya doin?', 'thanks')"}
    GREET -- "Yes (0 LLM Calls,\nNo Topic Fragmentation)" --> PERSIST["6. Atomic Postgres Commit\nInsert Raw MemoryTurn (is_compacted=false)\n+ Touch Topic uncompacted_token_est\n+ Enqueue memory.sync_outbox"]
    GREET -- "No" --> CAND["3. Pure Dense Cosine Search\nTop <= 4 Topic Candidates in Qdrant"]
    CAND --> DRIFT{"4. TopicDriftEngine.evaluate_drift\nFocus >= 0.78? | Older >= 0.72 & +0.08?"}

    DRIFT -- "Clear Match\n(0 LLM Calls)" --> PERSIST
    DRIFT -- "Ambiguous / New / Short Reply\n('I approved!', 'ok fine')" --> OPTB["5. Option B Async LLM Topic Router\n(Sees previous_turn_preview +\ncandidate topics)"]
    OPTB --> DEDUP{"Proposed CREATE_NEW\n& nearest >= 0.85?"}
    DEDUP -- "Yes (Pre-Creation Dedup)" --> MERGE["Convert -> UPSERT_EXISTING\n(Preserves existing summary_brief!)"]
    DEDUP -- "No" --> PERSIST
    MERGE --> PERSIST

    PERSIST --> COMP{"Topic uncompacted_token_est >= 4000\nOR uncompacted_count >= 40\nOR needs_recompaction?"}
    COMP -- "No" --> SYNC["8. Drain memory.sync_outbox -> Qdrant\n+ Update qdrant_synced_version\n+ Refresh Redis Hot Cache (24h TTL)"]
    COMP -- "Yes" --> SUM["7. Two-Band Anti-Erosion Compactor\n(Target 1,200-1,500 tok, Hard Cap 2,000)\nApply Compaction + Mark Turns Compacted\n+ Enqueue Outbox"]
    SUM --> SYNC
    SYNC --> UNLOCK["Release Lock"]
```

### Option B Async Background Topic Router (`MemorySummarizerEngine.route_turn`)

When dense similarity is ambiguous (e.g., short confirmations like `"I approved!"`, `"ok fine"`, `"do it"`, or nuanced shifts), the background write graph invokes `route_turn()` with:
- The completed turn (`user_query`, `assistant_answer`, compact `action_note`)
- `previous_turn_preview` (the immediately preceding turn so anaphoric confirmations resolve accurately)
- Up to 4 candidate topics (`topic_id`, `title`, `is_current_focus`, `similarity_score`, excerpt)

All returned UUIDs are strictly validated against the candidate list (hallucinated IDs are sanitized cleanly). If `CREATE_NEW` is proposed, a **pre-creation semantic dedup check (`>= 0.85`)** runs against existing topics *before* creating a row—converting duplicates into `UPSERT_EXISTING` so existing briefs are never overwritten.

### Two-Band Living Topic Brief (`MemorySummarizerEngine.compact_topic`)

When a Topic Bucket hits `>= 4,000` uncompacted tokens (or `needs_recompaction = true`), **one** strict Structured Outputs call (`_TopicCompactorWire`, with `json_object` fallback for older gateways) compacts the topic's uncompacted raw turns into its existing brief (`target 1,200–1,500` tokens, `hard cap 2,000` tokens) using an anti-erosion **Two-Band Markdown structure**:

1. **`### Pinned Rules, Decisions & Exact Identifiers` (Never Eroded):** Standing topic rules, user preferences, explicit approvals/rejections, exact numbers, dates, filenames, and document titles. Items are never dropped unless explicitly superseded by a newer turn.
2. **`### Chronological Milestones`:** Chronological narrative with inline **`Turn #N:`** hop anchors (e.g., `- Turn #4: Confirmed Q3 margin +4.2% YoY using sales_2025.xlsx`) and plain-language outcomes from `action_trace`. Older minor turns compress into range milestones (`Turns #1–#6: ...`) only when approaching the token cap.
3. **`### Open Items`:** Unresolved questions, pending tasks, or follow-ups with `Turn #N:` anchors.

---

## 2. Read & 3-Zone KV-Cache Memory Injection Pipeline

**Sources:** `src/modules/model_memory/shared/{read_graph,pruner}.py`, `src/modules/router/shared/{query_router,snapshot,single_step,multi_step,agentic}.py`, `src/modules/mcp_server/resources/turn_memory/`

### Pre-Classification Hot Routing Hints (~2ms)
Before `QueryRouter.classify()` runs, `QueryRouter` calls `PersonalMemoryService.get_hot_routing_hints(conversation_id)` (~2ms Redis lookup, 0ms fail-open) to populate `focus_topic_title` and `recent_turn_hints` on `RoutingRequest`, ensuring short follow-ups stay in the right execution tier.

### Read Path Flow Diagram

```mermaid
flowchart TD
    Q["Incoming User Query"] --> HINTS["~2ms Redis Hot Hints -> QueryRouter.classify()"]
    HINTS --> ROUTE{"Selected Pipeline Route"}

    %% Snapshot Fast Path
    ROUTE -- "snapshot\n(Zero Qdrant / Zero Rerank)" --> SNAP_R["Redis Read (24h TTL)\nFocus Brief + Last 3 Raw Turns\n(Postgres fallback on miss)"]
    SNAP_R --> SNAP_KV["Snapshot 3-Zone Messages\nZone 1: Directive + Rules + Frozen Brief\nZone 2: Last 3 Raw Turns (user/assistant)\nZone 3: Inline Docs + Current Query"]
    SNAP_KV --> LLM_FAST["Main LLM"]

    %% Working Routes Path
    ROUTE -- "single_step /\nmulti_step / agentic" --> CNT{"Topic Count in Conv"}
    CNT -- "<= 1 Topic\n(0ms Short-Circuit)" --> SINGLE["Postgres Hydrate Focus Topic\n(Frozen Brief + Uncompacted Raw Turns)"]
    CNT -- "> 1 Topic\n(Dynamic Topic RAG)" --> QMEM["Qdrant Topic-Only Hybrid RRF\n(<= 4 Topic Candidates)"]
    QMEM --> PG_HYD["Hydrate Fresh Briefs + Uncompacted Turns\n+ Latest Chronological Turns (Parallel PG Read)"]
    PG_HYD --> PRUNE["MemoryPrunerEngine.prune_topics\n(max_k=2, min=0.45, ratio=0.65, <=3500 tok)"]
    PRUNE --> SHIFT{"0 Topics Kept?"}
    SHIFT -- "Yes & Short Follow-Up\n('I approved!', 'ok fine')" --> ATTACH["Attach Focus Topic\n(topic_shift_suspected=false)"]
    SHIFT -- "Yes & Distinct New Subject" --> FLAG["Keep Focus for Continuity\nSet topic_shift_suspected=true"]
    SHIFT -- "No (1-2 Topics Matched)" --> READY["Primary Topic + Optional Secondary Topic\n(+ Chronological recent_turns preserved)"]

    SINGLE --> WORK_KV["SingleStepRouter.build_kv_messages()\n(Shared by single_step, multi_step, agentic)"]
    ATTACH --> WORK_KV
    FLAG --> WORK_KV
    READY --> WORK_KV

    WORK_KV --> LLM_WORK["Main LLM / Agent Loop\n(Provider KV Cache Hints + Safe Fallback)"]
    LLM_WORK -. "Sees 'Turn #4: ...' in Brief?" .-> TOOL["MCP Tool: inspect_prev_turns(turn_ids)\n(Redis -> PG Fallback: Verbatim + action_trace)"]
    TOOL -.-> LLM_WORK
    LLM_WORK --> OUT["Stream Final Response (SSE)"]
```

### Exact 3-Zone KV-Cache Prompt Layout (`SingleStepRouter.build_kv_messages`)

To maximize provider KV-cache prefix reuse across consecutive turns on the same topic, all four routes separate **frozen prefix**, **append-only history**, and **per-turn dynamic suffix**:

| Zone | Message Position | Contents | Cache Stability |
| --- | --- | --- | --- |
| **Zone 1 (Frozen System Prefix)** | `messages[0]` (`role: "system"`) | 1. Base route directive + `SOURCE_PRIORITY_RULE` + `AUTONOMOUS_TOPIC_CONTINUITY_RULE` + `INTERNAL_NON_DISCLOSURE_RULE`<br>2. Tier 1 Identity + Tier 2 Global User Memory (`<= 450` tok) + Tier 3 Folder/Project Memory (`<= 600` tok) + Folder/Conversation `custom_instructions`<br>3. Static `SourceManifest` (`Available Sources`)<br>4. Primary Topic's **frozen** Two-Band `summary_brief` (`## Earlier In This Conversation — Topic Summary: {title}`) | **Byte-identical across turns** until the topic hits 4,000-token compaction (or docs/instructions change). Paired with alphabetically sorted tools when `<= 12` tools bypass retrieval! |
| **Zone 2 (Append-Only Turn Prefix)** | `messages[1..k]` (`user` / `assistant` pairs) | Primary Topic's active-branch uncompacted raw turns (`primary_topic.uncompacted_turns`, ordered `turn_index ASC`) — or up to 3 recent raw turns on `snapshot` | **Strictly append-only:** Turn *N+1* appends a new `user`/`assistant` pair at the tail without mutating any earlier token, hitting the KV cache for all prior turns! |
| **Zone 3 (Dynamic Per-Turn Suffix)** | `messages[-1]` (`role: "user"`) | 1. Missing **chronological recent turns** (`### Most Recent Turns In This Chat (Chronological)`) whenever `recent_turns` contains turns outside Zone 2 (e.g., an older topic was recalled or recent turns were just compacted)<br>2. Optional Secondary Retrieved Topic brief (cross-topic recall)<br>3. Optional `topic_shift_suspected` autonomous continuity note<br>4. Conditional image / zero-chunk / manifest inspection addenda<br>5. Ephemeral `inline_documents`<br>6. Per-turn retrieved RAG `chunks_block`<br>7. Current user query + vision images | Volatile per-turn suffix placed strictly at the end so it **never invalidates Zone 1 or Zone 2**, while guaranteeing the model never loses awareness of the user's immediate last 1–3 turns. |

### Provider-Aware KV Prompt Caching & Local Fallback (`clients/openai_client.py`)

All four chat routers funnel streaming calls through `create_chat_stream_with_fallback(..., prompt_cache_key=...)`:
- **Anthropic (`api.anthropic.com`) & OpenRouter Claude:** Attaches `cache_control: {"type": "ephemeral"}` breakpoints on Zone 1 (`messages[0]`) and the tail of Zone 2 (`messages[-2]` when multi-turn history exists) without mutating caller messages.
- **OpenAI & Azure OpenAI:** Sends a deterministic, PII-free `prompt_cache_key` (`rem-kv-<sha256[:24]>`) via `extra_body` for improved cache-shard routing under multi-user concurrency.
- **Local Runtimes (Ollama, vLLM, SGLang, `llama.cpp`) & Gemini / DeepSeek / Groq:** Sends zero proprietary cache parameters so native automatic prefix caching runs cleanly with zero risk of rejected fields.
- **Automatic Zero-Error Fallback & Telemetry:** If any endpoint rejects explicit cache hints with `BadRequestError`, it retries immediately without them, caches `(base_url, model)` in `_UNSUPPORTED_PROMPT_CACHE_MODELS` to avoid repeat round-trips, and logs cache-hit ratios via `log_prompt_cache_usage()` whenever `cached_tokens` / `cache_read_input_tokens` is reported.

### How `Turn #N:` Hop Anchors + `inspect_prev_turns` Work Together

1. **Active Uncompacted Turns (0 Tool Calls):** Recent turns on the active topic are already verbatim in **Zone 2**.
2. **Compacted Decisions & Facts (0 Tool Calls):** Older compacted turns live in the Two-Band Living Topic Brief in **Zone 1**, retaining pinned rules, exact numbers, and milestones.
3. **Deep Verbatim & Action Recall (On Demand):** When exact code, quotes, or past tool/delegation footprints from a compacted turn are needed, the model spots the inline `Turn #N:` anchor and invokes **`inspect_prev_turns`** (`Redis -> Postgres` fallback, matching `MemoryTurn.id`, `assistant_message_id`, or `turn_index`), receiving the verbatim `user_query`, `assistant_answer`, and compact `action_trace`.

---

## 3. Lifecycle Consistency (Branching, Forking, Deletion)

| Lifecycle Event | Behavior in `PersonalMemoryService` |
| --- | --- |
| **Conversation Delete** | `ChatService.delete_conversation` calls `memory_service.on_conversation_delete()`: enqueues `DELETE_CONVERSATION` outbox row (with direct Qdrant fallback), purges all Qdrant points for `conversation_id`, and invalidates Redis keys. |
| **Branch Switch / Message Edit / Regenerate** | `switch_branch`, `start_message_turn` (explicit `parent_message_id` edit including root-turn edits with `parent_message_id=None`), and `start_regenerate_turn` all invoke `on_branch_switch()` **before** the new run reads memory: flips `is_active_branch` on `memory.memory_turns`, resets active turns in affected topics to `is_compacted = false`, clears stale `summary_brief`, deactivates/defocuses empty abandoned-branch topics (`is_active=false`, ignored by `get_focus_topic`), enqueues outbox sync, and invalidates Redis so abandoned-branch facts never leak. |
| **Copy-on-Fork** | `on_conversation_fork()` clones only turns in `copied_message_id_map`. If a topic was forked mid-topic (losing later turns), its cloned `summary_brief` is cleared and flagged `needs_recompaction = true` with cloned turns set uncompacted—guaranteeing zero future-turn leaks. |

---

## 4. Related Documentation

- [memory-topic-buckets.md](./memory-topic-buckets.md) — High-level Topic Bucket v2 overview, storage model, and Topic-Only pruning budgets
- [retrieval-pipeline.md](./retrieval-pipeline.md) — Two-Anchor calibration and Dynamic Top-K Pruning (`DocumentReranker`)
- [query-router.md](./query-router.md) — Four-tier routing architecture + ~2ms Redis hot routing hints
- [adaptive-tool-retrieval.md](./adaptive-tool-retrieval.md) — `<= 12` tool bypass & deterministic alphabetical sorting
