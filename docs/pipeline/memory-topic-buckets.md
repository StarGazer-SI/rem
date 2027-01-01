# Conversational Memory Pipeline (Topic Bucket v2)

The **Topic Bucket v2 Memory Pipeline** manages short-term and long-term conversational memory for Phase 1 personal chats. Every conversation organizes turns into a clean, KV-cache-friendly two-level hierarchy (**Conversation → Topic Buckets → Raw Turns**) across **PostgreSQL** (durable source of truth + transactional sync outbox), **Redis** (sub-5ms hot working cache & write lock), and **Qdrant** (**Topic-Only** hybrid semantic + BM25 recall).

Each **Topic Bucket** owns BOTH:
1. Its **Two-Band Living Topic Brief** (target `1,200–1,500` tokens, hard cap `2,000` tokens, with inline `Turn #N:` hop anchors), which stays **frozen across turns** until compaction fires.
2. Its own **uncompacted raw turn block** (`memory.memory_turns` with `topic_id = topic.id` and `is_compacted = false`), appended cleanly turn-by-turn until that topic reaches **`4,000` uncompacted tokens**.

On every turn, **Dynamic Topic RAG** retrieves only the Topic Bucket(s) strongly relevant to the user's current query (and short-circuits Qdrant/reranker at `0 ms` when `<= 1` topic exists).

```mermaid
flowchart LR
    Q["User Query"] --> HINTS["~2ms Redis Hot Hints\n(focus_topic_title + recent_turn_hints)"]
    HINTS --> R{"QueryRouter"}

    R -- "snapshot" --> SNAP["Redis Fast-Path\n(Zone 1 Frozen Brief +\nZone 2 Last 3 Raw Turns)"]
    SNAP --> LLM["Main LLM"]

    R -- "single_step /\nmulti_step / agentic" --> CNT{"Topics in Conv\n<= 1?"}
    CNT -- "Yes (0ms Bypass)" --> HYD1["Hydrate Focus Topic\n+ Uncompacted Raw Turns"]
    CNT -- "No (> 1 Topic)" --> QDR["Topic-Only Qdrant Hybrid RRF\n(Scoped to conversation_id)"]
    QDR --> PRUNE["Two-Anchor Reranker +\nDynamic Top-K Pruning\n(max_k=2, budget=3500 tok)"]
    PRUNE --> HYD2["Hydrate Primary & Secondary\nTopic Briefs + Uncompacted Turns"]
    HYD1 --> KV["3-Zone KV-Cache Prompt\nZone 1: Frozen System + Brief\nZone 2: Append-Only Raw Turns\nZone 3: RAG Chunks + Query"]
    HYD2 --> KV
    KV --> LLM
    LLM -. "Need compacted turn?" .-> INSP["inspect_prev_turns\n(Verbatim Text + action_trace)"]
    INSP -.-> LLM

    LLM --> SAVE["Sync Commit\n(chat.messages)"]
    SAVE -. "BackgroundTask" .-> BG["Write Graph\n1. Persist Raw Turn + action_trace\n2. Hysteresis or Option B LLM Router\n3. Pre-Creation Dedup (>= 0.85)\n4. Compact Topic ONLY at >= 4,000 tok"]
    BG -.-> STORE["Postgres + memory.sync_outbox\n-> Drain to Qdrant -> Refresh Redis"]
```

---

## 1. Overview & Storage Responsibilities

**Source & Schema:**
- ORM & Migration: `src/modules/model_memory/personal_chat/model.py` (`memory.conversation_topics`, `memory.memory_turns`, `memory.sync_outbox`), Alembic revision `b2d4e6f80912`
- Pure Engines: `src/modules/model_memory/personal_chat/{topic_drift,summarizer,pruner}.py`
- Data Access & Graphs: `src/modules/model_memory/personal_chat/{repository,vector_store,read_graph,write_graph,service}.py`
- Turn Inspection Tool: `src/modules/mcp_server/resources/turn_memory/` (`inspect_prev_turns`)

All records are strictly scoped to `(owner_user_id, conversation_id, is_active_branch=true)`:

| Store | Responsibility | Key Properties |
| --- | --- | --- |
| **PostgreSQL (`memory` schema)** | Durable source of truth & outbox | Stores `conversation_topics` (`summary_brief`, `uncompacted_token_est`, `needs_recompaction`, `version`, `qdrant_synced_version`), `memory_turns` (`topic_id`, `secondary_topic_id`, `is_compacted`, `token_count`, `action_trace`, FK to `chat.messages`), and `sync_outbox` (`upsert_topic`, `update_topic_flags`, `delete_conversation`). No `structured_facts` JSONB, no per-turn summaries, no `memory_turn_topics` join table. |
| **Qdrant (`memory_{user_id}`)** | **Topic-Only** semantic & keyword recall | Indexes **1 hybrid point per Topic Bucket** (`record_type="topic"`, named `dense` cosine + `bm25` IDF vectors over `title + summary_brief + uncompacted_preview`). Zero per-turn vectors (`record_type="turn"` removed). Filtered by `conversation_id`. Cleaned automatically on conversation deletion via `on_conversation_delete`. |
| **Redis (24h TTL)** | Sub-5ms hot working cache & write lock | Caches the active focus `TopicBrief`, recent raw turns (`memory:recent:{conv_id}`), `TurnDetail` entries for `inspect_prev_turns`, and a per-conversation lock (`memory:lock:{conv_id}`). Falls back cleanly to Postgres on cache miss and to PostgreSQL `pg_advisory_xact_lock` when Redis is disabled. |

**LangGraph Boundary:** When `multi_step` or `agentic` routes execute inside LangGraph, LangGraph owns **per-run workflow state and HIL pause/resume checkpoints** only. Conversational memory lives exclusively in Postgres, Qdrant, and Redis so Message Branching, Copy-on-Fork, and conversation deletion stay consistent and unbloated.

---

## 2. Problems Topic Bucket v2 Solves

| Failure Mode | How Topic Bucket v2 Solves It |
| --- | --- |
| **Sliding Window Amnesia & Topic Interference:** Switching from *Memory Design* to *CSS Viewport* and back either forgets *Memory Design* or pollutes it with CSS turns. | Each topic owns its own `summary_brief` **and** its own uncompacted raw turns (`memory_turns.topic_id`). Dynamic Topic RAG retrieves only strongly relevant topic(s) for the current query. |
| **KV-Cache Thrashing:** Rewriting `messages[0]` every turn (rolling summaries, RAG chunks inside system prompt, unstable tool lists) invalidates provider prompt caching. | **3-Zone Prompt Layout:** Zone 1 (`messages[0]`) stays frozen until a topic hits 4,000 tokens; Zone 2 (`messages[1..k]`) appends raw turns as real `user`/`assistant` messages; Zone 3 (trailing `user` message) holds volatile chunks, secondary topics, and addenda. Tools are sorted alphabetically when `<= 12` bypasses dynamic tool retrieval. |
| **Short Ambiguous Confirmations Misrouted:** Replies like `"I approved!"` or `"ok fine"` have near-zero cosine similarity against dense topic embeddings and used to spawn bogus topics or lose context. | **Option B async background LLM Topic Router** inspects the previous turn preview whenever embedding similarity is ambiguous (`0 ms` TTFT impact), while the read path detects short referential follow-ups via `is_short_referential_followup()`. |
| **Brief Erosion on Long Threads:** Small 350–500 token summaries drop earlier decisions, numbers, and rules after repeated compactions. | **Two-Band Living Topic Brief** (`1,200–1,500` target tokens, `2,000` hard cap) separates permanent **Pinned Rules, Decisions & Exact Identifiers** from compressed **Chronological Milestones** + **Open Items**, keeping every key decision intact with `Turn #N:` hop anchors. |
| **Duplicate Topics Overwriting Existing Briefs:** Running dedup *after* compaction could overwrite an existing topic's rich brief. | Semantic dedup (`>= 0.85`) runs **before topic creation** during routing, appending the raw turn into the existing topic's uncompacted block without touching its existing `summary_brief`. |
| **Loss of Execution Context & Exact Wording:** Compaction discards which tools ran, what sub-agents produced, or exact code/numbers. | Every raw turn stores a compact, secret-free `action_trace` (`route`, `tools`, `delegated_tasks`, `hil_decisions`, `documents_touched`). `inspect_prev_turns` returns both verbatim text and `action_trace` via inline `Turn #N:` anchors. |
| **Dual-Store Drift & Orphan Vectors:** Mid-write crashes, conversation deletes, branch switches, or mid-topic forks left stale Qdrant points or leaked abandoned-branch facts. | Every Postgres mutation writes to `memory.sync_outbox` in the same transaction (`qdrant_synced_version` watermark), drained immediately after commit. Deletes purge Qdrant points; branch switches & mid-topic forks clear stale briefs and set `needs_recompaction = true`. |

---

## 3. Route-Aware Memory Budgets & Autonomous Topic Shift

- **`snapshot` (Ultra-Fast):** Reads the current focus Topic Brief (Zone 1) + up to 3 recent raw turns (Zone 2) from Redis (~2ms, Postgres fallback on miss). **Zero Qdrant searches and zero reranking.**
- **`single_step` / `multi_step` / `agentic` (Grounded Work):**
  - **`<= 1` Topic in Conversation (0ms Short-Circuit):** Skips Qdrant and Reranker completely, hydrating the single focus topic's frozen brief + uncompacted raw turns directly from Postgres.
  - **`> 1` Topics in Conversation (Dynamic Topic RAG):** Searches Qdrant (`record_type="topic"`, up to 4 candidates), hydrates fresh briefs + uncompacted turns from Postgres, and prunes via `MemoryPrunerEngine.prune_topics()`.
  - **Autonomous Topic-Shift Continuity:** When the user introduces an unrelated new subject (pruner drops all topics and query is not a short referential follow-up), the read graph keeps focus context for continuity and sets `topic_shift_suspected = true`. Paired with `AUTONOMOUS_TOPIC_CONTINUITY_RULE`, the model answers the new topic directly and may naturally offer to connect it to the prior discussion or explore the new topic further—without forcing an artificial link.

---

## 4. Topic-Only Dynamic Top-K Pruning

**Reuses:** Two-Anchor Score Normalization & Dynamic Top-K Pruning from [retrieval-pipeline.md](./retrieval-pipeline.md) (`src/modules/rag/retriever/document_reranker.py`, `src/modules/rag/retriever/calibration.py`).

Because Qdrant is **Topic-Only** in v2 (each topic card combines `title + summary_brief + uncompacted_turns` preview), pruning runs on Topic Buckets only—eliminating per-turn vector overhead and redundant reranker calls:

| Memory Target | Candidate Pool | `max_k` | `min_score` | `relative_ratio` | `token_budget` |
| --- | --- | --- | --- | --- | --- |
| **Topic Buckets (`prune_topics`)** | `<= 4` | `2` (1 primary + 0–1 secondary) | `0.45` | `0.65` | `3,500` tokens |

- **Total Active Topic Footprint:** Frozen Two-Band brief (`1,200–2,000` tokens) + uncompacted raw turns (`0–4,000` tokens) keeps each active topic bounded around **~5,000–6,000 tokens**.
- **RRF Fallback Safety:** If the reranker is disabled or fails transiently, `prune_topics` falls back cleanly using `apply_score_threshold=False`, preserving RRF rank order bounded by `max_k` and `token_budget`.

---

## 5. Related Documentation

- [summarization_and_memory_injection.md](./summarization_and_memory_injection.md) — Detailed background write pipeline, Option B topic routing, 4,000-token Two-Band compaction, and 3-Zone KV-cache injection
- [query-router.md](./query-router.md) — Four-tier query complexity routing + ~2ms Redis hot routing hints
- [adaptive-tool-retrieval.md](./adaptive-tool-retrieval.md) — `<= 12` tool bypass with deterministic alphabetical sorting for KV-cache stability
- [retrieval-pipeline.md](./retrieval-pipeline.md) — Hybrid RRF search, Two-Anchor calibration, and Dynamic Top-K Pruning
