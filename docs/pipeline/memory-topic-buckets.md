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
    PRUNE --> HYD2["Hydrate Primary & Secondary\nTopic Briefs + Uncompacted Turns\n+ Latest Chronological Turns"]
    HYD1 --> KV["3-Zone KV-Cache Prompt\nZone 1: Tier 1-3 + Frozen Brief\nZone 2: Append-Only Raw Turns\nZone 3: Missing Recent + RAG + Query"]
    HYD2 --> KV
    KV --> LLM["Main LLM\n(Provider KV Cache + Safe Fallback)"]
    LLM -. "Need compacted turn?" .-> INSP["inspect_prev_turns\n(Verbatim Text + action_trace)"]
    INSP -.-> LLM

    LLM --> SAVE["Sync Commit\n(chat.messages)"]
    SAVE -. "BackgroundTask" .-> BG["Write Graph\n1. Persist Raw Turn + action_trace\n2. Trivial Greeting Fast-Attach OR\n   Hysteresis / Option B LLM Router\n3. Pre-Creation Dedup (>= 0.85)\n4. Compact Topic ONLY at >= 4,000 tok"]
    BG -.-> STORE["Postgres + memory.sync_outbox\n-> Drain to Qdrant -> Refresh Redis"]
```

---

## 1. Overview & Storage Responsibilities

**Source & Schema:**
- ORM & Migrations: `src/modules/model_memory/personal_chat/model.py` (`memory.conversation_topics`, `memory.memory_turns`, `memory.sync_outbox`, `memory.user_memories`, `memory.folder_memories`), Alembic revisions `b2d4e6f80912` & `c3e5f7a91024`
- Pure Engines: `src/modules/model_memory/personal_chat/{topic_drift,summarizer,pruner}.py`
- Data Access & Graphs: `src/modules/model_memory/personal_chat/{repository,vector_store,read_graph,write_graph,service,memory_control,router}.py`
- Provider KV Caching: `src/clients/openai_client.py` (`apply_provider_prompt_cache_hints`, `build_prompt_cache_key`, `extract_cached_prompt_tokens`)
- Workspace-Wide Config: `src/core/runtime_config/{sections,store,labels}.py` (`memory.config`, Postgres `system.config_entries` + Redis `system:config:snapshot` + `devops/` `SYSTEM_CONFIG_SEED_PATH`)
- Turn Inspection Tool: `src/modules/mcp_server/resources/turn_memory/` (`inspect_prev_turns`)

All episodic topic/turn records are strictly scoped to `(owner_user_id, conversation_id, is_active_branch=true)`, while explicit cross-conversation memory (`user_memories` / `folder_memories`) is private to `owner_user_id` and injected into Zone 1 (never RAG-filtered):

| Store | Responsibility | Key Properties |
| --- | --- | --- |
| **PostgreSQL (`memory` & `system` schemas)** | Durable source of truth, outbox & config | Stores `conversation_topics` (`summary_brief`, `uncompacted_token_est`, `needs_recompaction`, `version`, `qdrant_synced_version`), `memory_turns` (`topic_id`, `secondary_topic_id`, `is_compacted`, `token_count`, `action_trace`, FK to `chat.messages`), `sync_outbox`, `user_memories` (Tier 2 global), `folder_memories` (Tier 3 project), and workspace-wide `system.config_entries` (`memory.config`). |
| **Qdrant (`memory_{user_id}`)** | **Topic-Only** semantic & keyword recall | Indexes **1 hybrid point per Topic Bucket** (`record_type="topic"`, named `dense` cosine + `bm25` IDF vectors over `title + summary_brief + uncompacted_preview`). Zero per-turn vectors (`record_type="turn"` removed). Filtered by `conversation_id`. Cleaned automatically on conversation deletion via `on_conversation_delete`. |
| **Redis (24h TTL)** | Sub-5ms hot working cache, config cache & write lock | Caches the active focus `TopicBrief`, recent raw turns (`memory:recent:{conv_id}`), `TurnDetail` entries for `inspect_prev_turns`, per-conversation write lock (`memory:lock:{conv_id}`), and global Tier 1 config snapshot (`system:config:snapshot` + `system:config:invalidated` Pub/Sub). Falls back cleanly to Postgres on cache miss and to PostgreSQL `pg_advisory_xact_lock` when Redis is disabled. |

**LangGraph Boundary:** When `multi_step` or `agentic` routes execute inside LangGraph, LangGraph owns **per-run workflow state and HIL pause/resume checkpoints** only. Conversational memory lives exclusively in Postgres, Qdrant, and Redis so Message Branching, Copy-on-Fork, and conversation deletion stay consistent and unbloated.

---

## 2. Problems Topic Bucket v2 Solves

| Failure Mode | How Topic Bucket v2 Solves It |
| --- | --- |
| **Sliding Window Amnesia & Topic Interference:** Switching from *Memory Design* to *CSS Viewport* and back either forgets *Memory Design* or pollutes it with CSS turns. | Each topic owns its own `summary_brief` **and** its own uncompacted raw turns (`memory_turns.topic_id`). Dynamic Topic RAG retrieves only strongly relevant topic(s) for the current query. |
| **KV-Cache Thrashing & Provider Incompatibility:** Rewriting `messages[0]` every turn invalidates provider prompt caching, while hardcoding proprietary cache parameters breaks local runtimes. | **3-Zone Prompt Layout + Provider-Aware KV Hints:** Zone 1 (`messages[0]`) stays frozen until a topic hits 4,000 tokens; Zone 2 (`messages[1..k]`) appends raw turns as real `user`/`assistant` messages; Zone 3 (trailing `user` message) holds volatile chunks, missing chronological recent turns, secondary topics, and addenda. `openai_client.py` attaches `cache_control: {"type": "ephemeral"}` (Anthropic/OpenRouter Claude) or hashed `prompt_cache_key` (OpenAI/Azure) with automatic `BadRequestError` fallback, while leaving local Ollama/vLLM/SGLang/`llama.cpp` untouched for native prefix caching. |
| **Short-Term Chronological Blindness on Topic Recall:** Recalling an older topic via Topic RAG could hide what the user literally just said 1–3 turns ago in another topic. | `read_graph.py` always fetches the conversation's actual latest chronological active turns (`get_recent_active_turns`) in parallel with `primary_topic`. `build_kv_messages()` keeps Zone 1+2 frozen on `primary_topic` and appends only missing chronological turns to Zone 3 under `### Most Recent Turns In This Chat (Chronological)`. |
| **Trivial Greetings Fragmenting Topics:** Casual small talk (`"Hi, rem what ya doin?"`, `"thanks"`, `"ok"`) had near-zero cosine similarity to technical topics and spawned bogus topic buckets. | `is_trivial_social_turn()` in `topic_drift.py` attaches short pleasantries directly to the active focus topic (`UPSERT_ACTIVE`, `0` LLM calls) when no tools/delegations ran, preventing fragmentation. |
| **Short Ambiguous Confirmations Misrouted:** Replies like `"I approved!"` or `"ok fine"` have near-zero cosine similarity against dense topic embeddings and used to spawn bogus topics or lose context. | **Option B async background LLM Topic Router** inspects the previous turn preview whenever embedding similarity is ambiguous (`0 ms` TTFT impact), while the read path detects short referential follow-ups via `is_short_referential_followup()`. |
| **Brief Erosion on Long Threads:** Small 350–500 token summaries drop earlier decisions, numbers, and rules after repeated compactions. | **Two-Band Living Topic Brief** (`1,200–1,500` target tokens, `2,000` hard cap) separates permanent **Pinned Rules, Decisions & Exact Identifiers** from compressed **Chronological Milestones** + **Open Items**, keeping every key decision intact with `Turn #N:` hop anchors. |
| **Duplicate Topics Overwriting Existing Briefs:** Running dedup *after* compaction could overwrite an existing topic's rich brief. | Semantic dedup (`>= 0.85`) runs **before topic creation** during routing, appending the raw turn into the existing topic's uncompacted block without touching its existing `summary_brief`. |
| **Loss of Execution Context & Exact Wording:** Compaction discards which tools ran, what sub-agents produced, or exact code/numbers. | Every raw turn stores a compact, secret-free `action_trace` (`route`, `tools`, `delegated_tasks`, `hil_decisions`, `documents_touched`). `inspect_prev_turns` returns both verbatim text and `action_trace` via inline `Turn #N:` anchors. |
| **Dual-Store Drift, Orphan Vectors & Edit-Branch Leaks:** Mid-write crashes, deletes, branch switches, message edits, regenerates, or mid-topic forks leaked abandoned-branch facts. | Every Postgres mutation writes to `memory.sync_outbox` in the same transaction (`qdrant_synced_version` watermark), drained immediately after commit. Deletes purge Qdrant points; branch switches, message edits (including root-turn edits), regenerates, and mid-topic forks sync active-branch flags, clear stale briefs, and set `needs_recompaction = true`. `get_focus_topic` fallback ignores deactivated topics (`is_active=true`). |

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

- **Total Active Topic Footprint:** Frozen Two-Band brief (`1,200–2,000` tokens) + uncompacted raw turns (`0–4,000` tokens) keeps each active topic bounded around **~5,000–6,000 tokens**, plus workspace-capped Tier 2 Global (`450` tok) and Tier 3 Project (`600` tok) memory prefixes.
- **RRF Fallback Safety:** If the reranker is disabled or fails transiently, `prune_topics` falls back cleanly using `apply_score_threshold=False`, preserving RRF rank order bounded by `max_k` and `token_budget`.

---

## 5. Cross-Conversation Memory Hierarchy & Global Admin Configuration

| Tier | Scope & Storage | Control Surface | Default Budget |
| --- | --- | --- | --- |
| **Tier 1 — User Identity** | Safe non-PII projection (`preferred_name`, `country`) from `user_profile` | User profile (`/profile`, read-only preview at `/settings/memory`) | ~30 tokens |
| **Tier 2 — Global User Memory** | Private per-user preferences & rules (`memory.user_memories`, never RAG-filtered) | User CRUD at `/settings/memory` (bounded by workspace cap) | `450` tokens (`global_memory_token_budget`) |
| **Tier 3 — Project / Folder Memory** | Private per-folder project context (`memory.folder_memories`, inherited by chats in folder) | User CRUD in Folder settings (read-only view in Conversation settings) | `600` tokens (`folder_memory_token_budget`) |
| **Tier 4 — Episodic Topic Buckets** | Per-conversation Topic Buckets + raw turns (`memory.conversation_topics` / `memory.memory_turns`) | Automatic (read-only topic visibility in Conversation settings) | `4,000` raw + `1,500` brief (`compaction_token_threshold`, `default_max_brief_tokens`) |

**Workspace-Wide Tuning (`ADMIN` / `SUPER_ADMIN` Only):**
- **Pre-Deploy / Deployment (`devops/`):** Configured via the Setup Wizard **Memory** step → materialized to `${REM_HOME}/config/system-config.seed.json` (mounted read-only at `SYSTEM_CONFIG_SEED_PATH`) and seeded into PostgreSQL on initial boot (seed-if-absent so restarts never overwrite live admin edits).
- **Post-Deploy Live Tuning (`server/` + `web_client/`):** Managed strictly by `ADMIN` / `SUPER_ADMIN` users at **`/admin/memory`** (and `/admin/config` → **Conversation Memory & Summaries**), persisted in PostgreSQL (`system.config_entries` / `system.config_snapshots`), cached in Redis (`system:config:snapshot`), and hot-reloaded across workers via Redis Pub/Sub (`system:config:invalidated`). Individual end-users have zero access to tune thresholds or token caps.

---

## 6. Related Documentation

- [summarization_and_memory_injection.md](./summarization_and_memory_injection.md) — Detailed background write pipeline, Option B topic routing, 4,000-token Two-Band compaction, and 3-Zone KV-cache injection
- [query-router.md](./query-router.md) — Four-tier query complexity routing + ~2ms Redis hot routing hints
- [adaptive-tool-retrieval.md](./adaptive-tool-retrieval.md) — `<= 12` tool bypass with deterministic alphabetical sorting for KV-cache stability
- [retrieval-pipeline.md](./retrieval-pipeline.md) — Hybrid RRF search, Two-Anchor calibration, and Dynamic Top-K Pruning
