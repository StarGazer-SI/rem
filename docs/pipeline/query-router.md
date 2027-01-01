# Query Complexity Router (Personal Chat)

Before running retrieval or spawning agents, every user query passes through a **Query Complexity Router** (`QueryRouter`) that selects the lightest pipeline capable of answering accurately. Instead of hosting a separate local ONNX/NLI model, routing runs through the shared **provider-agnostic `AsyncOpenAI` LLM client** (`MAIN_LLM_MODEL_NAME`, compatible with OpenAI, LiteLLM, vLLM, and `llama.cpp`) using strict Structured Outputs, preceded by a `0 ms` deterministic greeting fast-path.

```mermaid
flowchart LR
    Q["User Query"] --> HIL{"Active Pending\nHIL Lock?"}
    HIL -- "Yes (0 ms)" --> R3["agentic\n(Supervisor + Send() ChildLabourers\n+ Native HIL interrupt() + Checkpointer)"]
    HIL -- "No" --> G{"Greeting / Empty\nFast-Path?"}
    G -- "Yes (0 ms)" --> S["snapshot\n(Direct LLM + Hot Memory)"]
    G -- "No" --> LLM["QueryRouter LLM\n(Structured Output via AsyncOpenAI)"]
    LLM --> C{"snapshot AND\nLow Confidence?"}
    C -- "Yes (Safe Escalation)" --> R1["single_step\n(Hybrid RAG + Adaptive Tools)"]
    C -- "No" --> Out{"Selected Route"}
    LLM -. "Runtime / Parse Error" .-> R1
    Out --> S
    Out --> R1
    Out --> R2["multi_step\n(Single Cyclical ChildLabourer\nReAct Loop + Checkpointer)"]
    Out --> R3
```

---

## 1. The Four Pipeline Tiers

**Source:** `src/shares/route_enums.py`, `src/modules/router/shared/schema.py`, `src/modules/router/shared/query_router.py`

| Route (`PipelineRoute`) | Intended Workload | Memory & Tool Scope | Example Query |
| --- | --- | --- | --- |
| **`snapshot`** | Greetings, rephrasing, general knowledge, simple math, everyday advice | Zone 1 frozen focus brief + Zone 2 up to 3 recent raw turns only (no Qdrant/RAG/tools) | *"What is 25 * 4?"* |
| **`single_step`** | Direct lookup in internal company policies, handbooks, or uploaded files | Topic Bucket v2 (0ms `<= 1` topic short-circuit or Topic-Only Dynamic Topic RAG + 3-Zone KV-cache prompt) + single-pass RAG | *"What's the company policy for remote work?"* |
| **`multi_step`** | Comparing or synthesizing across multiple documents, revisions, or MCP tools | Topic Bucket v2 + Single cyclical `ChildLabourer` (`Plan → Discover → Act → Observe → Verify`), no HIL/sub-agents | *"Compare the 2022 and 2024 remote work policies"* |
| **`agentic`** | Autonomous multi-step workflows, collaborative doc drafting, external actions/HIL | Topic Bucket v2 + Supervisor + parallel LangGraph `Send()` `ChildLabourer`s + Turn Tracker + native HIL `interrupt()` | *"Find the travel policy, draft a guide, and email it to me"* |

Every routing call produces a validated decision containing `route`, clamped `confidence` (`0.0–1.0`), `reason`, `needs_clarification`, and `fallback_used`.

---

## 2. Deterministic Greeting Fast-Path

**Source:** `src/modules/router/shared/query_router.py`, `public/greetings.txt`

Short greetings and pleasantries (loaded from `public/greetings.txt`, overrideable via `GREETINGS_FILE_PATH`) as well as empty inputs bypass the LLM completely (`0 ms`) and route directly to `snapshot` with `confidence = 1.0`. `_normalize_text()` lowercases input, strips outer punctuation, and collapses extra whitespace before matching.

---

## 3. Provider-Agnostic LLM Classification (`QueryRouter`)

**Source:** `src/modules/router/shared/query_router.py`, `src/clients/openai_client.py`, `src/core/settings.py`

- **Zero Extra Model Footprint:** Reuses `get_llm_client()` (`LLM_PROVIDER_URL`, `MAIN_LLM_MODEL_NAME`) with no local ONNX/PyTorch weights to download or pin in RAM—running identically across cloud APIs and self-hosted OpenAI-compatible servers.
- **Structured Outputs + Fallback:** Requests a compact, schema-enforced JSON routing decision (`chat.completions.parse` with automatic `json_object` fallback for providers without strict `json_schema` support) at low temperature (`0.0–0.1`) and tight token cap.
- **Lightweight Context Awareness (~2ms Redis Hot Routing Hints):** Before invoking `classify()`, the top-level graph automatically calls `PersonalMemoryService.get_hot_routing_hints(conversation_id)` (~2ms Redis lookup, 0ms fail-open) to populate `focus_topic_title` and `recent_turn_hints` on `RoutingRequest`, ensuring short follow-ups (e.g., *"Compare that with last quarter"*, *"ok fine"*) stay in the right execution tier instead of being misclassified as standalone `snapshot` queries.
- **Transient Resilience:** Retries transient transport/rate-limit errors (`tenacity`) with bounded timeout so routing never stalls SSE startup.

---

## 4. Asymmetric Confidence Gate and Resilient Fallback

**Source:** `src/modules/router/shared/query_router.py`, `src/core/settings.py`

Misrouting is asymmetric: sending a general question to `single_step` is harmless because the calibrated reranker (`RERANKER_MIN_SCORE = 0.30`) and Dynamic Top-K Pruning drop off-topic chunks cleanly, whereas sending an internal policy or workspace question to `snapshot` risks hallucination.

1. **Conservative `snapshot` Escalation:** Ambiguous or low-confidence `snapshot` classifications escalate safely to `single_step` (`fallback_used = True`).
2. **Safe Failure Fallback:** If the LLM call times out, errors after retries, or returns unparseable output, the router logs the failure and defaults safely to `single_step` (`fallback_used = True`).

---

## 5. Downstream ReAct Sub-Pipelines (`multi_step` & `agentic`)

**Source:** `src/modules/router/shared/{child_labourer,multi_step,agentic}.py`, `src/modules/router/guardrails/stagnation.py`, `src/clients/langgraph_checkpointer.py`

Once `QueryRouter` selects `multi_step` or `agentic`, execution delegates to a LangGraph sub-pipeline built around four core primitives:

- **Universal Dynamic `ChildLabourer` (Plug-and-Play Scale):** Instead of hardcoding specialized workers per domain, one tool-agnostic `ChildLabourer` executes `Plan → Discover Tools → Propose → HIL Gate → Execute → Observe → Verify`. Connecting new MCP tools requires zero router or worker changes—the worker discovers authorized tools dynamically per thought via [Adaptive MCP Tool Retrieval](adaptive-tool-retrieval.md).
- **Single-Worker vs. Supervisor `Send()` Fan-Out:** `multi_step` runs one linear-but-cyclical `ChildLabourer` (read/analysis tools, no HIL) until verified complete; `agentic` adds an outer Supervisor that fans out independent tasks in parallel via LangGraph `Send()` and replans after observing worker outcomes.
- **Turn Tracker / Stagnation Guard (No Arbitrary Tool Caps):** Replaces low fixed tool-call limits with per-actor repetition tracking on both Supervisor and every `ChildLabourer`—injecting an explicit `STAGNATION ALERT` prompt at 2× repeat so stateless LLMs pivot, blocking cleanly at 3×, and pausing at a resumable soft checkpoint (see [Turn Tracker & Stagnation Detection](turn-tracker-and-stagnation.md)).
- **Durable PostgreSQL Checkpointing & Native `interrupt()`:** Every node transition persists in PostgreSQL (`thread_id = run_id`), enabling exact-node resume after sudden outages (`POST /runs/{id}/resume`) and crash-safe Human-in-the-Loop approval (`Command(resume=...)`) without re-running completed parallel sibling branches.

---

## 6. Phase 2 Separation (Workspace Routing)

Shared conversational routing (`src/modules/router/shared/`) powers both Personal Chat (where every user message expects an AI reply) and multi-user Workspace channels. Workspace channels layer `src/modules/router/workspace_chat/` (`WorkspaceEngagementClassifier` + `WorkspaceQueryRouter`) on top, adding a **silence vs. respond gate** (explicit `@mentions`, reply-to-AI, HIL overrides, anti-nuisance suppressions, and `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` zero-shot NLI) without overloading shared routing tiers.
