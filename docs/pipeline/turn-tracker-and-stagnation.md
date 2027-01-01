# Turn Tracker & Stagnation Detection (Repetitive-Turn Guard)

Stateless LLMs have no built-in awareness that they are repeating the exact same tool call, hitting the exact same failing query, or oscillating endlessly between planning and verification. Traditional agent frameworks paper over this with low arbitrary tool-call caps (`max_tool_calls = 3`, `max_steps = 5`), which prematurely cut off legitimate complex workflows while still wasting tokens on stuck loops.

Project Rem replaces arbitrary low tool caps with a **checkpoint-serializable Turn Tracker** (`StagnationTracker` in `src/modules/router/guardrails/stagnation.py`). It tracks every reasoning/action turn across **both** the outer `AgenticRouter` Supervisor and every universal `ChildLabourer` worker (including `MultiStepRouter`), alerts the stateless model explicitly when it begins repeating itself, cleanly halts unrecoverable loops, and replaces hard cutoffs with a generous **resumable soft checkpoint** backed by PostgreSQL LangGraph checkpoints.

---

## High-Level Decision Flow

```mermaid
flowchart TD
    ACT["Actor Executes Turn<br/>(Supervisor Dispatch / ChildLabourer Tool Call / Verify Retry)"] --> FP["Build Canonical ActionFingerprint<br/>• actor_id (supervisor | multi_step | task_id)<br/>• action_type + target_name<br/>• canonical_hash(sorted/normalized args)<br/>• normalize_error_signature(UUID-stripped error)<br/>• canonical_hash(output)"]
    FP --> EVAL{"Evaluate Actor History<br/>(Isolated by actor_id)"}

    EVAL -->|"3x identical action/args OR<br/>3x identical consecutive error OR<br/>3x zero-progress verify/replan"| BLOCK["BLOCKED_STAGNANT<br/>Emit structured blocker_reason<br/>Stop loop cleanly (preserve checkpoint)"]

    EVAL -->|"2x identical action/args OR<br/>2x identical consecutive error OR<br/>2x zero-progress verify/replan"| WARN["WARN_REPETITIVE<br/>Inject explicit STAGNATION ALERT prompt<br/>into model's next Plan/Act turn so it pivots"]

    EVAL -->|"No repetition AND<br/>cycles_since_checkpoint >= 40"| SOFT["SOFT_CHECKPOINT<br/>Pause via native LangGraph interrupt()<br/>User inspects & resumes (resets window)"]

    EVAL -->|"Distinct progressing turn"| OK["OK<br/>Continue ReAct loop uninterrupted<br/>(No low fixed tool-call cap)"]

    WARN --> NEXT["Next ReAct Plan/Act Cycle<br/>(Model reads alert & changes strategy)"]
    SOFT -. "POST /runs/{run_id}/resume" .-> NEXT
```

---

## 1. Why a Turn Tracker Instead of Hard Tool Caps

| Approach | What Happens on a 12-Step Legitimate Task | What Happens When a Model Gets Stuck |
| --- | --- | --- |
| **Hard Low Cap (`max_steps=5`)** | Silently strips tools and truncates mid-task, returning an incomplete answer. | Still burns all 5 steps repeating the same broken call with zero feedback to the model. |
| **Turn Tracker (`StagnationTracker`)** | Runs all 12+ distinct steps cleanly (`OK` on every step with new arguments/evidence) until the **Verify** gate confirms completion. | Detects repetition on Turn 2, injects an explicit `STAGNATION ALERT` prompt so the stateless LLM can pivot on Turn 3, and cleanly blocks at 3× if it still cannot make progress. |

---

## 2. Canonical Turn Fingerprinting

**Source:** `src/modules/router/guardrails/stagnation.py`

Every observed turn is recorded as a JSON/msgpack-serializable `ActionFingerprint` inside LangGraph state (so turn history survives PostgreSQL checkpointing and exact-node resume across restarts):

1. **Actor Isolation (`actor_id`):**
   - Outer Supervisor tracks under `actor_id = "supervisor"`.
   - `MultiStepRouter` tracks under `actor_id = "multi_step"`.
   - Each parallel `Send()` `ChildLabourer` tracks independently under its own `actor_id = task_id`.
   - One worker repeating a failing SQL query never pollutes a sibling worker's or the Supervisor's history.
2. **Canonical Argument Hashing (`canonical_hash`):**
   - Recursively sorts dictionary keys and collapses trivial whitespace before hashing with SHA-256 (`[:24]`).
   - `{"query": "Q3   revenue", "top_k": 5}` and `{"top_k": 5, "query": " Q3 revenue "}` produce the **exact same** `args_hash`, preventing cosmetic formatting changes from evading detection.
   - Distinct queries (`WHERE month = 1`, `WHERE month = 2`, ..., `WHERE month = 15`) produce distinct `args_hash` values and stay `OK` with **zero false positives**.
3. **UUID-Normalized Error Signatures (`normalize_error_signature`):**
   - Strips dynamic UUIDs (`<uuid>`) and normalizes whitespace/casing in error messages.
   - If a model tweaks a SQL query slightly across turns but hits the exact same underlying error (`Table does not exist` or `Permission denied`), the Turn Tracker catches the repeated root error immediately.

---

## 3. Detection Modes & Graduated Interventions

The tracker evaluates three repetition failure modes plus a resumable soft checkpoint:

### Repetition Modes
1. **Identical Action Repeat (`identical_action_repeat`):**
   - Same `(action_type, target_name, args_hash)` repeated consecutively or producing the exact same `(output_hash, error_signature)`.
2. **Identical Consecutive Error (`identical_error_repeat`):**
   - Consecutive failures sharing the same `(action_type, target_name, error_signature)` even if arguments changed slightly.
3. **Zero-Progress Verify / Replan Oscillation (`zero_progress_oscillation`):**
   - Consecutive `verify_retry` or `replan` turns where the underlying evidence digest (`output_hash`) did not change at all.

### Graduated Verdicts (`StagnationVerdict`)

| Verdict (`StagnationStatus`) | Trigger Default | Behavior |
| --- | --- | --- |
| **`OK`** | Distinct progressing turn | Loop continues normally until `Verify` passes or the model reports completion. |
| **`WARN_REPETITIVE`** | `AGENT_STAGNATION_WARN_THRESHOLD = 2` | Does **not** terminate the run. Generates an explicit `STAGNATION ALERT` prompt injected into the LLM's next `plan_step` / `propose_action` / `supervisor_plan` payload instructing it to change arguments, discover a different tool, or report a structured blocker. |
| **`BLOCKED_STAGNANT`** | `AGENT_STAGNATION_BLOCK_THRESHOLD = 3` | Stops the actor cleanly with `status = "blocked"` and a structured `blocker_reason` so the user gets a transparent explanation instead of an infinite token burn. |
| **`SOFT_CHECKPOINT`** | `AGENT_SOFT_CYCLE_CHECKPOINT = 40` | Pauses durably via native LangGraph `interrupt({"type": "soft_checkpoint", ...})` so the user can inspect progress and click **Resume** (`POST /api/private/chat/runs/{run_id}/resume`), which calls `acknowledge_checkpoint_resume(actor_id)` and opens a fresh 40-cycle window without losing prior work. |

---

## 4. Dual-Layer Enforcement (Supervisor + Every `ChildLabourer`)

```mermaid
flowchart LR
    subgraph Sup["Outer Agentic Supervisor (actor_id='supervisor')"]
        SP["supervisor_plan<br/>(Reads Supervisor STAGNATION ALERT)"]
        SO["supervisor_observe<br/>(Tracks dispatched waves & failures)"]
        SV["supervisor_verify<br/>(Tracks zero-progress verify retries)"]
        SP -->|"Send() Parallel"| W1
        SP -->|"Send() Parallel"| W2
        W1 & W2 --> SO --> SP
        SP --> SV
        SV -. "Failed verify" .-> SP
    end

    subgraph W1["ChildLabourer #1 (actor_id='t1')"]
        P1["plan_step<br/>(Reads Worker STAGNATION ALERT)"] --> A1["discover -> propose -> execute"] --> O1["observe<br/>(Tracks tool calls & errors)"] --> P1
        P1 --> V1["verify<br/>(Tracks worker verify retries)"]
    end

    subgraph W2["ChildLabourer #2 (actor_id='t2')"]
        P2["plan_step"] --> A2["discover -> propose -> execute"] --> O2["observe"] --> P2
        P2 --> V2["verify"]
    end
```

- **Worker Layer (`ChildLabourer` in `child_labourer.py` & `MultiStepRouter` in `multi_step.py`):**
  - `observe` evaluates every tool/reasoning outcome from `execute_actions`.
  - `verify` evaluates failed verification retries against a digest of all collected observations.
  - Repetition alerts are injected into both `plan_step` (`stagnation_alert`) and `propose_action` (`CRITICAL WARNING`) so the stateless model immediately pivots.
- **Supervisor Layer (`AgenticRouter` in `agentic.py`):**
  - `supervisor_observe` evaluates every fanned-in wave of `ChildLabourer` outcomes so the Supervisor cannot repeatedly dispatch identical failing worker assignments.
  - `supervisor_verify` evaluates failed goal verifications so the Supervisor cannot oscillate infinitely between `supervisor_verify` and `supervisor_plan`.

---

## 5. Configuration Reference

**Source:** `src/core/settings.py`

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `AGENT_STAGNATION_WARN_THRESHOLD` | `2` | Consecutive/identical repeats before injecting `STAGNATION ALERT` into the model prompt. |
| `AGENT_STAGNATION_BLOCK_THRESHOLD` | `3` | Repeats without progress before exiting cleanly with `status = "blocked"`. |
| `AGENT_SOFT_CYCLE_CHECKPOINT` | `40` | Resumable cycle window before pausing via native `interrupt()` (`SOFT_CHECKPOINT`). |
| `AGENT_GRAPH_RECURSION_LIMIT` | `120` | Hard LangGraph graph-hop safety ceiling per invocation. |

---

## Related Documentation
- **[Query Complexity Router](query-router.md)**
- **[Adaptive MCP Tool Retrieval](adaptive-tool-retrieval.md)**
- **[Summarization & Memory Injection](summarization_and_memory_injection.md)**
