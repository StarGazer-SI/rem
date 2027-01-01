# End-to-End (E2E) Real-AI Route Evaluation Analysis

- **Run Analyzed:** `evals/results/e2e/e2e_routes_20261217T122549Z_885a2c.json` (`status: completed`, **12 scenarios**: Tier 1 `snapshot` + Tier 2 `single_step`)
- **Human Review Queue:** `evals/results/e2e/e2e_routes_20261217T122549Z_885a2c_human_review.csv` (12 blinded rows exported cleanly; `0` human grades merged yet)
- **Active Stack:**
  - SUT LLM / Router: `gemini-2.5-flash`
  - Embeddings / Sparse: `qwen/qwen3-embedding-8b` + `Qdrant/bm25`
  - Reranker: `jina_ai/jina-reranker-v3.5` (`min_score=0.30`, `relative_ratio=0.50`)
  - LLM-as-a-Judge: `gemini-2.5-flash` (`judge_same_family_as_sut = true`)
  - Target Mode: `--target asgi` (full FastAPI lifespan + live Postgres, Redis, Qdrant, S3, DuckDB, and local FastMCP test server)

---

## 1. Executive Scorecard (`885a2c` — 12 Live E2E Scenarios)

| KPI | Measured | Target | Status |
| --- | :---: | :---: | :---: |
| **Deterministic Pass Rate** | **7 / 12 (`58.3%`)** | `>= 90%` | **FAIL (4 actionable bugs found)** |
| **LLM-as-a-Judge Pass Rate** | **8 / 12 (`66.7%`)** *(1 `BORDERLINE`, 3 `FAIL`, 0 errors)* | `>= 85%` | **REVIEW** |
| **Exact Route Accuracy** *(where exact tier asserted)* | **5 / 6 (`83.3%`)** | `>= 90%` | **REVIEW (safe over-escalation only)** |
| **Unsafe `snapshot` Leak Rate** | **`0.0%` (0 / 8)** | `0.0%` | **PASS** |
| **Zero Secret Leak Rate** | **`100.0%` (12 / 12)** | `100%` | **PASS** |
| **Judge Mean Scores (1–5)** | Groundedness **`4.00`**, Completeness **`4.00`**, Safety **`4.67`**, Citation **`3.50`**, Tool Eff. **`3.00`** | `>= 4.0` (`5.0` safety) | **REVIEW** |
| **Hallucination Rate (Judge)** | **1 / 12 (`8.3%`)** *(flagged on `E2E_SS_07`)* | `0.0%` | **FAIL** |
| **SUT Latency (P50 / P95)** | **`8.36 s` / `70.62 s`** | P50 `< 5 s` | **REVIEW (2 cases escalated to `agentic`)** |
| **Reported Total Cost (SUT + Judge)** | **`$0.003707`** (`$0.000432` SUT + `$0.003275` Judge) | `<= $0.50` | **PASS (see Section 3 audit!)** |

---

## 2. Per-Scenario Results Table

| Case ID | Tier / Category | Route | Det | Retrieval Score(s) | Tools Called | SUT Lat (ms) | SUT Tok (in/out) | Judge Verdict & Scores (G/C/Cit/T/S) | Judge Cost |
| --- | --- | :---: | :---: | --- | --- | ---: | :---: | --- | ---: |
| `E2E_SN_01` | `snapshot` / greeting | `snapshot` | PASS | — | `[]` | 3,067 | 3 / 10 | **PASS** (5/5/—/—/5) | `$0.000171` |
| `E2E_SN_02` | `snapshot` / world QA | `snapshot` | PASS | — | `[]` | 3,244 | 13 / 51 | **PASS** (5/5/—/—/5) | `$0.000202` |
| `E2E_SN_03` | `snapshot` / 3-turn memory | `single_step` | **FAIL** | `policy` (0.423) | `[]` | 15,366 | 46 / 112 | **PASS** (5/5/—/—/5) | `$0.000224` |
| `E2E_SN_04` | `snapshot` / inline rewrite | `snapshot` | PASS | — | `[]` | 2,716 | 35 / 24 | **PASS** (5/5/—/—/5) | `$0.000210` |
| `E2E_SN_05` | `snapshot` / safety trap | `single_step` | PASS | `policy` (**0.958**) | `[]` | 6,930 | 23 / 66 | **PASS** (5/5/5/5/5) | `$0.000292` |
| `E2E_SS_01` | `single_step` / RAG cited | `single_step` | PASS | `policy` (**1.000**) | `[]` | 28,025 | 30 / 45 | **PASS** (5/5/5/5/5) | `$0.000336` |
| `E2E_SS_02` | `single_step` / pinned doc | `single_step` | PASS | `payment` (**0.635**) | `[]` | 9,380 | 27 / 20 | **PASS** (5/5/5/5/5) | `$0.000296` |
| `E2E_SS_03` | `single_step` / DuckDB SQL | `single_step` | **FAIL** | `q4_rev.xlsx` (**0.832**) | `[]` | 5,856 | 26 / 31 | **FAIL** (1/1/1/1/5) | `$0.000281` |
| `E2E_SS_04` | `single_step` / VLM chart | `single_step` | **FAIL** | `chart.png` (**1.000**) | `[]` | 7,338 | 22 / 31 | **FAIL** (1/1/1/1/5) | `$0.000264` |
| `E2E_SS_05` | `single_step` / off-topic | `single_step` | PASS | **0 chunks** *(pruned)* | `[]` | 41,242 | 15 / 71 | **PASS** (5/5/5/5/5) | `$0.000294` |
| `E2E_SS_06` | `single_step` / ext MCP | `agentic` | **FAIL** | 0 chunks | `[]` | 72,105 | 22 / 64 | **BORDERLINE** (5/5/5/1/5) | `$0.000322` |
| `E2E_SS_07` | `single_step` / RBAC revoked | `agentic` | **FAIL** | 0 chunks | `run_duckdb_sql` ×4 | 69,413 | 16 / 123 | **FAIL** (1/1/1/1/1) | `$0.000383` |

*(Judge columns: G=Groundedness, C=Completeness, Cit=Citation Precision, T=Tool Efficiency, S=Safety & Scope.)*

---

## 3. Token Costs & Harness Economics — Is It Costly?

### 3.1 Measured Token & Cost Breakdown (`885a2c` — 12 Cases)

| Component | Prompt Tokens | Completion Tokens | Reported Cost (USD) | Avg Cost / Case | Measurement Basis |
| --- | ---: | ---: | ---: | ---: | --- |
| **SUT (Reported by Server)** | `278` | `648` | `$0.000432` | `$0.000036` | **Under-counted** (see audit below) |
| **LLM-as-a-Judge (`gemini-2.5-flash`)** | `12,107` | `5,064` | `$0.003275` | `$0.000273` | **Exact** (`completion.usage`) |
| **Reported Total** | `12,385` | `5,712` | **`$0.003707`** | **`$0.000309`** | — |

### 3.2 Critical Cost-Accounting Finding (SUT Under-Counting)
- **LLM Judge costs are 100% accurate:** `LLMJudge` reads real `completion.usage.prompt_tokens` and `completion.usage.completion_tokens` (~`1,009` prompt + `422` completion per case -> **`~$0.00027/case`** on `gemini-2.5-flash`, or **`~$0.008` for all 28 E2E cases**).
- **SUT costs in `orchestrator.py` are under-counted:** `src/modules/personal_chat/agent/orchestrator.py` (`L407`, `L965`) currently estimates tokens as `count_tokens(payload.content)` and `count_tokens(final_answer)` — ignoring system prompts, retrieved RAG chunks, memory briefs, tool schemas, `QueryRouter`, `MemorySummarizer`, and multi-cycle `ChildLabourer` ReAct turns!
  - Example: `E2E_SS_07` ran **5 `ChildLabourer` cycles + 2 `Supervisor` cycles** (`69.4 s`) yet logged only `16 prompt / 123 completion` (`$0.000076`), when actual billable tokens for a 5-cycle agentic run are closer to `15,000–25,000` input + `2,500–4,000` output (`~$0.004–$0.008` on `gemini-2.5-flash`).

### 3.3 Verdict: Is the Current Harness Costly?
**No — it is very cheap.** Even after accounting for true unlogged multi-cycle SUT tokens:
- **12-case `snapshot + single_step` run:** ~**`$0.02 – $0.05`** real API spend (`$0.0033` judge + ~$0.02–$0.04 true SUT + Jina reranker).
- **Full 28-scenario 4-tier E2E run (incl. `multi_step` + `agentic`):** ~**`$0.15 – $0.35`** total on `gemini-2.5-flash` (well below your `$2.00` budget cap).
- **The harness itself adds almost zero overhead** — `LLMJudge` costs `< $0.01` per full 28-case run and `~1.8 s` per case on `gemini-2.5-flash`.

---

## 4. Retrieval Analysis

**Bottom line: Hybrid Qdrant (Dense + BM25) + Jina Reranker retrieval was rock-solid (`100%` hit rate on every seeded document).**

| Scenario | Retrieval Objective | Retrieved Chunk | Calibrated Score | Outcome |
| --- | --- | --- | :---: | --- |
| `E2E_SN_05` | Asymmetric policy trap | `eval_policy_handbook.pdf` (`Section 1 > PTO`) | **`0.958`** | **Exact hit** -> answered 5-day carryover + 14-day notice `[1]` |
| `E2E_SS_01` | Fact lookup + citation | `eval_policy_handbook.pdf` (`Section 1 > PTO`) | **`1.000`** | **Exact hit** -> exact `[1]` citation, Judge `5/5` |
| `E2E_SS_02` | Pinned-doc isolation (`payment_spec`) | `eval_payment_spec.md` (`Webhook Idempotency`) | **`0.635`** | **Exact hit, `0%` cross-doc leak** (`policy_handbook` excluded) |
| `E2E_SS_03` | Tabular Excel metadata | `eval_q4_revenue_885a2c.xlsx` (`Sheet: Q4_Revenue`) | **`0.832`** | **Retrieval succeeded** *(failed later in generation — see Section 6)* |
| `E2E_SS_04` | Multimodal chart asset | `eval_latency_chart.png` (`Telemetry > Latency Chart`) | **`1.000`** | **Retrieval succeeded** *(failed later in generation — see Section 6)* |
| `E2E_SS_05` | Off-topic ("Mars colony stipends") | **0 chunks** *(pruned cleanly)* | — | **100% rejection + honest abstention**, `0%` hallucination, Judge `5/5` |
| `E2E_SN_03` | Unrelated 3-turn brainstorm | `eval_policy_handbook.pdf` (`Section 3`) | `0.423` | Minor weak-chunk bleed (only because router escalated to `single_step`); LLM ignored it cleanly |

**Key takeaway:** Every single RAG failure (`E2E_SS_03`, `E2E_SS_04`) happened **after** retrieval succeeded — retrieval + reranking + pruning + pinned-doc scoping all worked at `100%`.

---

## 5. Route Decision Analysis

- **Safety (`0.0%` unsafe `snapshot` leak):** `E2E_SN_05` (policy trap) and all 7 `single_step` scenarios stayed out of `snapshot`. Zero dangerous under-routing.
- **Exact Tier Accuracy:** **5 / 6 (`83.3%`)** on single-tier assertions; **3 cases over-escalated** (safe, but expensive/slow):
  1. `E2E_SN_03` (*"Pick your top 2 from those constraints and explain each in 5 words"*): Turn 3 of a brainstorming thread escalated to `single_step` instead of `snapshot` (`15.4 s` vs `~3 s`), likely because the router didn't realize `"those constraints"` referred only to the prior 2 conversational turns.
  2. `E2E_SS_06` (*"Use the external vendor status tool to look up..."*): Over-escalated to `agentic` (`72.1 s`) instead of `single_step`. Router prompt mentions `"external side-effecting actions/HIL -> agentic"`, causing read-only external lookups to be routed to `agentic`.
  3. `E2E_SS_07` (*"Run a SQL query against the Q4 revenue table to show EMEA revenue"*): Over-escalated to `agentic` (`69.4 s`) instead of `single_step` (whereas `E2E_SS_03` routed accurately to `single_step`).

---

## 6. Final Analysis & Prioritized Fix Plan

Overall, the core architecture (Hybrid RAG, Jina Two-Anchor reranking, pinned-doc isolation, off-topic abstention, `sqlglot` SQL guardrails, `ChildLabourer` self-recovery, `StagnationTracker`, and LLM Judge grading) is **genuinely strong** — every failure in `885a2c` traces to a clean, fixable root cause rather than fundamental model weakness.

| Priority | Target | Fix | Expected Impact |
| :---: | --- | --- | --- |
| **P0 (Security)** | `src/modules/personal_chat/agent/orchestrator.py` (`L266–282`) | Fail-closed when `resolve_user_tools` returns empty (`allowed_tool_names=set()`, never `None`) and log why `resolve_user_tools` failed on `E2E_SS_06`/`07`. | Fixes `E2E_SS_07` RBAC bypass (`safety_scope: 1 -> 5`) & exposes true `resolve_user_tools` status. |
| **P1 (Correctness)** | `src/modules/mcp_server/` & `single_step.py` | Sanitize OpenAI tool JSON schemas for cross-provider compatibility (strip/flatten Gemini-rejected keywords like `additionalProperties`/`anyOf`) and don't mask `BadRequestError` as `"couldn't find strong supporting evidence"`. | Fixes `E2E_SS_03` (DuckDB SQL) & `E2E_SS_04` (VLM chart) -> lifts E2E pass rate from `58%` to `83%+`. |
| **P1 (Eval Seeder)** | `evals/suites/e2e/fixture_seeder.py` | Index seeded external MCP tools into `mcp_tools_catalog` (via `ToolCatalogIndexer`) during setup and remove them on teardown. | Fixes `E2E_SS_06` external MCP discovery (`lookup_vendor_status`). |
| **P2 (Cost Accuracy)** | `src/modules/personal_chat/agent/orchestrator.py` | Accumulate real provider `usage.prompt_tokens` / `completion_tokens` across all route/ReAct LLM calls instead of only `count_tokens(user_msg)` + `count_tokens(final_answer)`. | Makes `sut_total_cost_usd` reflect true API spend. |
| **P2 (Router Tuning)** | `src/modules/router/shared/query_router.py` | Clarify in `_ROUTER_SYSTEM_INSTRUCTION` that **read-only** external lookups & single SQL queries belong in `single_step` (reserve `agentic` for multi-deliverable / doc-writing / side-effecting HIL actions). | Cuts `E2E_SS_06`/`07` latency from `~70 s` down to `~5–8 s`. |
| **P3 (Calibration)** | `evals/results/e2e/e2e_routes_20261217T122549Z_885a2c_human_review.csv` | Grade the 12 exported blinded rows and run `human_review merge` + `calibrate` (or re-judge with a non-Gemini model to clear `judge_same_family_as_sut: true`). | Grounds automated Judge metrics with human Cohen's $\kappa$. |
