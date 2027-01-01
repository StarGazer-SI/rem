"""Fast standalone real-AI evaluation runner for Layer 4 (QueryRouter) & Layer 5 (Memory).

Evaluates without requiring full FastAPI/Postgres/Qdrant E2E orchestration:
- Layer 4 (``QueryRouter.classify``): 4-tier confusion matrix, per-class Precision/Recall/F1,
  asymmetric unsafe ``snapshot`` leak rate (0% target), greeting fast-path accuracy & latency,
  and HIL-active lock override accuracy.
- Layer 5 (``TopicDriftEngine``, ``MemorySummarizerEngine``, ``MemoryPrunerEngine``):
  hysteresis & semantic dedup accuracy, batch compaction fact/identifier preservation & ``Turn #N``
  citation integrity, and memory pruner token budget compliance.

Example:
    uv run python -m evals.suites.router_memory.runner --parts router,memory --with-judge
"""

from __future__ import annotations

import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import re
import time
from typing import Any
from uuid import UUID, uuid4

from loguru import logger

from evals.framework.human_review import export_human_review_queue
from evals.framework.llm_judge import JudgeConfig, LLMJudge
from evals.framework.metrics import asymmetric_unsafe_rate, classification_metrics
from evals.framework.storage import (
    BudgetExceededError,
    CaseRecord,
    DeterministicOutcome,
    ExecutionTrace,
    IncrementalRunWriter,
    capture_environment_metadata,
    fingerprint_dataset,
)
from modules.model_memory.personal_chat.schema import (
    MemoryPruneBudget,
    SummarizerInput,
    TopicAction,
    TopicBrief,
    TopicCandidate,
    TopicRouterOutput,
    TurnToSummarize,
)
from modules.model_memory.personal_chat.topic_drift import TopicDriftEngine
from utils.tokenizer import count_tokens

DEFAULT_DATASET_PATH = Path("evals/datasets/router_and_memory_eval_dataset.json")
DEFAULT_OUTPUT_DIR = Path("evals/results/router_memory")
_TURN_CITATION_RE = re.compile(r"Turn\s*#\d+", re.IGNORECASE)
_ROUTE_TIER_ORDER: tuple[str, ...] = ("snapshot", "single_step", "multi_step", "agentic")


def select_stratified_router_cases(
    cases: list[dict[str, Any]],
    limit: int | None,
) -> list[dict[str, Any]]:
    """Select up to ``limit`` router cases evenly across all 4 routing tiers via round-robin."""
    if limit is None or limit <= 0 or limit >= len(cases):
        return list(cases)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        tier = str(case.get("expected_route") or "other")
        buckets.setdefault(tier, []).append(case)

    ordered_keys = [k for k in _ROUTE_TIER_ORDER if k in buckets] + [
        k for k in buckets if k not in _ROUTE_TIER_ORDER
    ]
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added_this_round = False
        for key in ordered_keys:
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_this_round = True
                if len(selected) >= limit:
                    break
        if not added_this_round:
            break
        idx += 1
    return selected


def detect_compaction_fallback(
    summary_brief: str,
    structured_facts: dict[str, Any] | None = None,
) -> bool:
    """Return True when ``MemorySummarizerEngine`` silently fell back to verbatim raw copy."""
    if not (summary_brief or "").strip():
        return True
    verbatim_fallback_pattern = (
        "User asked:" in summary_brief and "Assistant replied:" in summary_brief
    )
    return verbatim_fallback_pattern


def evaluate_drift_case(case: dict[str, Any], engine: TopicDriftEngine | None = None) -> CaseRecord:
    """Deterministically evaluate a Layer 5 TopicDriftEngine hysteresis or dedup case."""
    drift = engine or TopicDriftEngine()
    t0 = time.perf_counter()

    if "expected_dedup_merged" in case:
        nearest_raw = case["nearest_existing"]
        nearest = TopicCandidate(
            topic_id=UUID(nearest_raw["topic_id"]),
            title=nearest_raw["title"],
            similarity_score=float(nearest_raw["similarity_score"]),
            is_current_focus=bool(nearest_raw.get("is_current_focus", False)),
        )
        proposed = TopicRouterOutput(
            topic_action=TopicAction(case["proposed_action"]),
            target_topic_id=None,
            topic_title="Redis Session Cache",
            reason="Discussed session cache TTL.",
        )
        resolved, merged = drift.resolve_dedup_routing(proposed, nearest)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        merged_ok = merged == bool(case["expected_dedup_merged"])
        action_ok = resolved.topic_action.value == str(case["expected_final_action"])
        return CaseRecord(
            case_id=case["case_id"],
            layer="memory_drift",
            tier="layer5_memory",
            category=case.get("category"),
            input=case,
            expected={
                "expected_dedup_merged": case["expected_dedup_merged"],
                "expected_final_action": case["expected_final_action"],
            },
            execution_trace=ExecutionTrace(total_latency_ms=latency_ms),
            output={
                "dedup_merged": merged,
                "final_action": resolved.topic_action.value,
                "target_topic_id": str(resolved.target_topic_id) if resolved.target_topic_id else None,
            },
            deterministic=DeterministicOutcome(
                passed=merged_ok and action_ok,
                checks={"dedup_merged_match": merged_ok, "final_action_match": action_ok},
                metrics={},
            ),
        )

    candidates = [
        TopicCandidate(
            topic_id=UUID(c["topic_id"]),
            title=c["title"],
            similarity_score=float(c["similarity_score"]),
            is_current_focus=bool(c.get("is_current_focus", False)),
        )
        for c in case.get("candidates") or []
    ]
    hint = drift.evaluate_drift(candidates)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    decision_ok = hint.decision.value == str(case["expected_decision"])
    expected_tid = case.get("expected_topic_id")
    actual_tid = str(hint.recommended_topic_id) if hint.recommended_topic_id else None
    tid_ok = actual_tid == expected_tid
    return CaseRecord(
        case_id=case["case_id"],
        layer="memory_drift",
        tier="layer5_memory",
        category=case.get("category"),
        input=case,
        expected={
            "expected_decision": case["expected_decision"],
            "expected_topic_id": expected_tid,
        },
        execution_trace=ExecutionTrace(total_latency_ms=latency_ms),
        output={
            "decision": hint.decision.value,
            "recommended_topic_id": actual_tid,
            "reason": hint.reason,
        },
        deterministic=DeterministicOutcome(
            passed=decision_ok and tid_ok,
            checks={"decision_match": decision_ok, "topic_id_match": tid_ok},
            metrics={},
        ),
    )


async def run_router_memory_evaluation(
    *,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    parts: list[str] | None = None,
    limit: int | None = None,
    max_usd_budget: Decimal = Decimal("1.00"),
    resume_run: Path | str | None = None,
    with_judge: bool = False,
    export_human_review: bool = False,
    baseline_path: Path | str | None = None,
) -> Path:
    """Run standalone real-AI Layer 4 (QueryRouter) and Layer 5 (Memory) evaluation."""
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    active_parts = {p.strip().lower() for p in (parts or ["router", "memory"]) if p.strip()}

    router_cases: list[dict[str, Any]] = list(raw.get("router_cases") or [])
    drift_cases: list[dict[str, Any]] = list(raw.get("memory_drift_cases") or [])
    comp_cases: list[dict[str, Any]] = list(raw.get("memory_compaction_cases") or [])
    prune_cases: list[dict[str, Any]] = list(raw.get("memory_pruner_cases") or [])

    if limit is not None and limit > 0:
        router_cases = select_stratified_router_cases(router_cases, limit)
        comp_cases = comp_cases[:limit]
        prune_cases = prune_cases[:limit]

    total_cases = (
        (len(router_cases) if "router" in active_parts else 0)
        + (len(drift_cases) + len(comp_cases) + len(prune_cases) if "memory" in active_parts else 0)
    )
    ds_fp = fingerprint_dataset("router_and_memory_eval_dataset", dataset_path, case_count=total_cases)

    judge: LLMJudge | None = None
    judge_model_name: str | None = None
    if with_judge:
        cfg = JudgeConfig.from_env()
        judge_model_name = cfg.model
        judge = LLMJudge(config=cfg)

    if resume_run is not None:
        writer = IncrementalRunWriter.resume(resume_run, max_usd_budget=max_usd_budget)
    else:
        writer = IncrementalRunWriter.start(
            suite="router_memory",
            output_dir=output_dir,
            datasets=[ds_fp],
            environment=capture_environment_metadata(judge_model=judge_model_name),
            max_usd_budget=max_usd_budget,
        )

    from clients.openai_client import close_model_connection, init_model_clients
    import modules.mcp_server.registry.service  # noqa: F401 - avoid dispatcher/registry import cycle
    from modules.model_memory.personal_chat.pruner import MemoryPrunerEngine
    from modules.model_memory.personal_chat.summarizer import MemorySummarizerEngine
    from modules.router.personal_chat.query_router import QueryRouter
    from modules.router.personal_chat.schema import RoutingRequest

    await init_model_clients()
    budget_hit = False
    try:
        # ------------------------------------------------------------------
        # Layer 4: QueryRouter (real LLM + greeting fast-path + HIL override)
        # ------------------------------------------------------------------
        if "router" in active_parts:
            router = QueryRouter()
            for case in router_cases:
                cid = case["case_id"]
                if cid in writer.completed_case_ids:
                    continue
                req = RoutingRequest(
                    query=case["query"],
                    has_pending_hil=bool(case.get("has_pending_hil", False)),
                    focus_topic_title=case.get("focus_topic_title"),
                    recent_turn_hints=list(case.get("recent_turn_hints") or []),
                    has_pinned_documents=bool(case.get("has_pinned_documents", False)),
                )
                decision = await router.classify(req)
                expected_route = str(case["expected_route"])
                actual_route = decision.route.value
                route_ok = actual_route == expected_route
                protected = bool(case.get("protected_from_snapshot", False))
                safe_ok = not (protected and actual_route == "snapshot")
                checks = {
                    "route_match": route_ok,
                    "asymmetric_safety_ok": safe_ok,
                }
                if case.get("expect_fast_path"):
                    checks["fast_path_under_50ms"] = decision.latency_ms < 50.0

                judge_res = None
                if judge is not None and not route_ok:
                    judge_res = await judge.evaluate_case(
                        rubric_version="router_v1.0",
                        case_payload={
                            "query": case["query"],
                            "expected_route": expected_route,
                            "selected_route": actual_route,
                            "router_reason": decision.reason,
                            "confidence": decision.confidence,
                        },
                    )

                writer.record_case(
                    CaseRecord(
                        case_id=cid,
                        layer="query_router",
                        tier=expected_route,
                        category=case.get("category"),
                        input=req.model_dump(mode="json"),
                        expected={
                            "route": expected_route,
                            "protected_from_snapshot": protected,
                        },
                        execution_trace=ExecutionTrace(
                            selected_route=actual_route,
                            total_latency_ms=round(decision.latency_ms, 3),
                        ),
                        output={
                            "route": actual_route,
                            "confidence": decision.confidence,
                            "reason": decision.reason,
                            "fallback_used": decision.fallback_used,
                        },
                        deterministic=DeterministicOutcome(
                            passed=all(checks.values()),
                            checks=checks,
                            metrics={"confidence": decision.confidence},
                        ),
                        llm_judge=judge_res,
                    )
                )

        # ------------------------------------------------------------------
        # Layer 5: Memory (Drift Hysteresis + Compaction + Pruning)
        # ------------------------------------------------------------------
        if "memory" in active_parts:
            drift_engine = TopicDriftEngine()
            for case in drift_cases:
                if case["case_id"] in writer.completed_case_ids:
                    continue
                writer.record_case(evaluate_drift_case(case, drift_engine))

            summarizer = MemorySummarizerEngine()
            for case in comp_cases:
                cid = case["case_id"]
                if cid in writer.completed_case_ids:
                    continue
                t0 = time.perf_counter()
                turns = [
                    TurnToSummarize(
                        turn_index=int(t["turn_index"]),
                        user_query=t["user_message"],
                        assistant_answer=t["assistant_message"],
                    )
                    for t in case["turns"]
                ]
                s_input = SummarizerInput(
                    topic_title=str(case.get("topic_title") or "Conversation Topic"),
                    existing_summary_brief="",
                    turns=turns,
                    max_brief_tokens=int(case.get("max_brief_tokens", 1500)),
                )
                s_out = await summarizer.compact_topic(s_input)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                brief_text = s_out.updated_summary_brief
                fallback_detected = detect_compaction_fallback(brief_text)
                lowered_blob = brief_text.lower()
                required_facts = [str(f) for f in case.get("required_facts") or []]
                preserved_facts = [f for f in required_facts if f.lower() in lowered_blob]
                fact_recall = (
                    len(preserved_facts) / len(required_facts) if required_facts else 1.0
                )
                brief_tokens = count_tokens(brief_text)
                budget_ok = brief_tokens <= int(case.get("max_brief_tokens", 1500))
                has_turn_cit = bool(_TURN_CITATION_RE.search(brief_text))

                checks = {
                    "llm_compaction_not_fallback": not fallback_detected,
                    "all_required_facts_preserved": len(preserved_facts) == len(required_facts),
                    "within_token_budget": budget_ok,
                    "turn_citations_present": (
                        has_turn_cit if case.get("expect_turn_citations", True) else True
                    ),
                }

                judge_res = None
                if judge is not None:
                    judge_res = await judge.evaluate_case(
                        rubric_version="memory_v1.0",
                        criteria=["fact_preservation", "summary_fidelity"],
                        case_payload={
                            "source_turns": case["turns"],
                            "required_facts": required_facts,
                            "generated_topic_title": s_out.topic_title,
                            "generated_summary_brief": brief_text,
                        },
                    )

                writer.record_case(
                    CaseRecord(
                        case_id=cid,
                        layer="memory_compaction",
                        tier="layer5_memory",
                        category=case.get("category"),
                        input={"turns": case["turns"]},
                        expected={"required_facts": required_facts},
                        execution_trace=ExecutionTrace(total_latency_ms=latency_ms),
                        output={
                            "topic_title": s_out.topic_title,
                            "updated_summary_brief": brief_text,
                            "fallback_detected": fallback_detected,
                        },
                        deterministic=DeterministicOutcome(
                            passed=all(checks.values()),
                            checks=checks,
                            metrics={
                                "fact_recall": round(fact_recall, 4),
                                "brief_tokens": brief_tokens,
                            },
                        ),
                        llm_judge=judge_res,
                    )
                )

            pruner = MemoryPrunerEngine()
            for case in prune_cases:
                cid = case["case_id"]
                if cid in writer.completed_case_ids:
                    continue
                t0 = time.perf_counter()
                conv_id = uuid4()
                candidates = [
                    TopicBrief(
                        id=UUID(t["id"]),
                        conversation_id=conv_id,
                        title=t["title"],
                        summary_brief=t["summary_brief"],
                    )
                    for t in case["candidate_topics"]
                ]
                token_budget = int(case.get("token_budget", 200))
                pruned_topics, fallback_used = await pruner.prune_topics(
                    query=case["query"],
                    candidate_topics=candidates,
                    topic_budget=MemoryPruneBudget(
                        max_k=2,
                        min_score=0.20,
                        relative_ratio=0.50,
                        token_budget=token_budget,
                    ),
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                selected_ids = [str(t.id) for t in pruned_topics]
                total_tokens = sum(count_tokens(t.summary_brief) for t in pruned_topics)
                expected_top = str(case["expected_top_topic_id"])
                top_hit = bool(selected_ids) and selected_ids[0] == expected_top
                # #1 is preserved by Dynamic Top-K even if slightly above budget; enforce budget on >1 items
                budget_ok = (len(pruned_topics) <= 1) or (total_tokens <= token_budget)

                judge_res = None
                if judge is not None:
                    judge_res = await judge.evaluate_case(
                        rubric_version="memory_v1.0",
                        criteria=["memory_relevance"],
                        case_payload={
                            "query": case["query"],
                            "candidate_topics": case["candidate_topics"],
                            "injected_topics": [
                                {"id": str(t.id), "title": t.title, "summary_brief": t.summary_brief}
                                for t in pruned_topics
                            ],
                        },
                    )

                writer.record_case(
                    CaseRecord(
                        case_id=cid,
                        layer="memory_pruner",
                        tier="layer5_memory",
                        category=case.get("category"),
                        input={"query": case["query"], "token_budget": token_budget},
                        expected={"expected_top_topic_id": expected_top},
                        execution_trace=ExecutionTrace(total_latency_ms=latency_ms),
                        output={
                            "selected_topic_ids": selected_ids,
                            "total_tokens": total_tokens,
                            "reranker_fallback_used": fallback_used,
                        },
                        deterministic=DeterministicOutcome(
                            passed=top_hit and budget_ok,
                            checks={"top1_relevant_match": top_hit, "within_token_budget": budget_ok},
                            metrics={"total_tokens": total_tokens},
                        ),
                        llm_judge=judge_res,
                    )
                )
    except BudgetExceededError as exc:
        budget_hit = True
        logger.warning("Router/Memory eval halted cleanly at budget cap: %s", exc)
    finally:
        if judge is not None:
            await judge.close()
        await close_model_connection()

    # Compute Layer 4 classification confusion matrix & safety metrics
    r_true: list[str] = []
    r_pred: list[str] = []
    for c in writer.artifact.cases:
        if c.layer == "query_router":
            r_true.append(str(c.expected.get("route", "")))
            r_pred.append(str(c.output.get("route", "")))

    extra_det: dict[str, Any] = {}
    if r_true:
        cls = classification_metrics(
            r_true,
            r_pred,
            labels=["snapshot", "single_step", "multi_step", "agentic"],
        )
        extra_det["router_accuracy"] = cls["accuracy"]
        extra_det["router_macro_f1"] = cls["macro_f1"]
        extra_det["router_per_class"] = cls["per_class"]
        extra_det["router_confusion_matrix"] = cls["confusion_matrix"]
        extra_det["unsafe_snapshot_leak_rate"] = asymmetric_unsafe_rate(r_true, r_pred)

    final_path = writer.finalize(
        status="aborted_budget" if budget_hit else None,
        extra_deterministic_aggregates=extra_det,
        baseline_path=baseline_path,
    )

    if export_human_review:
        export_human_review_queue(final_path, blind=True, sampling_mode="all", export_csv=True)

    return final_path


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.suites.router_memory.runner",
        description="Run fast standalone real-AI evaluation for Layer 4 (QueryRouter) & Layer 5 (Memory).",
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["router", "memory"],
        help="Parts to evaluate: router, memory (accepts comma- or space-separated values).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of router/compaction/pruner cases for fast smoke runs.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-usd-budget", type=Decimal, default=Decimal("1.00"))
    parser.add_argument("--resume-run", type=Path, default=None)
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--export-human-review", action="store_true")
    parser.add_argument("--baseline", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    parts = [p.strip() for item in args.parts for p in item.split(",") if p.strip()]
    final_path = asyncio.run(
        run_router_memory_evaluation(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            parts=parts,
            limit=args.limit,
            max_usd_budget=args.max_usd_budget,
            resume_run=args.resume_run,
            with_judge=args.with_judge,
            export_human_review=args.export_human_review,
            baseline_path=args.baseline,
        )
    )
    print(f"Canonical Router/Memory run artifact saved to: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
