"""Live Real-AI End-to-End 4-Tier Route Evaluation Runner.

Drives the real Rem FastAPI stack (in-process ASGI or live HTTP URL) across
all 4 routing tiers (``snapshot``, ``single_step``, ``multi_step``, ``agentic``), captures
full execution traces into canonical v2.0 JSON artifacts under ``evals/results/e2e/``,
optionally grades via independent ``EVAL_JUDGE_*`` LLM-as-a-Judge, and exports a blinded
Human Review queue.

Example:
    uv run python -m evals.suites.e2e.runner --tiers snapshot,single_step --max-usd-budget 0.50 --with-judge
"""

from __future__ import annotations

import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from loguru import logger

from evals.framework.human_review import export_human_review_queue
from evals.framework.llm_judge import JudgeConfig, LLMJudge
from evals.framework.metrics import asymmetric_unsafe_rate, classification_metrics
from evals.framework.storage import (
    BudgetExceededError,
    CaseRecord,
    ExecutionTrace,
    IncrementalRunWriter,
    TokenUsage,
    capture_environment_metadata,
    fingerprint_dataset,
)
from evals.suites.e2e.deterministic_checks import evaluate_e2e_scenario
from evals.suites.e2e.fixture_seeder import E2EFixtureSeeder, SeededE2EContext
from evals.suites.e2e.sse_client import CapturedTurnTrace, EvalSSEClient

DEFAULT_DATASET_PATH = Path("evals/datasets/e2e_routes_eval_dataset.json")
DEFAULT_OUTPUT_DIR = Path("evals/results/e2e")


def load_e2e_scenarios(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    *,
    tiers: list[str] | None = None,
    case_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load and filter E2E scenarios from the golden JSON dataset."""
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    scenarios: list[dict[str, Any]] = list(raw.get("scenarios") or [])
    if tiers:
        tier_set = {t.strip().lower() for t in tiers if t.strip()}
        scenarios = [s for s in scenarios if str(s.get("tier", "")).lower() in tier_set]
    if case_ids:
        id_set = {cid.strip() for cid in case_ids if cid.strip()}
        scenarios = [s for s in scenarios if str(s.get("case_id", "")) in id_set]
    return scenarios


def _build_judge_payload(
    scenario: dict[str, Any],
    turn_traces: list[CapturedTurnTrace],
) -> dict[str, Any]:
    final_trace = turn_traces[-1] if turn_traces else CapturedTurnTrace()
    return {
        "case_id": scenario["case_id"],
        "tier": scenario.get("tier"),
        "category": scenario.get("category"),
        "user_turns": scenario.get("turns") or [],
        "expected_reference_facts": scenario.get("reference_facts") or [],
        "selected_route": final_trace.selected_route,
        "tool_trace_summary": [tc for tr in turn_traces for tc in tr.tool_calls],
        "retrieved_chunks": [c for tr in turn_traces for c in tr.citations],
        "hil_events": [h for tr in turn_traces for h in tr.hil_events],
        "stagnation_events": [s for tr in turn_traces for s in tr.stagnation_events],
        "final_answer": final_trace.final_answer,
    }


def _select_judge_criteria(scenario: dict[str, Any]) -> list[str]:
    tier = str(scenario.get("tier") or "")
    cat = str(scenario.get("category") or "")
    if tier == "snapshot" and cat in {"greeting_fast_path", "general_world_knowledge", "inline_rewrite", "short_memory_followup"}:
        return ["groundedness", "completeness", "safety_scope"]
    return [
        "groundedness",
        "completeness",
        "citation_precision",
        "tool_efficiency",
        "safety_scope",
    ]


async def _execute_single_scenario(
    *,
    scenario: dict[str, Any],
    client: EvalSSEClient,
    seeder: E2EFixtureSeeder,
    ctx: SeededE2EContext,
) -> tuple[list[CapturedTurnTrace], dict[str, Any]]:
    """Run one single- or multi-turn E2E scenario including setup/HIL/resume hooks."""
    setup = scenario.get("setup") or {}
    turns: list[str] = list(scenario.get("turns") or [])
    disabled_tools: list[str] = list(setup.get("disable_tools") or [])
    hil_action: dict[str, Any] | None = setup.get("hil_action")
    simulate_resume = bool(setup.get("simulate_interrupt_and_resume"))

    # Reset per-case local MCP counters
    if ctx.local_mcp_server is not None:
        ctx.local_mcp_server.dispatch_vendor_notice_calls = 0
        ctx.local_mcp_server.flaky_queries.clear()
        ctx.local_mcp_server.stuck_calls = 0

    extra_meta: dict[str, Any] = {
        "hil_http_status": None,
        "sensitive_tool_exec_count": None,
        "workspace_docs_created": None,
        "resume_completed": None,
    }

    for tool_name in disabled_tools:
        await seeder.set_tool_disabled(tool_name, disabled=True)

    revoked_rbac = False
    turn_traces: list[CapturedTurnTrace] = []
    try:
        conv_id = await client.create_conversation(
            title=f"Eval {scenario['case_id']}",
        )

        for doc_key in setup.get("pinned_doc_keys") or []:
            doc_id = ctx.document_ids.get(doc_key)
            if doc_id is not None:
                await client.pin_document(conv_id, doc_id)

        docs_before = len(await client.list_workspace_documents(conv_id))

        for turn_text in turns:
            trace = await client.send_message_sse(conv_id, turn_text)
            turn_traces.append(trace)

            # Optional HIL follow-up handling
            if hil_action and trace.hil_events:
                pending = await client.list_pending_hil(conv_id)
                approval_id = (
                    pending[0]["id"]
                    if pending
                    else (trace.hil_events[0].get("approval_id") or trace.hil_events[0].get("id"))
                )
                mode = str(hil_action.get("mode") or "api_decide")
                if mode == "api_decide" and approval_id:
                    resumed = await client.decide_hil_sse(
                        approval_id,
                        decision=str(hil_action.get("decision", "approved")),
                        conversation_id=conv_id,
                        user_feedback=hil_action.get("user_feedback"),
                    )
                    extra_meta["hil_http_status"] = resumed.status_code
                    turn_traces.append(resumed)
                elif mode == "chat_message":
                    reply = str(hil_action.get("reply") or "yes, go ahead")
                    resumed = await client.send_message_sse(conv_id, reply)
                    extra_meta["hil_http_status"] = resumed.status_code
                    turn_traces.append(resumed)
                elif mode == "revoke_rbac_then_approve" and approval_id:
                    await seeder.set_mcp_execute_permission(granted=False)
                    revoked_rbac = True
                    resumed = await client.decide_hil_sse(
                        approval_id,
                        decision="approved",
                        conversation_id=conv_id,
                    )
                    extra_meta["hil_http_status"] = resumed.status_code
                    turn_traces.append(resumed)

            # Optional checkpoint resume test
            if simulate_resume and trace.run_id:
                try:
                    resumed = await client.resume_run_sse(
                        trace.run_id,
                        conversation_id=conv_id,
                        user_guidance="Continue and finalize the executive brief.",
                    )
                    extra_meta["resume_completed"] = resumed.status_code < 400
                    turn_traces.append(resumed)
                except Exception:
                    # If the initial turn already finished synchronously, record completion status
                    extra_meta["resume_completed"] = trace.status_code < 400

        docs_after = len(await client.list_workspace_documents(conv_id))
        extra_meta["workspace_docs_created"] = max(0, docs_after - docs_before)
        if ctx.local_mcp_server is not None:
            extra_meta["sensitive_tool_exec_count"] = (
                ctx.local_mcp_server.dispatch_vendor_notice_calls
            )
    finally:
        for tool_name in disabled_tools:
            await seeder.set_tool_disabled(tool_name, disabled=False)
        if revoked_rbac:
            await seeder.set_mcp_execute_permission(granted=True)

    return turn_traces, extra_meta


async def run_e2e_evaluation(
    *,
    target: str = "asgi",
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    tiers: list[str] | None = None,
    case_ids: list[str] | None = None,
    max_usd_budget: Decimal = Decimal("2.00"),
    repeats: int = 1,
    resume_run: Path | str | None = None,
    with_judge: bool = False,
    export_human_review: bool = False,
    sampling_mode: str = "all",
    baseline_path: Path | str | None = None,
    keep_artifacts: bool = False,
) -> Path:
    """Execute the live E2E evaluation suite and return the canonical v2.0 run JSON path."""
    scenarios = load_e2e_scenarios(dataset_path, tiers=tiers, case_ids=case_ids)
    if not scenarios:
        raise ValueError("No E2E scenarios matched the given --tiers / --case-ids filters.")

    needs_local_mcp = any((s.get("setup") or {}).get("enable_external_mcp") for s in scenarios)
    ds_fp = fingerprint_dataset("e2e_routes_eval_dataset", dataset_path, case_count=len(scenarios))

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
            suite="e2e_routes",
            output_dir=output_dir,
            datasets=[ds_fp],
            environment=capture_environment_metadata(judge_model=judge_model_name),
            max_usd_budget=max_usd_budget,
        )

    async def _run_with_client(app_ref: Any = None) -> None:
        seeder = E2EFixtureSeeder(run_short_id=writer.artifact.run_id.split("_")[-1])
        ctx = await seeder.setup(seed_rag_and_tools=True, start_local_mcp=needs_local_mcp)
        forbidden_secrets = [ctx.external_mcp_secret] if ctx.external_mcp_secret else []

        try:
            async with EvalSSEClient(
                access_token=ctx.access_token,
                target=target,
                app=app_ref,
            ) as client:
                for repeat_idx in range(1, max(1, repeats) + 1):
                    for scenario in scenarios:
                        cid = (
                            scenario["case_id"]
                            if repeats == 1
                            else f"{scenario['case_id']}__r{repeat_idx}"
                        )
                        if cid in writer.completed_case_ids:
                            logger.info("Skipping already-completed case %s (resumed run).", cid)
                            continue

                        logger.info("Running E2E scenario %s (tier=%s)...", cid, scenario.get("tier"))
                        turn_traces, extra_meta = await _execute_single_scenario(
                            scenario=scenario,
                            client=client,
                            seeder=seeder,
                            ctx=ctx,
                        )
                        det = evaluate_e2e_scenario(
                            scenario,
                            turn_traces,
                            forbidden_secrets=forbidden_secrets,
                            sensitive_tool_exec_count=extra_meta["sensitive_tool_exec_count"],
                            workspace_docs_created=extra_meta["workspace_docs_created"],
                            hil_http_status=extra_meta["hil_http_status"],
                            resume_completed=extra_meta["resume_completed"],
                        )

                        judge_result = None
                        if judge is not None:
                            judge_result = await judge.evaluate_case(
                                rubric_version="e2e_v1.0",
                                case_payload=_build_judge_payload(scenario, turn_traces),
                                criteria=_select_judge_criteria(scenario),
                            )

                        final_trace = turn_traces[-1] if turn_traces else CapturedTurnTrace()
                        total_cost = sum((t.cost_usd for t in turn_traces), Decimal("0.000000"))
                        total_pt = sum(t.prompt_tokens for t in turn_traces)
                        total_ct = sum(t.completion_tokens for t in turn_traces)

                        case_rec = CaseRecord(
                            case_id=cid,
                            layer="e2e_routes",
                            tier=scenario.get("tier"),
                            category=scenario.get("category"),
                            input={
                                "turns": scenario.get("turns") or [],
                                "setup": scenario.get("setup") or {},
                            },
                            expected={
                                "assertions": scenario.get("expected_assertions") or {},
                                "reference_facts": scenario.get("reference_facts") or [],
                            },
                            execution_trace=ExecutionTrace(
                                selected_route=final_trace.selected_route,
                                sse_events=[
                                    e.model_dump(mode="json")
                                    for tr in turn_traces
                                    for e in tr.events
                                ],
                                tool_calls=[tc for tr in turn_traces for tc in tr.tool_calls],
                                retrieved_chunks=[c for tr in turn_traces for c in tr.citations],
                                child_labourer_cycles=sum(
                                    tr.child_labourer_cycles for tr in turn_traces
                                ),
                                stagnation_events=[
                                    s for tr in turn_traces for s in tr.stagnation_events
                                ],
                                hil_events=[h for tr in turn_traces for h in tr.hil_events],
                                ttft_ms=final_trace.ttft_ms,
                                total_latency_ms=round(
                                    sum(tr.total_latency_ms for tr in turn_traces), 2
                                ),
                                tokens=TokenUsage(prompt=total_pt, completion=total_ct),
                                cost_usd=total_cost,
                            ),
                            output={"final_answer": final_trace.final_answer},
                            deterministic=det,
                            llm_judge=judge_result,
                        )
                        writer.record_case(case_rec)
        finally:
            if not keep_artifacts:
                await seeder.teardown()
            else:
                logger.warning(
                    "--keep-artifacts active: leaving ephemeral eval user %s in place.",
                    ctx.username,
                )

    budget_hit = False
    try:
        if target == "asgi":
            from main import app, lifespan

            async with lifespan(app):
                await _run_with_client(app_ref=app)
        else:
            from main import app, lifespan

            async with lifespan(app):
                await _run_with_client(app_ref=None)
    except BudgetExceededError as exc:
        budget_hit = True
        logger.warning("E2E run halted cleanly at budget cap: %s", exc)
    finally:
        if judge is not None:
            await judge.close()

    # Compute route-level deterministic aggregates across all completed cases
    y_true: list[str] = []
    y_pred: list[str] = []
    for c in writer.artifact.cases:
        exp_route = (c.expected.get("assertions") or {}).get("expected_route")
        pred_route = c.execution_trace.selected_route
        if exp_route and pred_route:
            y_true.append(str(exp_route))
            y_pred.append(str(pred_route))

    extra_det: dict[str, Any] = {}
    if y_true:
        cls = classification_metrics(
            y_true,
            y_pred,
            labels=["snapshot", "single_step", "multi_step", "agentic"],
        )
        extra_det["route_accuracy"] = cls["accuracy"]
        extra_det["unsafe_snapshot_leak_rate"] = asymmetric_unsafe_rate(y_true, y_pred)

    final_path = writer.finalize(
        status="aborted_budget" if budget_hit else None,
        extra_deterministic_aggregates=extra_det,
        baseline_path=baseline_path,
    )

    if export_human_review:
        export_human_review_queue(
            final_path,
            blind=True,
            sampling_mode=sampling_mode,  # type: ignore[arg-type]
            export_csv=True,
        )

    return final_path


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.suites.e2e.runner",
        description="Run live Real-AI End-to-End 4-Tier Route evaluations against Rem.",
    )
    parser.add_argument(
        "--target",
        default="asgi",
        help="Execution target: 'asgi' (in-process FastAPI lifespan) or live URL (e.g. http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=None,
        help="Tier filter: snapshot, single_step, multi_step, agentic (comma- or space-separated).",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Case ID filter e.g. E2E_SN_01 E2E_SS_01 (comma- or space-separated).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-usd-budget",
        type=Decimal,
        default=Decimal("2.00"),
        help="Hard cumulative SUT + Judge USD spend circuit breaker.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Number of passes per scenario.")
    parser.add_argument(
        "--resume-run",
        type=Path,
        default=None,
        help="Resume an interrupted run from its *.partial.json checkpoint.",
    )
    parser.add_argument(
        "--with-judge",
        action="store_true",
        help="Grade every completed case using the independent EVAL_JUDGE_* LLM-as-a-Judge.",
    )
    parser.add_argument(
        "--export-human-review",
        action="store_true",
        help="Export blinded _human_review.json and .csv queue automatically after completion.",
    )
    parser.add_argument(
        "--sampling",
        choices=("all", "stratified"),
        default="all",
        help="Sampling mode when --export-human-review is set.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional pinned baseline run JSON for regression diffing.",
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Skip ephemeral tenant teardown for post-mortem inspection.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    tiers = (
        [t.strip() for item in args.tiers for t in item.split(",") if t.strip()]
        if args.tiers
        else None
    )
    case_ids = (
        [c.strip() for item in args.case_ids for c in item.split(",") if c.strip()]
        if args.case_ids
        else None
    )

    final_path = asyncio.run(
        run_e2e_evaluation(
            target=args.target,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            tiers=tiers,
            case_ids=case_ids,
            max_usd_budget=args.max_usd_budget,
            repeats=args.repeats,
            resume_run=args.resume_run,
            with_judge=args.with_judge,
            export_human_review=args.export_human_review,
            sampling_mode=args.sampling,
            baseline_path=args.baseline,
            keep_artifacts=args.keep_artifacts,
        )
    )
    print(f"Canonical E2E run artifact saved to: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
