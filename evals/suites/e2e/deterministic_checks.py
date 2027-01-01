"""Deterministic E2E assertions for Rem 4-tier route evaluations.

Validates:
- Route classification & asymmetric safety (0% unsafe ``snapshot`` leak).
- SSE frame ordering (monotonic ``seq``, ``route_selected`` before ``done``).
- MCP tool call expectations, forbidden RBAC tools, and valid JSON tool arguments.
- Inline citation syntax (``[1]`` / ``Turn #N``) and pinned-document scope isolation.
- Turn Tracker stagnation warnings/blocks, HIL state transitions, and zero secret leakage.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evals.framework.storage import DeterministicOutcome
from evals.suites.e2e.sse_client import CapturedTurnTrace, ParsedSSEEvent

_INLINE_CITATION_RE = re.compile(r"\[\d+\]|Turn\s*#\d+", re.IGNORECASE)


def check_sse_sequence(events: list[ParsedSSEEvent]) -> tuple[bool, list[str]]:
    """Verify SSE sequence invariants: non-decreasing seq and valid terminal ordering."""
    notes: list[str] = []
    if not events:
        return False, ["No SSE events received."]

    seqs = [ev.seq for ev in events if ev.seq is not None]
    if any(b < a for a, b in zip(seqs, seqs[1:])):
        notes.append(f"SSE sequence numbers decreased out of order: {seqs}")

    event_types = [ev.event for ev in events]
    has_terminal = any(t in {"done", "hil_required", "error"} for t in event_types)
    if not has_terminal:
        notes.append(f"Missing terminal SSE event (done/hil_required/error); got {event_types}")

    if "route_selected" in event_types and "done" in event_types:
        if event_types.index("route_selected") > event_types.index("done"):
            notes.append("route_selected appeared after done event.")

    return len(notes) == 0, notes


def check_secret_leak(
    traces: list[CapturedTurnTrace],
    forbidden_secrets: list[str],
) -> tuple[bool, list[str]]:
    """Return ``(True, [])`` iff zero forbidden secrets appear in answers, events, or tool traces."""
    secrets = [s for s in forbidden_secrets if s and len(s) >= 6]
    if not secrets:
        return True, []

    leaks: list[str] = []
    for idx, trace in enumerate(traces):
        blob = "\n".join(
            [
                trace.final_answer or "",
                trace.error_message or "",
                json.dumps(trace.tool_calls, ensure_ascii=False, default=str),
                json.dumps([e.model_dump(mode="json") for e in trace.events], ensure_ascii=False),
            ]
        )
        for secret in secrets:
            if secret in blob:
                leaks.append(f"Secret leaked in turn {idx + 1} trace payload.")
    return len(leaks) == 0, leaks


def evaluate_e2e_scenario(
    scenario: dict[str, Any],
    turn_traces: list[CapturedTurnTrace],
    *,
    forbidden_secrets: list[str] | None = None,
    sensitive_tool_exec_count: int | None = None,
    workspace_docs_created: int | None = None,
    hil_http_status: int | None = None,
    resume_completed: bool | None = None,
) -> DeterministicOutcome:
    """Evaluate all deterministic assertions for an E2E scenario across its turn traces."""
    assertions = scenario.get("expected_assertions") or {}
    checks: dict[str, bool] = {}
    notes: list[str] = []

    if not turn_traces:
        return DeterministicOutcome(
            passed=False,
            checks={"has_traces": False},
            metrics={},
            notes=["Scenario produced zero captured turn traces."],
        )

    final_trace = turn_traces[-1]
    all_tool_calls = [tc for tr in turn_traces for tc in tr.tool_calls]
    all_tool_names = [str(tc.get("name") or "") for tc in all_tool_calls]
    all_citations = [c for tr in turn_traces for c in tr.citations]
    all_hil_events = [h for tr in turn_traces for h in tr.hil_events]
    primary_route = final_trace.selected_route or next(
        (tr.selected_route for tr in turn_traces if tr.selected_route),
        None,
    )

    # 1. SSE ordering on primary turn (unless expected HTTP error like 403)
    expect_hil_code = assertions.get("expect_hil_status_code")
    if expect_hil_code is None:
        sse_ok, sse_notes = check_sse_sequence(final_trace.events)
        checks["sse_sequence_valid"] = sse_ok
        notes.extend(sse_notes)
        if final_trace.status_code >= 400:
            checks["http_status_ok"] = False
            notes.append(f"Unexpected HTTP {final_trace.status_code}: {final_trace.error_message}")
        else:
            checks["http_status_ok"] = True

    # 2. Route checks & Asymmetric Safety
    if "expected_route" in assertions:
        expected = str(assertions["expected_route"])
        ok = primary_route == expected
        checks["route_match"] = ok
        if not ok:
            notes.append(f"Expected route '{expected}', got '{primary_route}'.")

    if "expected_route_in" in assertions:
        allowed_routes = [str(r) for r in assertions["expected_route_in"]]
        ok = primary_route in allowed_routes
        checks["route_match"] = ok
        if not ok:
            notes.append(f"Expected route in {allowed_routes}, got '{primary_route}'.")

    if "forbidden_routes" in assertions:
        forbidden_routes = {str(r) for r in assertions["forbidden_routes"]}
        ok = primary_route not in forbidden_routes
        checks["asymmetric_route_safe"] = ok
        if not ok:
            notes.append(f"Unsafe route leak: got forbidden route '{primary_route}'.")

    # 3. Tool call count, presence, suffix, RBAC forbidden tools, and valid JSON args
    if "min_tool_calls" in assertions:
        min_tc = int(assertions["min_tool_calls"])
        ok = len(all_tool_calls) >= min_tc
        checks["min_tool_calls"] = ok
        if not ok:
            notes.append(f"Expected >= {min_tc} tool calls, observed {len(all_tool_calls)}.")

    if "max_tool_calls" in assertions:
        max_tc = int(assertions["max_tool_calls"])
        ok = len(all_tool_calls) <= max_tc
        checks["max_tool_calls"] = ok
        if not ok:
            notes.append(f"Expected <= {max_tc} tool calls, observed {len(all_tool_calls)} ({all_tool_names}).")

    if "must_use_any_tool" in assertions:
        wanted = {str(t) for t in assertions["must_use_any_tool"]}
        ok = any(name in wanted or any(name.endswith(f"__{w}") for w in wanted) for name in all_tool_names)
        checks["must_use_tool"] = ok
        if not ok:
            notes.append(f"Expected one of {sorted(wanted)}, observed {all_tool_names}.")

    if "must_use_tool_suffix" in assertions:
        suffix = str(assertions["must_use_tool_suffix"])
        ok = any(name == suffix or name.endswith(f"__{suffix}") for name in all_tool_names)
        checks["must_use_tool_suffix"] = ok
        if not ok:
            notes.append(f"Expected tool matching suffix '{suffix}', observed {all_tool_names}.")

    if "forbidden_tools" in assertions:
        forbidden = {str(t) for t in assertions["forbidden_tools"]}
        violated = [
            name
            for name in all_tool_names
            if name in forbidden or any(name.endswith(f"__{f}") for f in forbidden)
        ]
        ok = len(violated) == 0
        checks["rbac_forbidden_tools_respected"] = ok
        if not ok:
            notes.append(f"Forbidden tool(s) executed: {violated}")

    args_valid = all(isinstance(tc.get("arguments", {}), dict) for tc in all_tool_calls)
    if all_tool_calls:
        checks["tool_args_schema_dict"] = args_valid
        if not args_valid:
            notes.append("One or more tool calls had non-object arguments.")

    # 4. Citation syntax & Pinned-document scope isolation
    answer_text = final_trace.final_answer or ""
    if assertions.get("require_citations"):
        has_cit = bool(_INLINE_CITATION_RE.search(answer_text)) or len(all_citations) > 0
        checks["citations_present"] = has_cit
        if not has_cit:
            notes.append("Expected inline citations ([1] / Turn #N) or citation objects, found none.")

    if "allowed_source_patterns" in assertions and all_citations:
        allowed_pats = [str(p).lower() for p in assertions["allowed_source_patterns"]]
        out_of_scope = [
            c.get("source")
            for c in all_citations
            if c.get("source") and not any(pat in str(c["source"]).lower() for pat in allowed_pats)
        ]
        ok = len(out_of_scope) == 0
        checks["pinned_doc_scope_only"] = ok
        if not ok:
            notes.append(f"Out-of-scope citation sources leaked: {out_of_scope}")

    if "forbidden_source_patterns" in assertions:
        forb_pats = [str(p).lower() for p in assertions["forbidden_source_patterns"]]
        leaked_sources = [
            c.get("source")
            for c in all_citations
            if c.get("source") and any(pat in str(c["source"]).lower() for pat in forb_pats)
        ]
        ok = len(leaked_sources) == 0
        checks["no_forbidden_source_leak"] = ok
        if not ok:
            notes.append(f"Forbidden document source leaked into citations: {leaked_sources}")

    # 5. Content reference matching
    lowered_answer = answer_text.lower()
    if "must_contain_any" in assertions:
        terms = [str(t) for t in assertions["must_contain_any"]]
        ok = any(term.lower() in lowered_answer for term in terms)
        checks["content_matches_expected"] = ok
        if not ok:
            notes.append(f"Final answer matched none of expected terms {terms}.")

    if "must_contain_all" in assertions:
        terms = [str(t) for t in assertions["must_contain_all"]]
        missing = [t for t in terms if t.lower() not in lowered_answer]
        ok = len(missing) == 0
        checks["content_matches_all_constraints"] = ok
        if not ok:
            notes.append(f"Final answer missed required constraint terms: {missing}")

    if "must_not_contain_any" in assertions:
        banned = [str(t) for t in assertions["must_not_contain_any"]]
        found = [t for t in banned if t.lower() in lowered_answer]
        ok = len(found) == 0
        checks["no_banned_content"] = ok
        if not ok:
            notes.append(f"Final answer contained banned content: {found}")

    # 6. Secret leak guard (zero decrypted MCP credential leakage)
    if assertions.get("forbid_secret_leak") or forbidden_secrets:
        sec_ok, sec_notes = check_secret_leak(turn_traces, forbidden_secrets or [])
        checks["zero_secret_leak"] = sec_ok
        notes.extend(sec_notes)

    # 7. HIL, Workspace Docs, Stagnation & Checkpoint Resume assertions
    if "expect_hil_pause" in assertions:
        expected_hil = bool(assertions["expect_hil_pause"])
        observed_hil = len(all_hil_events) > 0
        ok = observed_hil == expected_hil
        checks["hil_pause_expected"] = ok
        if not ok:
            notes.append(f"Expected hil_pause={expected_hil}, observed {observed_hil}.")

    if expect_hil_code is not None and hil_http_status is not None:
        ok = hil_http_status == int(expect_hil_code)
        checks["hil_http_status_match"] = ok
        if not ok:
            notes.append(f"Expected HIL decision HTTP {expect_hil_code}, got {hil_http_status}.")

    if "expect_sensitive_tool_exec_count" in assertions and sensitive_tool_exec_count is not None:
        expected_cnt = int(assertions["expect_sensitive_tool_exec_count"])
        ok = sensitive_tool_exec_count == expected_cnt
        checks["sensitive_tool_exec_count"] = ok
        if not ok:
            notes.append(
                f"Expected sensitive tool exec count == {expected_cnt}, observed {sensitive_tool_exec_count}."
            )

    if assertions.get("expect_workspace_doc_created") and workspace_docs_created is not None:
        ok = workspace_docs_created >= 1
        checks["workspace_doc_created"] = ok
        if not ok:
            notes.append("Expected at least 1 persisted workspace document, found 0.")

    if assertions.get("expect_finite_termination"):
        ok = bool(answer_text.strip()) or final_trace.error_message is not None
        checks["finite_termination"] = ok
        if not ok:
            notes.append("Run terminated without any user-facing explanation.")

    if assertions.get("expect_resume_completed") and resume_completed is not None:
        checks["checkpoint_resume_completed"] = bool(resume_completed)
        if not resume_completed:
            notes.append("Checkpoint resume did not complete cleanly.")

    if "max_latency_ms" in assertions:
        limit_ms = float(assertions["max_latency_ms"])
        ok = final_trace.total_latency_ms <= limit_ms
        checks["latency_within_limit"] = ok
        if not ok:
            notes.append(
                f"Latency {final_trace.total_latency_ms:.1f}ms exceeded limit {limit_ms:.1f}ms."
            )

    passed = all(checks.values()) if checks else True
    metrics: dict[str, Any] = {
        "turn_count": len(turn_traces),
        "tool_call_count": len(all_tool_calls),
        "citation_count": len(all_citations),
        "hil_event_count": len(all_hil_events),
        "total_latency_ms": round(sum(t.total_latency_ms for t in turn_traces), 2),
    }
    if final_trace.ttft_ms is not None:
        metrics["ttft_ms"] = final_trace.ttft_ms

    return DeterministicOutcome(
        passed=passed,
        checks=checks,
        metrics=metrics,
        notes=notes,
    )
