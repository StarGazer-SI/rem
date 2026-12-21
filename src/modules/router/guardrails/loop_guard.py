from dataclasses import dataclass
from typing import Any

from modules.router.guardrails.stagnation import (
    StagnationStatus,
    StagnationTracker,
    StagnationVerdict,
)

COMPLETION_FIRST_STOPPING_RULE = (
    "Prioritize completing the user's request thoroughly using the available tools as needed. "
    "You decide when you have sufficient verified evidence to stop calling tools and answer, "
    "or when missing information/access prevents completion—in which case clearly report what "
    "you found and what is missing or blocked."
)


@dataclass(slots=True)
class ToolLoopDirective:
    """Actionable control verdict returned after evaluating a tool call in any agent loop."""

    verdict: StagnationVerdict
    should_force_final_synthesis: bool = False
    observer_message: str | None = None


def build_final_synthesis_blocker_prompt(verdict: StagnationVerdict) -> str:
    """Build a concise internal observer directive asking the model to report findings & blockers."""
    detail = (
        verdict.blocker_reason
        or verdict.warning_prompt
        or "Further repeated tool attempts are not producing new information."
    )
    return (
        "Tool execution has been halted to avoid looping without progress. "
        f"Internal context: {detail}\n"
        "Now provide your final response directly to the user: summarize all verified findings "
        "gathered so far and clearly explain what could not be completed or what additional "
        "information/access is needed, without exposing internal tool or pipeline names."
    )


def evaluate_tool_loop_guard(
    *,
    tracker: StagnationTracker,
    actor_id: str,
    tool_name: str,
    arguments: Any,
    success: bool,
    output: Any = None,
    error: str | None = None,
) -> ToolLoopDirective:
    """Evaluate one tool call against ``StagnationTracker`` under completion-first rules.

    Reusable across Phase 1 personal chat (`SingleStepRouter`, `ChildLabourer`) and
    Phase 2+ workspace / group channel agents:
    - ``OK``: productive progress -> keep tools enabled until the model decides to stop.
    - ``WARN_REPETITIVE``: repeated identical call/error -> inject observer nudge so the model
      pivots strategy OR stops and reports to the user.
    - ``BLOCKED_STAGNANT`` / ``SOFT_CHECKPOINT``: stop calling tools and force one final
      synthesis round so the model reports findings & blockers cleanly.
    """
    verdict = tracker.record_and_evaluate(
        actor_id=actor_id,
        action_type="tool_call",
        target_name=tool_name,
        arguments=arguments,
        success=success,
        error=error,
        output=output,
    )

    if verdict.status == StagnationStatus.WARN_REPETITIVE:
        return ToolLoopDirective(
            verdict=verdict,
            should_force_final_synthesis=False,
            observer_message=verdict.warning_prompt,
        )

    if verdict.status in (
        StagnationStatus.BLOCKED_STAGNANT,
        StagnationStatus.SOFT_CHECKPOINT,
    ):
        return ToolLoopDirective(
            verdict=verdict,
            should_force_final_synthesis=True,
            observer_message=build_final_synthesis_blocker_prompt(verdict),
        )

    return ToolLoopDirective(
        verdict=verdict,
        should_force_final_synthesis=False,
        observer_message=None,
    )


__all__ = [
    "COMPLETION_FIRST_STOPPING_RULE",
    "ToolLoopDirective",
    "build_final_synthesis_blocker_prompt",
    "evaluate_tool_loop_guard",
]
