from typing import Literal

from pydantic import BaseModel, Field

CriterionStatus = Literal["pending", "satisfied", "blocked"]

END_GOAL_CONVERGENCE_RULE = (
    "INTERNAL END-GOAL CONVERGENCE CONTRACT (strictly internal planning—NEVER print this "
    "contract or a 'Done Criteria' list in user-facing replies; applies to ALL tasks—research, "
    "analysis, calculations, comparisons, lookups, coding, drafting, or multi-step workflows):\n"
    "- Before taking iterative actions, internally establish a concrete, finite set of 2-4 "
    "observable completion criteria defining what finishes the user's request.\n"
    "- If the user's request is open-ended or underspecified (e.g., 'add more details', "
    "'improve this', 'analyze further' without a fixed stopping point), scope a single "
    "cohesive, high-value deliverable pass as your finite end-goal (or ask 1 brief clarifying "
    "question when genuinely ambiguous) instead of iterating indefinitely.\n"
    "- Once your end-goal criteria are locked, NEVER move the goalposts by inventing extra "
    "perfectionist criteria on later cycles. Track internally which criteria are SATISFIED vs "
    "PENDING, and STOP immediately as soon as all criteria are satisfied (or blocked)—deliver "
    "your final answer naturally and directly without printing checklists or meta-headers."
)


class EndGoalCriterion(BaseModel):
    """Single finite, observable completion criterion inside a locked `EndGoalContract`."""

    id: str = Field(min_length=1, description="Short stable ID such as 'c1', 'c2', 'c3'.")
    description: str = Field(
        min_length=1,
        description="Concrete, finite condition that defines completion of this part of the task.",
    )
    status: CriterionStatus = Field(
        default="pending",
        description="Current lifecycle state: pending | satisfied | blocked.",
    )
    note: str | None = Field(
        default=None,
        description="Optional short evidence or blocker note recorded when updated.",
    )


class EndGoalContract(BaseModel):
    """Immutable-once-locked End-Goal Contract preventing goalpost-moving and runaway loops.

    Checkpoint-serializable Pydantic model designed for reuse across `ChildLabourer`,
    `AgenticRouter`, `MultiStepRouter`, `CoAuthorAgent`, and Phase 2 Team Workspace.
    """

    goal: str = Field(min_length=1, description="Concise overall task objective.")
    criteria: list[EndGoalCriterion] = Field(
        default_factory=list,
        description="Finite, locked list of observable Done Criteria (1-6 items).",
    )
    locked: bool = Field(
        default=True,
        description="When True, later cycles may ONLY update statuses, never append new criteria.",
    )

    @classmethod
    def from_raw_criteria(
        cls,
        *,
        goal: str,
        raw_criteria: list[str] | None,
        max_criteria: int = 5,
    ) -> "EndGoalContract":
        cleaned_goal = (goal or "Complete the user's request").strip()[:400]
        seen: set[str] = set()
        items: list[EndGoalCriterion] = []
        for raw in raw_criteria or []:
            text = (raw or "").strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            items.append(
                EndGoalCriterion(
                    id=f"c{len(items) + 1}",
                    description=text[:240],
                    status="pending",
                )
            )
            if len(items) >= max_criteria:
                break

        if not items:
            items = [
                EndGoalCriterion(
                    id="c1",
                    description=f"Deliver a complete, grounded outcome addressing: {cleaned_goal[:180]}",
                    status="pending",
                )
            ]

        return cls(goal=cleaned_goal, criteria=items, locked=True)

    def apply_updates(
        self,
        *,
        satisfied_ids: list[str] | None = None,
        blocked_ids: list[str] | None = None,
        note: str | None = None,
    ) -> "EndGoalContract":
        """Return a new contract with updated criterion statuses (never mutating criteria list)."""
        sat_set = {str(cid).strip().lower() for cid in (satisfied_ids or []) if str(cid).strip()}
        blk_set = {str(cid).strip().lower() for cid in (blocked_ids or []) if str(cid).strip()}
        if not sat_set and not blk_set:
            return self.model_copy(deep=True)

        updated: list[EndGoalCriterion] = []
        for c in self.criteria:
            cid_low = c.id.lower()
            new_status = c.status
            new_note = c.note
            if cid_low in sat_set:
                new_status = "satisfied"
                if note:
                    new_note = note[:200]
            elif cid_low in blk_set and new_status != "satisfied":
                new_status = "blocked"
                if note:
                    new_note = note[:200]
            updated.append(
                c.model_copy(update={"status": new_status, "note": new_note})
            )
        return self.model_copy(update={"criteria": updated})

    def pending_criteria(self) -> list[EndGoalCriterion]:
        return [c for c in self.criteria if c.status == "pending"]

    def satisfied_criteria(self) -> list[EndGoalCriterion]:
        return [c for c in self.criteria if c.status == "satisfied"]

    def blocked_criteria(self) -> list[EndGoalCriterion]:
        return [c for c in self.criteria if c.status == "blocked"]

    def is_satisfied(self) -> bool:
        """Return True when every locked criterion is satisfied (none pending or blocked)."""
        return bool(self.criteria) and all(c.status == "satisfied" for c in self.criteria)

    def is_resolved(self) -> bool:
        """Return True when ZERO criteria remain pending (all either satisfied or blocked)."""
        return bool(self.criteria) and all(c.status != "pending" for c in self.criteria)

    def to_checklist_payload(self) -> dict[str, object]:
        """Compact JSON-serializable checklist snapshot injected into planning/verification prompts."""
        return {
            "goal": self.goal,
            "locked": self.locked,
            "all_resolved": self.is_resolved(),
            "criteria": [
                {
                    "id": c.id,
                    "status": c.status.upper(),
                    "description": c.description,
                }
                for c in self.criteria
            ],
        }

    def to_prompt_block(self) -> str:
        """Render a concise human/LLM-readable locked checklist block."""
        lines = [f"Locked End-Goal: {self.goal}"]
        for c in self.criteria:
            tag = (
                "[SATISFIED]"
                if c.status == "satisfied"
                else ("[BLOCKED]" if c.status == "blocked" else "[PENDING]")
            )
            lines.append(f"- {c.id} {tag} {c.description}")
        return "\n".join(lines)


__all__ = [
    "CriterionStatus",
    "END_GOAL_CONVERGENCE_RULE",
    "EndGoalContract",
    "EndGoalCriterion",
]
