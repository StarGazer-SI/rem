from enum import Enum
import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.settings import settings

_WHITESPACE_RE = re.compile(r"\s+")
_HEX_OR_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


class StagnationStatus(str, Enum):
    """Graduated verdict emitted after observing a supervisor, worker, or direct tool actor."""

    OK = "ok"
    WARN_REPETITIVE = "warn_repetitive"
    BLOCKED_STAGNANT = "blocked_stagnant"
    SOFT_CHECKPOINT = "soft_checkpoint"


ActionKind = Literal[
    "tool_call",
    "dispatch_worker",
    "replan",
    "verify_retry",
    "plan_step",
]


def _normalize_value(value: Any) -> Any:
    """Recursively canonicalize arguments so equivalent payloads hash identically."""
    if isinstance(value, dict):
        return {
            str(k).strip(): _normalize_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, str):
        return _WHITESPACE_RE.sub(" ", value.strip())
    return value


def canonical_hash(payload: Any) -> str:
    """Return a deterministic short SHA-256 digest of any JSON-like structure."""
    normalized = _normalize_value(payload)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def normalize_error_signature(error: str | None) -> str | None:
    """Collapse transient UUIDs/whitespace in error strings into a stable signature."""
    if not error or not error.strip():
        return None
    cleaned = _HEX_OR_UUID_RE.sub("<uuid>", error.strip())
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned[:200].lower()


_WRITE_CHURN_TOOLS: frozenset[str] = frozenset(
    {
        "update_workspace_document",
        "create_workspace_document",
        "apply_document_edit",
    }
)


class ActionFingerprint(BaseModel):
    """Serializable fingerprint of one agent/tool action & outcome."""

    actor_id: str = Field(
        min_length=1,
        description="Actor identifier ('single_step', 'supervisor', 'multi_step', workspace agent, or task_id).",
    )
    action_type: ActionKind = Field(
        description="Category of decision/action being tracked.",
    )
    target_name: str = Field(
        default="",
        description="Tool name, worker goal label, or step target.",
    )
    resource_key: str | None = Field(
        default=None,
        description="Optional resource identifier (e.g., document_id) used to catch write-churn loops.",
    )
    args_hash: str = Field(
        description="Deterministic SHA-256 digest of canonicalized action arguments.",
    )
    success: bool = Field(
        default=True,
        description="Whether this action succeeded.",
    )
    error_signature: str | None = Field(
        default=None,
        description="Normalized error signature when success is False.",
    )
    output_hash: str = Field(
        default="",
        description="Deterministic SHA-256 digest of the observed output.",
    )

    @property
    def action_key(self) -> str:
        """Identity key for detecting repeated identical decisions/calls."""
        return f"{self.action_type}:{self.target_name}:{self.args_hash}"

    @property
    def resource_write_key(self) -> str | None:
        """Identity key for detecting repeated writes/rewrites against the exact same resource."""
        if (
            self.action_type != "tool_call"
            or not self.resource_key
            or self.target_name not in _WRITE_CHURN_TOOLS
        ):
            return None
        return f"write:{self.target_name}:{self.resource_key}"

    @property
    def error_key(self) -> str | None:
        """Identity key for detecting repeated identical failures."""
        if self.success or not self.error_signature:
            return None
        return f"{self.action_type}:{self.target_name}:{self.error_signature}"


class StagnationVerdict(BaseModel):
    """Result of evaluating an actor's recent action history for repetition or stagnation."""

    status: StagnationStatus = Field(default=StagnationStatus.OK)
    actor_id: str
    repeat_count: int = Field(default=1, ge=0)
    total_cycles: int = Field(default=0, ge=0)
    reason: str | None = Field(default=None)
    warning_prompt: str | None = Field(
        default=None,
        description="Explicit system/observer prompt injected into the LLM when WARN_REPETITIVE.",
    )
    blocker_reason: str | None = Field(
        default=None,
        description="Structured blocker explanation emitted when BLOCKED_STAGNANT.",
    )


class StagnationTracker(BaseModel):
    """Pure, checkpoint-serializable repetition & stagnation detector.

    Designed for stateless LLMs running inside LangGraph loops across both
    Phase 1 Personal Chat and Phase 2+ Workspace channels:
    - Replaces arbitrary low tool-call / step caps with intelligent repetition detection.
    - On ``warn_threshold`` (default 2) identical calls, identical errors, or
      zero-progress verify/replan oscillations, emits ``WARN_REPETITIVE`` with an
      actionable prompt telling the model it is repeating itself so it pivots or reports.
    - On ``block_threshold`` (default 3) repeats without progress, emits
      ``BLOCKED_STAGNANT`` so execution stops cleanly with a structured blocker report.
    - On ``soft_cycle_checkpoint`` (default 40 cycles since start or last resume),
      emits ``SOFT_CHECKPOINT`` as an infrastructure runaway fuse.
    """

    warn_threshold: int = Field(
        default_factory=lambda: max(2, settings.AGENT_STAGNATION_WARN_THRESHOLD),
        ge=2,
    )
    block_threshold: int = Field(
        default_factory=lambda: max(3, settings.AGENT_STAGNATION_BLOCK_THRESHOLD),
        ge=2,
    )
    soft_cycle_checkpoint: int = Field(
        default_factory=lambda: max(5, settings.AGENT_SOFT_CYCLE_CHECKPOINT),
        ge=1,
    )
    history: list[ActionFingerprint] = Field(default_factory=list)
    cycles_since_checkpoint: dict[str, int] = Field(default_factory=dict)

    def _actor_history(self, actor_id: str) -> list[ActionFingerprint]:
        return [fp for fp in self.history if fp.actor_id == actor_id]

    @staticmethod
    def _build_warning_prompt(
        *,
        actor_id: str,
        target_label: str,
        repeat_count: int,
        kind: str,
        error_hint: str | None = None,
    ) -> str:
        error_clause = f" (repeated error: {error_hint})" if error_hint else ""
        return (
            f"STAGNATION ALERT [{actor_id}]: You have repeated `{target_label}` "
            f"{repeat_count} times ({kind}){error_clause} without making new progress. "
            "Do NOT repeat the exact same action or arguments again. "
            "Change your strategy: adjust arguments, discover/use a different tool, "
            "ask a different angle, or stop and report a clear structured blocker "
            "explaining what information or access is missing."
        )

    @staticmethod
    def _build_blocker_reason(
        *,
        actor_id: str,
        target_label: str,
        repeat_count: int,
        kind: str,
        error_hint: str | None = None,
    ) -> str:
        error_clause = f" Last error: {error_hint}." if error_hint else ""
        return (
            f"Stopped [{actor_id}] to prevent an infinite loop after {repeat_count} "
            f"repetitive attempts on `{target_label}` ({kind}) with no new progress."
            f"{error_clause}"
        )

    def record_and_evaluate(
        self,
        *,
        actor_id: str,
        action_type: ActionKind,
        target_name: str = "",
        resource_key: str | None = None,
        arguments: Any = None,
        success: bool = True,
        error: str | None = None,
        output: Any = None,
    ) -> StagnationVerdict:
        """Record an action/outcome for ``actor_id`` and return a graduated verdict."""
        cleaned_resource = (resource_key or "").strip() or None
        fp = ActionFingerprint(
            actor_id=actor_id,
            action_type=action_type,
            target_name=target_name.strip(),
            resource_key=cleaned_resource,
            args_hash=canonical_hash(arguments if arguments is not None else {}),
            success=bool(success),
            error_signature=normalize_error_signature(error) if not success else None,
            output_hash=canonical_hash(output if output is not None else ""),
        )
        self.history.append(fp)
        actor_cycles = self.cycles_since_checkpoint.get(actor_id, 0) + 1
        self.cycles_since_checkpoint[actor_id] = actor_cycles

        actor_hist = self._actor_history(actor_id)
        target_label = fp.target_name or fp.action_type

        same_action_total = sum(
            1
            for item in actor_hist
            if item.action_key == fp.action_key
            and item.output_hash == fp.output_hash
            and item.error_signature == fp.error_signature
        )
        consecutive_same_action = 0
        for item in reversed(actor_hist):
            if item.action_key == fp.action_key:
                consecutive_same_action += 1
            else:
                break
        identical_action_repeats = max(same_action_total, consecutive_same_action)

        consecutive_same_error = 0
        if fp.error_key is not None:
            for item in reversed(actor_hist):
                if item.error_key == fp.error_key:
                    consecutive_same_error += 1
                else:
                    break

        same_resource_writes = 0
        if fp.resource_write_key is not None:
            same_resource_writes = sum(
                1 for item in actor_hist if item.resource_write_key == fp.resource_write_key
            )

        total_verify_retries = 0
        if fp.action_type == "verify_retry":
            total_verify_retries = sum(
                1 for item in actor_hist if item.action_type == "verify_retry"
            )

        consecutive_no_progress_control = 0
        if fp.action_type in ("verify_retry", "replan"):
            for item in reversed(actor_hist):
                if (
                    item.action_type == fp.action_type
                    and item.output_hash == fp.output_hash
                ):
                    consecutive_no_progress_control += 1
                else:
                    break

        effective_block = max(self.block_threshold, self.warn_threshold + 1)

        if same_resource_writes >= effective_block:
            return StagnationVerdict(
                status=StagnationStatus.BLOCKED_STAGNANT,
                actor_id=actor_id,
                repeat_count=same_resource_writes,
                total_cycles=len(actor_hist),
                reason="same_resource_write_churn",
                blocker_reason=(
                    f"Stopped [{actor_id}] after {same_resource_writes} repeated writes "
                    f"to the same resource (`{target_label}`) to prevent over-editing and output degradation."
                ),
            )

        if identical_action_repeats >= effective_block:
            return StagnationVerdict(
                status=StagnationStatus.BLOCKED_STAGNANT,
                actor_id=actor_id,
                repeat_count=identical_action_repeats,
                total_cycles=len(actor_hist),
                reason="identical_action_repeat",
                blocker_reason=self._build_blocker_reason(
                    actor_id=actor_id,
                    target_label=target_label,
                    repeat_count=identical_action_repeats,
                    kind="identical action and arguments",
                    error_hint=fp.error_signature,
                ),
            )

        if consecutive_same_error >= effective_block:
            return StagnationVerdict(
                status=StagnationStatus.BLOCKED_STAGNANT,
                actor_id=actor_id,
                repeat_count=consecutive_same_error,
                total_cycles=len(actor_hist),
                reason="identical_error_repeat",
                blocker_reason=self._build_blocker_reason(
                    actor_id=actor_id,
                    target_label=target_label,
                    repeat_count=consecutive_same_error,
                    kind="identical consecutive error",
                    error_hint=fp.error_signature,
                ),
            )

        if consecutive_no_progress_control >= effective_block:
            return StagnationVerdict(
                status=StagnationStatus.BLOCKED_STAGNANT,
                actor_id=actor_id,
                repeat_count=consecutive_no_progress_control,
                total_cycles=len(actor_hist),
                reason="zero_progress_oscillation",
                blocker_reason=self._build_blocker_reason(
                    actor_id=actor_id,
                    target_label=target_label,
                    repeat_count=consecutive_no_progress_control,
                    kind="repeated verify/replan cycle with no new evidence",
                ),
            )

        if total_verify_retries >= effective_block:
            return StagnationVerdict(
                status=StagnationStatus.BLOCKED_STAGNANT,
                actor_id=actor_id,
                repeat_count=total_verify_retries,
                total_cycles=len(actor_hist),
                reason="verify_retry_limit_reached",
                blocker_reason=(
                    f"Stopped [{actor_id}] after {total_verify_retries} verification rejections "
                    "to enforce convergence on the locked end-goal."
                ),
            )

        if same_resource_writes >= self.warn_threshold:
            return StagnationVerdict(
                status=StagnationStatus.WARN_REPETITIVE,
                actor_id=actor_id,
                repeat_count=same_resource_writes,
                total_cycles=len(actor_hist),
                reason="same_resource_write_churn",
                warning_prompt=(
                    f"CONVERGENCE WARNING [{actor_id}]: You have already written to this exact "
                    f"resource {same_resource_writes} times via `{target_label}`. Do NOT keep "
                    "rewriting or polishing it unless fixing a concrete factual error—finalize "
                    "and summarize your completed outcome for the user."
                ),
            )

        if identical_action_repeats >= self.warn_threshold:
            return StagnationVerdict(
                status=StagnationStatus.WARN_REPETITIVE,
                actor_id=actor_id,
                repeat_count=identical_action_repeats,
                total_cycles=len(actor_hist),
                reason="identical_action_repeat",
                warning_prompt=self._build_warning_prompt(
                    actor_id=actor_id,
                    target_label=target_label,
                    repeat_count=identical_action_repeats,
                    kind="identical action and arguments",
                    error_hint=fp.error_signature,
                ),
            )

        if consecutive_same_error >= self.warn_threshold:
            return StagnationVerdict(
                status=StagnationStatus.WARN_REPETITIVE,
                actor_id=actor_id,
                repeat_count=consecutive_same_error,
                total_cycles=len(actor_hist),
                reason="identical_error_repeat",
                warning_prompt=self._build_warning_prompt(
                    actor_id=actor_id,
                    target_label=target_label,
                    repeat_count=consecutive_same_error,
                    kind="identical consecutive error",
                    error_hint=fp.error_signature,
                ),
            )

        if consecutive_no_progress_control >= self.warn_threshold:
            return StagnationVerdict(
                status=StagnationStatus.WARN_REPETITIVE,
                actor_id=actor_id,
                repeat_count=consecutive_no_progress_control,
                total_cycles=len(actor_hist),
                reason="zero_progress_oscillation",
                warning_prompt=self._build_warning_prompt(
                    actor_id=actor_id,
                    target_label=target_label,
                    repeat_count=consecutive_no_progress_control,
                    kind="repeated verify/replan cycle with no new evidence",
                ),
            )

        if total_verify_retries >= self.warn_threshold:
            return StagnationVerdict(
                status=StagnationStatus.WARN_REPETITIVE,
                actor_id=actor_id,
                repeat_count=total_verify_retries,
                total_cycles=len(actor_hist),
                reason="verify_retry_limit_reached",
                warning_prompt=(
                    f"CONVERGENCE WARNING [{actor_id}]: Verification has already requested "
                    f"{total_verify_retries} adjustments. Make ONE final targeted adjustment "
                    "strictly against the locked end-goal criteria and finalize."
                ),
            )

        if actor_cycles >= self.soft_cycle_checkpoint:
            return StagnationVerdict(
                status=StagnationStatus.SOFT_CHECKPOINT,
                actor_id=actor_id,
                repeat_count=1,
                total_cycles=len(actor_hist),
                reason="soft_cycle_checkpoint_reached",
                warning_prompt=(
                    f"Reached soft checkpoint after {actor_cycles} cycles for "
                    f"`{actor_id}`. Pausing cleanly so the user can inspect progress "
                    "and resume from this exact checkpoint."
                ),
            )

        return StagnationVerdict(
            status=StagnationStatus.OK,
            actor_id=actor_id,
            repeat_count=1,
            total_cycles=len(actor_hist),
        )

    def acknowledge_checkpoint_resume(self, actor_id: str) -> None:
        """Reset the soft checkpoint window for ``actor_id`` after user resumes."""
        self.cycles_since_checkpoint[actor_id] = 0


__all__ = [
    "ActionKind",
    "ActionFingerprint",
    "StagnationStatus",
    "StagnationVerdict",
    "StagnationTracker",
    "canonical_hash",
    "normalize_error_signature",
]
