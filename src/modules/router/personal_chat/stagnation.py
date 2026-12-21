"""Backwards-compatible re-export of ``modules.router.guardrails.stagnation``."""

from modules.router.guardrails.stagnation import (
    ActionFingerprint,
    ActionKind,
    StagnationStatus,
    StagnationTracker,
    StagnationVerdict,
    canonical_hash,
    normalize_error_signature,
)

__all__ = [
    "ActionKind",
    "ActionFingerprint",
    "StagnationStatus",
    "StagnationVerdict",
    "StagnationTracker",
    "canonical_hash",
    "normalize_error_signature",
]
