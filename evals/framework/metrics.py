"""Shared deterministic evaluation metrics for Rem AI layers.

Pure-Python (stdlib-only) implementations of:
- Information Retrieval (IR) metrics: Hit@K, Recall@K, MRR, DCG@K, nDCG@K.
- Classification metrics: confusion matrix, accuracy, per-class Precision/Recall/F1,
  macro/weighted F1, and asymmetric safety leak rate.
- Latency & distribution percentiles: mean, min, max, P50, P95, P99.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any


# ---------------------------------------------------------------------------
# Information Retrieval (IR) Metrics
# ---------------------------------------------------------------------------


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def hit_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Return 1.0 if at least one relevant item appears in top-``k`` results, else 0.0."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Return fraction of ``relevant_ids`` found in top-``k`` deduplicated results."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top_k = set(_dedupe_preserve_order(retrieved_ids)[:k])
    return len(top_k & relevant) / len(relevant)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Return fraction of top-``k`` deduplicated results that are relevant."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    if not top_k:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
) -> float:
    """Return ``1 / rank`` (1-indexed) of the first relevant item, or 0.0 if none found."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    for rank, item in enumerate(_dedupe_preserve_order(retrieved_ids), start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mrr(
    rankings: Sequence[tuple[Sequence[str], Iterable[str]]],
) -> float:
    """Compute Mean Reciprocal Rank across a list of ``(retrieved_ids, relevant_ids)`` pairs."""
    if not rankings:
        return 0.0
    total = sum(reciprocal_rank(retrieved, relevant) for retrieved, relevant in rankings)
    return total / len(rankings)


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain at ``k`` using ``(2^rel - 1) / log2(rank + 1)``."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    score = 0.0
    for rank, item in enumerate(_dedupe_preserve_order(retrieved_ids)[:k], start=1):
        rel = float(relevance_grades.get(item, 0.0))
        if rel > 0.0:
            score += (2.0**rel - 1.0) / math.log2(rank + 1.0)
    return score


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant: Iterable[str] | Mapping[str, float],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at ``k``.

    Accepts either a binary collection of relevant IDs (each assigned grade 1.0)
    or a mapping ``{item_id: relevance_grade}`` for graded relevance.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if isinstance(relevant, Mapping):
        grades = {str(item): float(grade) for item, grade in relevant.items() if float(grade) > 0.0}
    else:
        grades = {str(item): 1.0 for item in relevant}

    if not grades:
        return 0.0

    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(ideal_grades, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(retrieved_ids, grades, k) / idcg

def compute_ir_metrics(
    retrieved_ids: Sequence[str],
    relevant: Iterable[str] | Mapping[str, float],
    *,
    ks: Sequence[int] = (1, 5, 10, 20),
    ndcg_ks: Sequence[int] = (5, 10),
) -> dict[str, float]:
    """Compute a standard bundle of IR metrics for a single query."""
    relevant_set = (
        {k for k, v in relevant.items() if float(v) > 0.0}
        if isinstance(relevant, Mapping)
        else set(relevant)
    )
    result: dict[str, float] = {
        "mrr": round(reciprocal_rank(retrieved_ids, relevant_set), 6),
    }
    for k in ks:
        result[f"hit@{k}"] = round(hit_at_k(retrieved_ids, relevant_set, k), 6)
        result[f"recall@{k}"] = round(recall_at_k(retrieved_ids, relevant_set, k), 6)
        result[f"precision@{k}"] = round(precision_at_k(retrieved_ids, relevant_set, k), 6)
    for k in ndcg_ks:
        result[f"ndcg@{k}"] = round(ndcg_at_k(retrieved_ids, relevant, k), 6)
    return result


# ---------------------------------------------------------------------------
# Classification & Router Metrics
# ---------------------------------------------------------------------------


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Build a nested ``{true_label: {pred_label: count}}`` confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths.")
    if labels is None:
        ordered_labels = sorted(set(y_true) | set(y_pred))
    else:
        ordered_labels = list(labels)
        extras = sorted((set(y_true) | set(y_pred)) - set(ordered_labels))
        ordered_labels.extend(extras)

    matrix: dict[str, dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in ordered_labels}
        for true_lbl in ordered_labels
    }
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[t][p] += 1
    return matrix


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, per-class Precision/Recall/F1/support, macro/weighted F1, and matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths.")

    total = len(y_true)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    ordered_labels = list(matrix.keys())

    if total == 0:
        return {
            "total": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": {},
            "confusion_matrix": matrix,
        }

    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    weighted_f1_sum = 0.0

    for lbl in ordered_labels:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[other][lbl] for other in ordered_labels if other != lbl)
        fn = sum(matrix[lbl][other] for other in ordered_labels if other != lbl)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )
        per_class[lbl] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        f1_values.append(f1)
        weighted_f1_sum += f1 * support

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    weighted_f1 = weighted_f1_sum / total

    return {
        "total": total,
        "accuracy": round(correct / total, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def asymmetric_unsafe_rate(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    unsafe_pred_label: str = "snapshot",
    protected_true_labels: Iterable[str] = ("single_step", "multi_step", "agentic"),
) -> float:
    """Compute fraction of protected-tier queries dangerously misrouted to ``unsafe_pred_label``."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths.")
    protected = set(protected_true_labels)
    protected_pairs = [
        (t, p) for t, p in zip(y_true, y_pred, strict=True) if t in protected
    ]
    if not protected_pairs:
        return 0.0
    leaks = sum(1 for _, p in protected_pairs if p == unsafe_pred_label)
    return round(leaks / len(protected_pairs), 6)


# ---------------------------------------------------------------------------
# Latency Percentiles
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile ``pct`` in ``[0, 100]`` (matches NumPy default)."""
    if not 0.0 <= pct <= 100.0:
        raise ValueError("pct must be between 0.0 and 100.0 inclusive.")
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def latency_summary(values_ms: Sequence[float]) -> dict[str, float | int]:
    """Summarize latency observations in milliseconds with count, mean, min, max, P50/P95/P99."""
    cleaned = [float(v) for v in values_ms if v is not None]
    if not cleaned:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
        }
    return {
        "count": len(cleaned),
        "mean_ms": round(sum(cleaned) / len(cleaned), 3),
        "min_ms": round(min(cleaned), 3),
        "max_ms": round(max(cleaned), 3),
        "p50_ms": round(percentile(cleaned, 50.0), 3),
        "p95_ms": round(percentile(cleaned, 95.0), 3),
        "p99_ms": round(percentile(cleaned, 99.0), 3),
    }
