"""Rem AI Evaluation Framework (Canonical v2.0).

Uses PEP 562 lazy attribute loading so both ``from evals.framework import ...``
and ``python -m evals.framework.<module>`` work cleanly without ``runpy`` warnings.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from evals.framework.calibration import (
        COHEN_KAPPA_MIN,
        HALLUCINATION_RECALL_MIN,
        MAX_ABS_SCORE_BIAS,
        PASS_FAIL_AGREEMENT_MIN,
        SPEARMAN_RHO_MIN,
        WEIGHTED_KAPPA_MIN,
        cohen_kappa,
        compute_judge_vs_human_agreement,
        hallucination_recall_vs_human,
        mean_score_bias,
        pass_fail_agreement,
        spearman_rho,
        weighted_kappa,
    )
    from evals.framework.human_review import (
        export_human_review_queue,
        load_human_reviews,
        merge_human_reviews,
    )
    from evals.framework.llm_judge import (
        RUBRIC_REGISTRY,
        JudgeConfig,
        LLMJudge,
        PairwiseComparisonResult,
        RubricCriterionSpec,
        RubricDefinition,
        detect_same_model_family,
        estimate_judge_cost_usd,
        get_rubric,
    )
    from evals.framework.metrics import (
        asymmetric_unsafe_rate,
        classification_metrics,
        compute_ir_metrics,
        confusion_matrix,
        dcg_at_k,
        hit_at_k,
        latency_summary,
        mrr,
        ndcg_at_k,
        percentile,
        precision_at_k,
        recall_at_k,
        reciprocal_rank,
    )
    from evals.framework.storage import (
        BaselineDiff,
        BudgetExceededError,
        CaseRecord,
        CostSummary,
        DatasetFingerprint,
        DeterministicOutcome,
        EnvironmentMetadata,
        EvalRunArtifact,
        ExecutionTrace,
        FailureModeTag,
        GitMetadata,
        HumanAggregate,
        HumanReviewEntry,
        IncrementalRunWriter,
        JudgeCriterionScore,
        JudgeVsHumanAgreement,
        LLMJudgeAggregate,
        LLMJudgeResult,
        RunAggregates,
        TokenUsage,
        adjudicate_case,
        adjudicate_human_verdicts,
        atomic_write_json,
        capture_environment_metadata,
        capture_git_metadata,
        compute_file_sha256,
        compute_run_aggregates,
        diff_against_baseline,
        fingerprint_dataset,
        generate_run_id,
        load_run_artifact,
        refresh_case_adjudications,
        save_run_artifact,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    # Metrics
    "asymmetric_unsafe_rate": ("evals.framework.metrics", "asymmetric_unsafe_rate"),
    "classification_metrics": ("evals.framework.metrics", "classification_metrics"),
    "compute_ir_metrics": ("evals.framework.metrics", "compute_ir_metrics"),
    "confusion_matrix": ("evals.framework.metrics", "confusion_matrix"),
    "dcg_at_k": ("evals.framework.metrics", "dcg_at_k"),
    "hit_at_k": ("evals.framework.metrics", "hit_at_k"),
    "latency_summary": ("evals.framework.metrics", "latency_summary"),
    "mrr": ("evals.framework.metrics", "mrr"),
    "ndcg_at_k": ("evals.framework.metrics", "ndcg_at_k"),
    "percentile": ("evals.framework.metrics", "percentile"),
    "precision_at_k": ("evals.framework.metrics", "precision_at_k"),
    "recall_at_k": ("evals.framework.metrics", "recall_at_k"),
    "reciprocal_rank": ("evals.framework.metrics", "reciprocal_rank"),
    # Storage & Schemas
    "BaselineDiff": ("evals.framework.storage", "BaselineDiff"),
    "BudgetExceededError": ("evals.framework.storage", "BudgetExceededError"),
    "CaseRecord": ("evals.framework.storage", "CaseRecord"),
    "CostSummary": ("evals.framework.storage", "CostSummary"),
    "DatasetFingerprint": ("evals.framework.storage", "DatasetFingerprint"),
    "DeterministicOutcome": ("evals.framework.storage", "DeterministicOutcome"),
    "EnvironmentMetadata": ("evals.framework.storage", "EnvironmentMetadata"),
    "EvalRunArtifact": ("evals.framework.storage", "EvalRunArtifact"),
    "ExecutionTrace": ("evals.framework.storage", "ExecutionTrace"),
    "FailureModeTag": ("evals.framework.storage", "FailureModeTag"),
    "GitMetadata": ("evals.framework.storage", "GitMetadata"),
    "HumanAggregate": ("evals.framework.storage", "HumanAggregate"),
    "HumanReviewEntry": ("evals.framework.storage", "HumanReviewEntry"),
    "IncrementalRunWriter": ("evals.framework.storage", "IncrementalRunWriter"),
    "JudgeCriterionScore": ("evals.framework.storage", "JudgeCriterionScore"),
    "JudgeVsHumanAgreement": ("evals.framework.storage", "JudgeVsHumanAgreement"),
    "LLMJudgeAggregate": ("evals.framework.storage", "LLMJudgeAggregate"),
    "LLMJudgeResult": ("evals.framework.storage", "LLMJudgeResult"),
    "RunAggregates": ("evals.framework.storage", "RunAggregates"),
    "TokenUsage": ("evals.framework.storage", "TokenUsage"),
    "adjudicate_case": ("evals.framework.storage", "adjudicate_case"),
    "adjudicate_human_verdicts": ("evals.framework.storage", "adjudicate_human_verdicts"),
    "atomic_write_json": ("evals.framework.storage", "atomic_write_json"),
    "capture_environment_metadata": ("evals.framework.storage", "capture_environment_metadata"),
    "capture_git_metadata": ("evals.framework.storage", "capture_git_metadata"),
    "compute_file_sha256": ("evals.framework.storage", "compute_file_sha256"),
    "compute_run_aggregates": ("evals.framework.storage", "compute_run_aggregates"),
    "diff_against_baseline": ("evals.framework.storage", "diff_against_baseline"),
    "fingerprint_dataset": ("evals.framework.storage", "fingerprint_dataset"),
    "generate_run_id": ("evals.framework.storage", "generate_run_id"),
    "load_run_artifact": ("evals.framework.storage", "load_run_artifact"),
    "refresh_case_adjudications": ("evals.framework.storage", "refresh_case_adjudications"),
    "save_run_artifact": ("evals.framework.storage", "save_run_artifact"),
    # LLM Judge
    "RUBRIC_REGISTRY": ("evals.framework.llm_judge", "RUBRIC_REGISTRY"),
    "JudgeConfig": ("evals.framework.llm_judge", "JudgeConfig"),
    "LLMJudge": ("evals.framework.llm_judge", "LLMJudge"),
    "PairwiseComparisonResult": ("evals.framework.llm_judge", "PairwiseComparisonResult"),
    "RubricCriterionSpec": ("evals.framework.llm_judge", "RubricCriterionSpec"),
    "RubricDefinition": ("evals.framework.llm_judge", "RubricDefinition"),
    "detect_same_model_family": ("evals.framework.llm_judge", "detect_same_model_family"),
    "estimate_judge_cost_usd": ("evals.framework.llm_judge", "estimate_judge_cost_usd"),
    "get_rubric": ("evals.framework.llm_judge", "get_rubric"),
    # Human Review
    "export_human_review_queue": ("evals.framework.human_review", "export_human_review_queue"),
    "load_human_reviews": ("evals.framework.human_review", "load_human_reviews"),
    "merge_human_reviews": ("evals.framework.human_review", "merge_human_reviews"),
    # Calibration
    "COHEN_KAPPA_MIN": ("evals.framework.calibration", "COHEN_KAPPA_MIN"),
    "HALLUCINATION_RECALL_MIN": ("evals.framework.calibration", "HALLUCINATION_RECALL_MIN"),
    "MAX_ABS_SCORE_BIAS": ("evals.framework.calibration", "MAX_ABS_SCORE_BIAS"),
    "PASS_FAIL_AGREEMENT_MIN": ("evals.framework.calibration", "PASS_FAIL_AGREEMENT_MIN"),
    "SPEARMAN_RHO_MIN": ("evals.framework.calibration", "SPEARMAN_RHO_MIN"),
    "WEIGHTED_KAPPA_MIN": ("evals.framework.calibration", "WEIGHTED_KAPPA_MIN"),
    "cohen_kappa": ("evals.framework.calibration", "cohen_kappa"),
    "compute_judge_vs_human_agreement": (
        "evals.framework.calibration",
        "compute_judge_vs_human_agreement",
    ),
    "hallucination_recall_vs_human": (
        "evals.framework.calibration",
        "hallucination_recall_vs_human",
    ),
    "mean_score_bias": ("evals.framework.calibration", "mean_score_bias"),
    "pass_fail_agreement": ("evals.framework.calibration", "pass_fail_agreement"),
    "spearman_rho": ("evals.framework.calibration", "spearman_rho"),
    "weighted_kappa": ("evals.framework.calibration", "weighted_kappa"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
