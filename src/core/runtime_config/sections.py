from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.settings import Settings, settings as default_settings


class RiskTier(str, Enum):
    """Governance risk tier for a Tier 1 runtime configuration section."""

    STANDARD = "STANDARD"
    HIGH_IMPACT = "HIGH_IMPACT"


class ConfigSource(str, Enum):
    """Resolution provenance for an effective Tier 1 field value."""

    DB = "DB"
    TIER_0_ENV = "TIER_0_ENV"
    TIER_MINUS_1_DEFAULT = "TIER_MINUS_1_DEFAULT"


def deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``patch`` onto a copy of ``base`` (dicts merge, scalars/lists replace)."""
    merged: dict[str, Any] = dict(base)
    for key, val in patch.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, dict):
            merged[key] = deep_merge_dict(existing, val)
        else:
            merged[key] = val
    return merged


# =============================================================================
# MILESTONE 1 TYPED DOMAIN SECTIONS (Frozen Pydantic v2 Models, Tier -1 Defaults)
# =============================================================================


class ModelsActiveConfig(BaseModel):
    """Unified multimodal primary model, optional fast router model, reranker model, and local discovery."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    main_llm_model: str = Field(
        default="gpt-4o-mini",
        min_length=1,
        max_length=200,
        description="Primary unified multimodal (vision-capable) LLM model ID.",
    )
    router_llm_model: str | None = Field(
        default=None,
        max_length=200,
        description="Optional fast text model for QueryRouter / summarization; falls back to main_llm_model.",
    )
    reranker_model: str = Field(
        default="rerank-v3.5",
        min_length=1,
        max_length=200,
        description="Active cross-encoder reranker model ID.",
    )
    llm_image_delivery: Literal["auto", "base64", "presigned_url"] = Field(
        default="auto",
        description="Image delivery mode for multimodal LLM requests.",
    )
    llm_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = Field(
        default=None,
        description="Optional reasoning_effort kwarg passed to supporting reasoning models.",
    )
    llm_structured_max_tokens_cap: int = Field(
        default=4096,
        ge=1024,
        le=128000,
        description="Upper max_tokens ceiling when retrying truncated structured outputs.",
    )
    auto_detect_local_models: bool = Field(
        default=True,
        description="Auto-probe local keyless LLM servers (/models + Ollama /api/show). Hard-disabled for API/cloud providers.",
    )
    allowed_models: list[str] = Field(
        default_factory=list,
        description="Optional admin-curated allowlist of selectable chat models.",
    )
    blocked_models: list[str] = Field(
        default_factory=list,
        description="Optional denylist of model IDs excluded from user selection.",
    )

    @field_validator("main_llm_model", "reranker_model", mode="before")
    @classmethod
    def _strip_required_model(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("router_llm_model", "llm_reasoning_effort", mode="before")
    @classmethod
    def _strip_optional(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip()
            return cleaned or None
        return v

    @field_validator("allowed_models", "blocked_models", mode="before")
    @classmethod
    def _normalize_model_list(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("Model list must be a list of strings.")
        seen: set[str] = set()
        result: list[str] = []
        for item in v:
            cleaned = str(item).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result

    @model_validator(mode="after")
    def _validate_main_not_blocked(self) -> ModelsActiveConfig:
        if self.main_llm_model in set(self.blocked_models):
            raise ValueError(
                f"main_llm_model '{self.main_llm_model}' cannot appear in blocked_models."
            )
        return self

    @property
    def resolved_router_model(self) -> str:
        return (self.router_llm_model or "").strip() or self.main_llm_model


class ModelRate(BaseModel):
    """Per-model token pricing rates in USD per 1M tokens (strict Decimal)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_per_1m: Decimal = Field(
        ...,
        ge=Decimal("0"),
        description="Prompt token cost per 1M tokens (USD, Decimal).",
    )
    completion_per_1m: Decimal = Field(
        ...,
        ge=Decimal("0"),
        description="Completion token cost per 1M tokens (USD, Decimal).",
    )


class PricingModelsConfig(BaseModel):
    """Token cost accounting rates (strict Decimal, never float)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_prompt_rate_per_1m: Decimal = Field(
        default=Decimal("0.150000"),
        ge=Decimal("0"),
        description="Fallback prompt rate per 1M tokens when model is not in overrides.",
    )
    default_completion_rate_per_1m: Decimal = Field(
        default=Decimal("0.600000"),
        ge=Decimal("0"),
        description="Fallback completion rate per 1M tokens when model is not in overrides.",
    )
    overrides: dict[str, ModelRate] = Field(
        default_factory=dict,
        description="Per-model pricing table keyed by exact model ID.",
    )

    def rate_for(self, model_name: str | None) -> tuple[Decimal, Decimal]:
        """Return ``(prompt_per_1m, completion_per_1m)`` for ``model_name``."""
        cleaned = (model_name or "").strip()
        if cleaned:
            direct = self.overrides.get(cleaned)
            if direct is not None:
                return direct.prompt_per_1m, direct.completion_per_1m
            lowered = cleaned.lower()
            for key, rate in self.overrides.items():
                if key.lower() == lowered:
                    return rate.prompt_per_1m, rate.completion_per_1m
        return self.default_prompt_rate_per_1m, self.default_completion_rate_per_1m


class RagRetrievalConfig(BaseModel):
    """Hybrid Dense + BM25 RRF fusion weights and recall defaults across docs, memory, and MCP tools."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_rrf_k: int = Field(default=60, ge=1, le=1000)
    doc_rrf_dense_weight: float = Field(default=1.3, gt=0.0, le=100.0)
    doc_rrf_sparse_weight: float = Field(default=0.7, ge=0.0, le=100.0)
    doc_default_top_k: int = Field(default=20, ge=1, le=200)
    doc_default_prefetch_limit: int = Field(default=60, ge=1, le=500)

    memory_rrf_k: int = Field(default=60, ge=1, le=1000)
    memory_rrf_dense_weight: float = Field(default=1.3, gt=0.0, le=100.0)
    memory_rrf_sparse_weight: float = Field(default=0.7, ge=0.0, le=100.0)

    mcp_tool_rrf_k: int = Field(default=60, ge=1, le=1000)
    mcp_tool_rrf_dense_weight: float = Field(default=1.3, gt=0.0, le=100.0)
    mcp_tool_rrf_sparse_weight: float = Field(default=0.7, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_prefetch_ge_top_k(self) -> RagRetrievalConfig:
        if self.doc_default_prefetch_limit < self.doc_default_top_k:
            raise ValueError(
                "doc_default_prefetch_limit must be greater than or equal to doc_default_top_k."
            )
        return self


class RagRerankerConfig(BaseModel):
    """Two-Anchor reranker score pruning and Corrective RAG (CRAG) thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_score: float = Field(default=0.30, ge=0.0, le=1.0)
    relative_ratio: float = Field(default=0.50, ge=0.0, le=1.0)
    default_max_k: int = Field(default=8, ge=1, le=100)
    default_token_budget: int = Field(default=3000, ge=256, le=64000)
    timeout_sec: float = Field(default=30.0, gt=0.0, le=300.0)

    crag_min_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    crag_max_rewrites: int = Field(default=1, ge=0, le=5)
    crag_rewrite_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    crag_rewrite_max_tokens: int = Field(default=300, ge=32, le=4096)
    crag_rewrite_timeout_sec: float = Field(default=15.0, gt=0.0, le=120.0)
    crag_soft_fallback_k: int = Field(default=3, ge=1, le=50)
    crag_max_concurrency: int = Field(default=3, ge=1, le=20)

    manifest_max_qdrant_scan_points: int = Field(default=60, ge=1, le=500)
    manifest_max_headings_per_doc: int = Field(default=10, ge=1, le=100)


class QueryRouterExecConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=16384)
    timeout_sec: float = Field(default=20.0, gt=0.0, le=300.0)
    min_snapshot_confidence: float = Field(default=0.70, ge=0.0, le=1.0)


class SnapshotExecConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=32768)
    timeout_sec: float = Field(default=20.0, gt=0.0, le=300.0)


class SingleStepExecConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1200, ge=64, le=65536)
    timeout_sec: float = Field(default=45.0, gt=0.0, le=300.0)
    retrieve_top_k: int = Field(default=16, ge=1, le=100)
    rerank_max_k: int = Field(default=8, ge=1, le=50)
    rerank_token_budget: int = Field(default=3000, ge=256, le=64000)
    max_tool_result_chars: int = Field(default=12000, ge=500, le=100000)


class MultiStepExecConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1800, ge=64, le=65536)
    timeout_sec: float = Field(default=60.0, gt=0.0, le=300.0)
    retrieve_top_k_per_query: int = Field(default=10, ge=1, le=100)
    rerank_max_k: int = Field(default=12, ge=1, le=50)
    rerank_token_budget: int = Field(default=5000, ge=256, le=64000)
    max_sub_queries: int = Field(default=3, ge=1, le=10)
    per_step_timeout_sec: float = Field(default=20.0, gt=0.0, le=300.0)


class ChildLabourerExecConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1600, ge=64, le=65536)
    timeout_sec: float = Field(default=45.0, gt=0.0, le=300.0)
    max_observation_items: int = Field(default=12, ge=1, le=100)
    max_chars_per_item: int = Field(default=2200, ge=200, le=50000)


class CoAuthorExecConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_tool_result_chars: int = Field(default=12000, ge=500, le=100000)


class WorkspaceEngagementExecConfig(BaseModel):
    """Zero-shot DeBERTa engagement gate thresholds, labels, and anti-nuisance cooldown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    auto_engage_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    context_window_messages: int = Field(default=3, ge=0, le=10)
    cooldown_sec: float = Field(default=15.0, ge=0.0, le=300.0)
    engage_label: str = Field(
        default="a question or request directed to an AI assistant for help, lookup, or analysis",
        min_length=3,
        max_length=240,
    )
    silent_label: str = Field(
        default="casual conversation or coordination solely between human teammates",
        min_length=3,
        max_length=240,
    )
    hypothesis_template: str = Field(
        default="This message is {}.",
        min_length=3,
        max_length=160,
    )


class RouterExecutionConfig(BaseModel):
    """LLM hyperparameters and retrieval budgets across the 4-tier conversational routers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_router: QueryRouterExecConfig = Field(default_factory=QueryRouterExecConfig)
    snapshot: SnapshotExecConfig = Field(default_factory=SnapshotExecConfig)
    single_step: SingleStepExecConfig = Field(default_factory=SingleStepExecConfig)
    multi_step: MultiStepExecConfig = Field(default_factory=MultiStepExecConfig)
    child_labourer: ChildLabourerExecConfig = Field(default_factory=ChildLabourerExecConfig)
    coauthor: CoAuthorExecConfig = Field(default_factory=CoAuthorExecConfig)
    workspace_engagement: WorkspaceEngagementExecConfig = Field(
        default_factory=WorkspaceEngagementExecConfig
    )


class AgentGuardrailsConfig(BaseModel):
    """ReAct stagnation, cycle caps, HIL approval TTL, and adaptive MCP tool retrieval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stagnation_warn_threshold: int = Field(default=2, ge=1, le=20)
    stagnation_block_threshold: int = Field(default=3, ge=2, le=30)
    soft_cycle_checkpoint: int = Field(default=12, ge=2, le=100)
    graph_recursion_limit: int = Field(default=120, ge=10, le=500)
    hil_approval_ttl_sec: int = Field(default=3600, ge=60, le=86400)
    cowork_autosave_coalesce_sec: int = Field(default=600, ge=10, le=86400)

    mcp_tool_bypass_threshold: int = Field(default=12, ge=0, le=50)
    mcp_tool_retrieval_max_k: int = Field(default=3, ge=1, le=30)
    mcp_tool_retrieval_min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    mcp_tool_recall_top_k: int = Field(default=12, ge=1, le=100)
    mcp_tool_token_budget: int = Field(default=4000, ge=256, le=64000)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> AgentGuardrailsConfig:
        if self.stagnation_warn_threshold >= self.stagnation_block_threshold:
            raise ValueError(
                "stagnation_warn_threshold must be strictly less than stagnation_block_threshold."
            )
        if self.graph_recursion_limit <= self.soft_cycle_checkpoint:
            raise ValueError(
                "graph_recursion_limit must be greater than soft_cycle_checkpoint."
            )
        if self.mcp_tool_recall_top_k < self.mcp_tool_retrieval_max_k:
            raise ValueError(
                "mcp_tool_recall_top_k must be greater than or equal to mcp_tool_retrieval_max_k."
            )
        return self


class FeaturesTogglesConfig(BaseModel):
    """Runtime feature toggles, upload/attachment limits, and native web search controls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reranker_enabled: bool = Field(default=True)
    crag_enabled: bool = Field(default=True)
    web_search_enabled: bool = Field(default=True)

    max_file_size_bytes: int = Field(default=52_428_800, ge=1024, le=524_288_000)
    attachment_inline_max_tokens: int = Field(default=6000, ge=256, le=128000)
    attachment_small_doc_inline_max_tokens: int = Field(default=4000, ge=256, le=128000)
    attachment_max_image_bytes: int = Field(default=10_485_760, ge=1024, le=52_428_800)
    attachment_max_image_dimension: int = Field(default=2048, ge=256, le=8192)
    attachment_scanned_pdf_min_chars: int = Field(default=40, ge=0, le=2000)
    attachment_scanned_pdf_max_preview_pages: int = Field(default=3, ge=1, le=20)
    attachment_csv_preview_max_rows: int = Field(default=30, ge=1, le=500)
    attachment_csv_full_max_rows: int = Field(default=80, ge=1, le=2000)
    attachment_xlsx_preview_max_rows: int = Field(default=25, ge=1, le=500)
    attachment_xlsx_max_sheets: int = Field(default=4, ge=1, le=50)

    web_search_region: str = Field(default="wt-wt", min_length=1, max_length=32)
    web_search_safesearch: Literal["on", "moderate", "off"] = Field(default="moderate")
    web_request_timeout_sec: float = Field(default=12.0, gt=0.0, le=120.0)
    web_offline_cooldown_sec: int = Field(default=300, ge=0, le=86400)
    web_scrape_max_chars: int = Field(default=12000, ge=500, le=200000)
    web_scrape_max_bytes: int = Field(default=2_000_000, ge=4096, le=20_000_000)

    @model_validator(mode="after")
    def _validate_limits(self) -> FeaturesTogglesConfig:
        if self.attachment_csv_full_max_rows < self.attachment_csv_preview_max_rows:
            raise ValueError(
                "attachment_csv_full_max_rows must be >= attachment_csv_preview_max_rows."
            )
        if self.attachment_inline_max_tokens < self.attachment_small_doc_inline_max_tokens:
            raise ValueError(
                "attachment_inline_max_tokens must be >= attachment_small_doc_inline_max_tokens."
            )
        return self


# =============================================================================
# MILESTONE 2 TYPED DOMAIN SECTIONS (Exact Tested Tier -1 Defaults)
# =============================================================================


class MemoryPruneBudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_k: int = Field(ge=1, le=50)
    min_score: float = Field(ge=0.0, le=1.0)
    relative_ratio: float = Field(ge=0.0, le=1.0)
    token_budget: int = Field(ge=64, le=32000)


class MemoryConfig(BaseModel):
    """Conversational memory topic drift hysteresis, pruning budgets, compaction, and summarizer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_sticky_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    return_topic_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    return_margin: float = Field(default=0.08, ge=0.0, le=1.0)
    dedup_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    default_max_brief_tokens: int = Field(default=1500, ge=100, le=8000)

    topic_prune: MemoryPruneBudgetConfig = Field(
        default_factory=lambda: MemoryPruneBudgetConfig(
            max_k=2,
            min_score=0.45,
            relative_ratio=0.65,
            token_budget=3500,
        )
    )
    turn_prune: MemoryPruneBudgetConfig = Field(
        default_factory=lambda: MemoryPruneBudgetConfig(
            max_k=5,
            min_score=0.35,
            relative_ratio=0.55,
            token_budget=300,
        )
    )
    recent_turns_limit: int = Field(default=3, ge=1, le=20)
    cold_archive_turn_gap: int = Field(default=50, ge=5, le=1000)
    compaction_token_threshold: int = Field(default=4000, ge=200, le=32000)
    global_memory_token_budget: int = Field(default=450, ge=100, le=4000)
    folder_memory_token_budget: int = Field(default=600, ge=100, le=4000)
    workspace_memory_token_budget: int = Field(default=800, ge=100, le=4000)
    drift_flush_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    topic_candidate_limit: int = Field(default=4, ge=1, le=20)
    turn_candidate_limit: int = Field(default=10, ge=1, le=50)
    max_uncompacted_batch: int = Field(default=40, ge=1, le=100)

    summarizer_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    summarizer_max_tokens: int = Field(default=2500, ge=256, le=32768)
    summarizer_timeout_sec: float = Field(default=45.0, gt=0.0, le=300.0)
    lock_retry_attempts: int = Field(default=3, ge=1, le=20)
    lock_retry_delay_sec: float = Field(default=0.25, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _validate_hysteresis(self) -> MemoryConfig:
        if self.active_sticky_threshold <= self.return_topic_threshold:
            raise ValueError(
                "active_sticky_threshold must be strictly greater than return_topic_threshold."
            )
        return self


class RagChunkingConfig(BaseModel):
    """Document chunking sizes/overlaps, ingestion concurrency, and deduplication scoring weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pdf_max_tokens: int = Field(default=512, ge=64, le=8192)
    pdf_merge_peers: bool = Field(default=True)
    pdf_image_scale: float = Field(default=2.0, gt=0.2, le=6.0)

    md_chunk_size: int = Field(default=450, ge=64, le=8192)
    md_chunk_overlap: int = Field(default=50, ge=0, le=4096)

    txt_chunk_size: int = Field(default=450, ge=64, le=8192)
    txt_chunk_overlap: int = Field(default=50, ge=0, le=4096)
    txt_buffer_size: int = Field(default=1, ge=1, le=10)
    txt_breakpoint_percentile_threshold: int = Field(default=95, ge=50, le=99)

    code_chunk_lines: int = Field(default=40, ge=5, le=500)
    code_chunk_lines_overlap: int = Field(default=15, ge=0, le=250)
    code_max_chars: int = Field(default=1500, ge=200, le=20000)
    code_chunk_size: int = Field(default=450, ge=64, le=8192)
    code_chunk_overlap: int = Field(default=50, ge=0, le=4096)

    tabular_max_tokens: int = Field(default=512, ge=64, le=8192)
    tabular_small_table_row_limit: int = Field(default=25, ge=1, le=500)

    image_caption_max_concurrency: int = Field(default=5, ge=1, le=32)
    image_caption_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    image_min_px: int = Field(default=100, ge=16, le=2048)
    image_max_ratio: float = Field(default=10.0, ge=1.0, le=50.0)

    embedder_max_concurrency: int = Field(default=5, ge=1, le=32)
    embedder_batch_size: int = Field(default=32, ge=1, le=256)

    dedup_similarity_threshold: float = Field(default=80.0, ge=0.0, le=100.0)
    dedup_sample_size: int = Field(default=8, ge=1, le=50)
    dedup_vector_weight: float = Field(default=80.0, ge=0.0, le=100.0)
    dedup_filename_weight: float = Field(default=15.0, ge=0.0, le=100.0)
    dedup_uploader_weight: float = Field(default=5.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_chunking_and_dedup(self) -> RagChunkingConfig:
        if self.md_chunk_overlap >= self.md_chunk_size:
            raise ValueError("md_chunk_overlap must be strictly less than md_chunk_size.")
        if self.txt_chunk_overlap >= self.txt_chunk_size:
            raise ValueError("txt_chunk_overlap must be strictly less than txt_chunk_size.")
        if self.code_chunk_lines_overlap >= self.code_chunk_lines:
            raise ValueError(
                "code_chunk_lines_overlap must be strictly less than code_chunk_lines."
            )
        if self.code_chunk_overlap >= self.code_chunk_size:
            raise ValueError("code_chunk_overlap must be strictly less than code_chunk_size.")
        total_weight = (
            self.dedup_vector_weight
            + self.dedup_filename_weight
            + self.dedup_uploader_weight
        )
        if abs(total_weight - 100.0) > 0.01:
            raise ValueError(
                f"Dedup weights must sum to 100.0 (got {total_weight:.2f})."
            )
        return self


class McpGuardrailsConfig(BaseModel):
    """Input/output guardrail ceilings for built-in FastMCP tools."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    duckdb_max_rows: int = Field(default=100, ge=1, le=5000)
    duckdb_max_query_length: int = Field(default=4000, ge=100, le=50000)

    vision_max_question_length: int = Field(default=1000, ge=50, le=10000)
    vision_max_tokens: int = Field(default=500, ge=64, le=8192)
    vision_timeout_sec: float = Field(default=30.0, gt=0.0, le=300.0)
    vision_max_image_bytes: int = Field(default=10_485_760, ge=1024, le=52_428_800)

    retrieval_max_query_length: int = Field(default=500, ge=32, le=5000)
    retrieval_max_top_k: int = Field(default=6, ge=1, le=50)

    memory_max_turns: int = Field(default=3, ge=1, le=20)
    memory_max_id_length: int = Field(default=128, ge=16, le=512)


class CacheTtlsConfig(BaseModel):
    """Redis TTLs, auth lockout windows, and real-time SSE/CoWork buffer caps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    memory_hot_cache_ttl_sec: int = Field(default=86400, ge=60, le=604800)
    memory_write_lock_ttl_sec: int = Field(default=30, ge=5, le=600)
    attachment_preview_cache_ttl_sec: int = Field(default=900, ge=30, le=86400)
    doc_manifest_cache_ttl_sec: int = Field(default=3600, ge=60, le=86400)

    failed_login_window_sec: int = Field(default=900, ge=60, le=86400)
    failed_login_max_attempts: int = Field(default=5, ge=1, le=50)

    sse_max_in_memory_events: int = Field(default=2000, ge=100, le=50000)
    sse_redis_stream_maxlen: int = Field(default=1000, ge=100, le=50000)
    sse_redis_stream_ttl_sec: int = Field(default=900, ge=60, le=86400)
    sse_completed_retention_sec: float = Field(default=300.0, ge=10.0, le=86400.0)
    sse_heartbeat_sec: float = Field(default=15.0, ge=1.0, le=120.0)

    cowork_max_buffered_yjs_updates: int = Field(default=128, ge=16, le=4096)
    cowork_max_ws_binary_frame_bytes: int = Field(default=2_097_152, ge=4096, le=20_971_520)
    cowork_live_draft_flush_interval_sec: float = Field(default=0.3, ge=0.05, le=10.0)


class RateLimitsConfig(BaseModel):
    """Default IP/user rate-limit ceilings and dynamic scaling multiplier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_ip_max_requests: int = Field(default=10, ge=1, le=10000)
    default_ip_window_sec: int = Field(default=60, ge=1, le=3600)
    default_user_max_requests: int = Field(default=30, ge=1, le=10000)
    default_user_window_sec: int = Field(default=60, ge=1, le=3600)
    global_multiplier: float = Field(
        default=1.0,
        ge=0.1,
        le=20.0,
        description="Dynamic multiplier applied to route rate-limit max_requests (1.0 = exact default).",
    )


class RuntimeConfigBundle(BaseModel):
    """Complete immutable snapshot of all active Tier 1 runtime configuration sections."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    models_active: ModelsActiveConfig = Field(default_factory=ModelsActiveConfig)
    pricing_models: PricingModelsConfig = Field(default_factory=PricingModelsConfig)
    rag_retrieval: RagRetrievalConfig = Field(default_factory=RagRetrievalConfig)
    rag_reranker: RagRerankerConfig = Field(default_factory=RagRerankerConfig)
    router_execution: RouterExecutionConfig = Field(default_factory=RouterExecutionConfig)
    agent_guardrails: AgentGuardrailsConfig = Field(default_factory=AgentGuardrailsConfig)
    features_toggles: FeaturesTogglesConfig = Field(default_factory=FeaturesTogglesConfig)
    memory_config: MemoryConfig = Field(default_factory=MemoryConfig)
    rag_chunking: RagChunkingConfig = Field(default_factory=RagChunkingConfig)
    mcp_guardrails: McpGuardrailsConfig = Field(default_factory=McpGuardrailsConfig)
    cache_ttls: CacheTtlsConfig = Field(default_factory=CacheTtlsConfig)
    rate_limits: RateLimitsConfig = Field(default_factory=RateLimitsConfig)


@dataclass(frozen=True)
class SectionDescriptor:
    """Registry entry connecting a dotted section key to its Pydantic schema and Tier 0 bridge."""

    key: str
    attr_name: str
    model_cls: type[BaseModel]
    risk_tier: RiskTier
    description: str
    # Maps section field_name -> Settings attribute name ONLY for explicitly bridged Tier 0 keys (D19).
    tier0_bridged_fields: dict[str, str]


SECTION_REGISTRY: dict[str, SectionDescriptor] = {
    "models.active": SectionDescriptor(
        key="models.active",
        attr_name="models_active",
        model_cls=ModelsActiveConfig,
        risk_tier=RiskTier.HIGH_IMPACT,
        description="Unified multimodal primary LLM, optional router LLM, reranker model, image delivery, and local model discovery.",
        tier0_bridged_fields={
            "main_llm_model": "MAIN_LLM_MODEL_NAME",
            "router_llm_model": "ROUTER_LLM_MODEL_NAME",
            "reranker_model": "RERANKER_MODEL_MODEL_NAME",
            "llm_image_delivery": "LLM_IMAGE_DELIVERY",
            "llm_reasoning_effort": "LLM_REASONING_EFFORT",
        },
    ),
    "pricing.models": SectionDescriptor(
        key="pricing.models",
        attr_name="pricing_models",
        model_cls=PricingModelsConfig,
        risk_tier=RiskTier.STANDARD,
        description="Per-model and fallback USD token pricing rates per 1M tokens (strict Decimal).",
        tier0_bridged_fields={},
    ),
    "rag.retrieval": SectionDescriptor(
        key="rag.retrieval",
        attr_name="rag_retrieval",
        model_cls=RagRetrievalConfig,
        risk_tier=RiskTier.STANDARD,
        description="Hybrid dense/sparse RRF fusion weights and recall defaults across documents, memory, and MCP tools.",
        tier0_bridged_fields={},
    ),
    "rag.reranker": SectionDescriptor(
        key="rag.reranker",
        attr_name="rag_reranker",
        model_cls=RagRerankerConfig,
        risk_tier=RiskTier.STANDARD,
        description="Two-Anchor reranker score pruning and Corrective RAG (CRAG) thresholds.",
        tier0_bridged_fields={},
    ),
    "router.execution": SectionDescriptor(
        key="router.execution",
        attr_name="router_execution",
        model_cls=RouterExecutionConfig,
        risk_tier=RiskTier.STANDARD,
        description="LLM temperatures, token budgets, timeouts, and retrieval caps across conversational routers.",
        tier0_bridged_fields={},
    ),
    "agent.guardrails": SectionDescriptor(
        key="agent.guardrails",
        attr_name="agent_guardrails",
        model_cls=AgentGuardrailsConfig,
        risk_tier=RiskTier.STANDARD,
        description="ReAct stagnation thresholds, recursion limits, HIL approval TTL, and adaptive MCP tool retrieval.",
        tier0_bridged_fields={},
    ),
    "features.toggles": SectionDescriptor(
        key="features.toggles",
        attr_name="features_toggles",
        model_cls=FeaturesTogglesConfig,
        risk_tier=RiskTier.HIGH_IMPACT,
        description="Runtime feature kill-switches, upload/attachment limits, and native web search controls.",
        tier0_bridged_fields={
            "reranker_enabled": "RERANKER_ENABLED",
            "web_search_enabled": "ENABLE_WEB_SEARCH",
        },
    ),
    "memory.config": SectionDescriptor(
        key="memory.config",
        attr_name="memory_config",
        model_cls=MemoryConfig,
        risk_tier=RiskTier.STANDARD,
        description="Conversational memory topic drift hysteresis, pruning budgets, compaction thresholds, and summarizer settings.",
        tier0_bridged_fields={},
    ),
    "rag.chunking": SectionDescriptor(
        key="rag.chunking",
        attr_name="rag_chunking",
        model_cls=RagChunkingConfig,
        risk_tier=RiskTier.STANDARD,
        description="Document chunking sizes/overlaps, ingestion concurrency, and deduplication scoring weights.",
        tier0_bridged_fields={},
    ),
    "mcp.guardrails": SectionDescriptor(
        key="mcp.guardrails",
        attr_name="mcp_guardrails",
        model_cls=McpGuardrailsConfig,
        risk_tier=RiskTier.STANDARD,
        description="Input/output guardrail limits for built-in FastMCP SQL, vision, retrieval, and memory tools.",
        tier0_bridged_fields={},
    ),
    "cache.ttls": SectionDescriptor(
        key="cache.ttls",
        attr_name="cache_ttls",
        model_cls=CacheTtlsConfig,
        risk_tier=RiskTier.STANDARD,
        description="Redis cache TTLs, auth lockout windows, and real-time SSE/CoWork buffer limits.",
        tier0_bridged_fields={},
    ),
    "rate.limits": SectionDescriptor(
        key="rate.limits",
        attr_name="rate_limits",
        model_cls=RateLimitsConfig,
        risk_tier=RiskTier.HIGH_IMPACT,
        description="Default IP/user rate-limit ceilings and dynamic route scaling multiplier.",
        tier0_bridged_fields={},
    ),
}


def resolve_section_with_provenance(
    descriptor: SectionDescriptor,
    db_override: dict[str, Any] | None = None,
    *,
    env_settings: Settings | None = None,
) -> tuple[BaseModel, dict[str, ConfigSource]]:
    """Resolve a single section following strict D19 precedence:
    ``Tier 1 DB Override > Tier 0 .env (bridged keys only) > Tier -1 Tested Code Default``.

    Returns ``(validated_model, field_provenance_map)``.
    """
    active_env = env_settings if env_settings is not None else default_settings
    tier_minus_1_defaults = descriptor.model_cls().model_dump(mode="python")
    provenance: dict[str, ConfigSource] = {
        field_name: ConfigSource.TIER_MINUS_1_DEFAULT
        for field_name in tier_minus_1_defaults
    }

    merged: dict[str, Any] = dict(tier_minus_1_defaults)

    # Layer 1: Tier 0 .env fallback ONLY for explicitly bridged keys (D18 + D19)
    for field_name, env_attr in descriptor.tier0_bridged_fields.items():
        if hasattr(active_env, env_attr):
            env_val = getattr(active_env, env_attr)
            if env_val is not None and env_val != tier_minus_1_defaults.get(field_name):
                merged[field_name] = env_val
                provenance[field_name] = ConfigSource.TIER_0_ENV
            elif env_attr in active_env.model_fields_set and env_val is not None:
                merged[field_name] = env_val
                provenance[field_name] = ConfigSource.TIER_0_ENV

    # Layer 2: Tier 1 DB override wins over Tier 0 .env and Tier -1 defaults
    if db_override:
        merged = deep_merge_dict(merged, db_override)
        for field_name in db_override:
            if field_name in provenance:
                provenance[field_name] = ConfigSource.DB

    validated = descriptor.model_cls.model_validate(merged)
    return validated, provenance


def build_runtime_bundle(
    db_overrides: dict[str, dict[str, Any]] | None = None,
    *,
    env_settings: Settings | None = None,
) -> tuple[RuntimeConfigBundle, dict[str, dict[str, ConfigSource]]]:
    """Build a validated ``RuntimeConfigBundle`` and per-section field provenance map."""
    overrides = db_overrides or {}
    section_values: dict[str, BaseModel] = {}
    all_provenance: dict[str, dict[str, ConfigSource]] = {}

    for key, descriptor in SECTION_REGISTRY.items():
        model_obj, prov = resolve_section_with_provenance(
            descriptor,
            overrides.get(key),
            env_settings=env_settings,
        )
        section_values[descriptor.attr_name] = model_obj
        all_provenance[key] = prov

    bundle = RuntimeConfigBundle(**section_values)
    return bundle, all_provenance
