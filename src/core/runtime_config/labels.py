from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SectionDisplayMeta:
    """Human-readable presentation metadata for a Tier 1 configuration section."""

    label: str
    category: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class FieldDisplayMeta:
    """Human-readable presentation metadata for an individual configuration field."""

    label: str
    description: str | None = None
    tag: str | None = None
    unit: str | None = None


RISK_TIER_LABELS: dict[str, str] = {
    "STANDARD": "Standard",
    "HIGH_IMPACT": "High Impact",
}

CONFIG_SOURCE_LABELS: dict[str, str] = {
    "DB": "Custom Override",
    "TIER_0_ENV": "Environment (.env)",
    "TIER_MINUS_1_DEFAULT": "Default",
}

TIER_0_GROUP_LABELS: dict[str, str] = {
    "core": "Core Application",
    "capabilities": "Enabled Services",
    "security": "Security & Authentication",
    "mcp": "Tool Registry",
    "llm": "AI Model Provider",
    "embeddings": "Embeddings & Vector Index",
    "rag_infra": "Document Processing",
    "reranker": "Reranker Provider",
    "postgres": "PostgreSQL Database",
    "qdrant": "Qdrant Vector Database",
    "s3": "Object Storage (S3)",
    "duckdb": "Tabular Analytics (DuckDB)",
    "redis": "Redis Cache & Pub/Sub",
}

SECTION_DISPLAY_META: dict[str, SectionDisplayMeta] = {
    "models.active": SectionDisplayMeta(
        label="AI Models & Vision",
        category="AI & Models",
        tags=("Models", "Vision", "Routing"),
    ),
    "pricing.models": SectionDisplayMeta(
        label="Model Cost & Token Pricing",
        category="AI & Models",
        tags=("Billing", "Pricing", "Tokens"),
    ),
    "router.execution": SectionDisplayMeta(
        label="Response Speed & Reasoning Budgets",
        category="AI & Models",
        tags=("Temperature", "Tokens", "Timeouts"),
    ),
    "rag.retrieval": SectionDisplayMeta(
        label="Document & Memory Search Weights",
        category="Knowledge & Search",
        tags=("Search", "Hybrid Ranking", "Recall"),
    ),
    "rag.reranker": SectionDisplayMeta(
        label="Result Reranking & Query Refinement",
        category="Knowledge & Search",
        tags=("Reranker", "Relevance", "Query Rewrite"),
    ),
    "rag.chunking": SectionDisplayMeta(
        label="Document Parsing & Chunking",
        category="Knowledge & Search",
        tags=("Ingestion", "PDF", "Deduplication"),
    ),
    "agent.guardrails": SectionDisplayMeta(
        label="Agent Safety & Tool Limits",
        category="Agents & Safety",
        tags=("Guardrails", "Approvals", "Tools"),
    ),
    "mcp.guardrails": SectionDisplayMeta(
        label="Built-in Tool Safety Caps",
        category="Agents & Safety",
        tags=("SQL", "Vision", "Tools"),
    ),
    "memory.config": SectionDisplayMeta(
        label="Conversation Memory & Summaries",
        category="Agents & Safety",
        tags=("Memory", "Topics", "Compaction"),
    ),
    "features.toggles": SectionDisplayMeta(
        label="Features, Uploads & Web Search",
        category="Features & Limits",
        tags=("Feature Flags", "Uploads", "Web Search"),
    ),
    "cache.ttls": SectionDisplayMeta(
        label="Caching, Live Streams & Lockouts",
        category="Platform & Performance",
        tags=("Cache", "Streaming", "Lockout"),
    ),
    "rate.limits": SectionDisplayMeta(
        label="API Rate Limits",
        category="Platform & Performance",
        tags=("Rate Limiting", "Traffic", "Protection"),
    ),
}

# Human-authored labels, tags, units, and descriptions for Tier 1 fields & nested blocks.
FIELD_DISPLAY_META: dict[str, FieldDisplayMeta] = {
    # models.active
    "main_llm_model": FieldDisplayMeta(
        label="Primary AI Model (Vision-Capable)",
        description="Main multimodal AI model used for chat responses and image understanding.",
        tag="Primary Model",
    ),
    "router_llm_model": FieldDisplayMeta(
        label="Fast Routing & Summary Model",
        description="Optional faster text model for routing and summaries. Falls back to the Primary AI Model when blank.",
        tag="Fast Model",
    ),
    "reranker_model": FieldDisplayMeta(
        label="Search Reranker Model",
        description="Cross-encoder model used to score and rank retrieved document passages.",
        tag="Reranker",
    ),
    "llm_image_delivery": FieldDisplayMeta(
        label="Image Delivery Mode",
        description="How images are sent to the AI model: automatic, inline Base64, or temporary signed URL.",
        tag="Vision",
    ),
    "llm_reasoning_effort": FieldDisplayMeta(
        label="Reasoning Effort",
        description="Optional reasoning depth for supported models (None, Minimal, Low, Medium, or High).",
        tag="Reasoning",
    ),
    "llm_structured_max_tokens_cap": FieldDisplayMeta(
        label="Structured Output Token Cap",
        description="Maximum token ceiling when retrying truncated structured JSON outputs.",
        tag="Output Limits",
        unit="tokens",
    ),
    "auto_detect_local_models": FieldDisplayMeta(
        label="Auto-Detect Local Models",
        description="Automatically discover vision-capable models on local keyless servers (Ollama, vLLM, llama.cpp). Disabled for cloud API providers.",
        tag="Local Discovery",
    ),
    "allowed_models": FieldDisplayMeta(
        label="Allowed Chat Models",
        description="Optional curated list of model IDs users are allowed to pick in chat.",
        tag="Model Access",
    ),
    "blocked_models": FieldDisplayMeta(
        label="Blocked Chat Models",
        description="Optional list of model IDs hidden from user selection.",
        tag="Model Access",
    ),
    # pricing.models
    "default_prompt_rate_per_1m": FieldDisplayMeta(
        label="Default Input Cost (per 1M Tokens)",
        description="Fallback USD cost per 1 million prompt tokens when a model has no custom pricing entry.",
        tag="Fallback Pricing",
        unit="USD / 1M tokens",
    ),
    "default_completion_rate_per_1m": FieldDisplayMeta(
        label="Default Output Cost (per 1M Tokens)",
        description="Fallback USD cost per 1 million completion tokens when a model has no custom pricing entry.",
        tag="Fallback Pricing",
        unit="USD / 1M tokens",
    ),
    "overrides": FieldDisplayMeta(
        label="Per-Model Pricing Table",
        description="Custom input and output USD rates per 1 million tokens, keyed by model ID.",
        tag="Custom Rates",
    ),
    "prompt_per_1m": FieldDisplayMeta(
        label="Input Cost (per 1M Tokens)",
        description="Prompt token cost in USD per 1 million tokens.",
        unit="USD / 1M tokens",
    ),
    "completion_per_1m": FieldDisplayMeta(
        label="Output Cost (per 1M Tokens)",
        description="Completion token cost in USD per 1 million tokens.",
        unit="USD / 1M tokens",
    ),
    # rag.retrieval
    "doc_rrf_k": FieldDisplayMeta(
        label="Document Rank Fusion Constant (k)",
        description="Smoothing constant used when blending semantic and keyword document rankings.",
        tag="Document Search",
    ),
    "doc_rrf_dense_weight": FieldDisplayMeta(
        label="Document Semantic Search Weight",
        description="Relative weight given to vector meaning matches when searching documents.",
        tag="Document Search",
    ),
    "doc_rrf_sparse_weight": FieldDisplayMeta(
        label="Document Keyword Search Weight",
        description="Relative weight given to exact keyword (BM25) matches when searching documents.",
        tag="Document Search",
    ),
    "doc_default_top_k": FieldDisplayMeta(
        label="Default Document Search Results",
        description="Default number of candidate document passages returned before reranking.",
        tag="Document Search",
        unit="passages",
    ),
    "doc_default_prefetch_limit": FieldDisplayMeta(
        label="Document Candidate Prefetch Pool",
        description="Number of candidates prefetched per vector channel before hybrid fusion.",
        tag="Document Search",
        unit="candidates",
    ),
    "memory_rrf_k": FieldDisplayMeta(
        label="Memory Rank Fusion Constant (k)",
        description="Smoothing constant for blending semantic and keyword conversation memory search.",
        tag="Memory Search",
    ),
    "memory_rrf_dense_weight": FieldDisplayMeta(
        label="Memory Semantic Search Weight",
        description="Relative weight given to semantic similarity in conversation memory search.",
        tag="Memory Search",
    ),
    "memory_rrf_sparse_weight": FieldDisplayMeta(
        label="Memory Keyword Search Weight",
        description="Relative weight given to exact keyword matches in conversation memory search.",
        tag="Memory Search",
    ),
    "mcp_tool_rrf_k": FieldDisplayMeta(
        label="Tool Discovery Fusion Constant (k)",
        description="Smoothing constant for hybrid semantic + keyword MCP tool discovery.",
        tag="Tool Discovery",
    ),
    "mcp_tool_rrf_dense_weight": FieldDisplayMeta(
        label="Tool Semantic Discovery Weight",
        description="Relative weight given to semantic intent matching when selecting tools.",
        tag="Tool Discovery",
    ),
    "mcp_tool_rrf_sparse_weight": FieldDisplayMeta(
        label="Tool Keyword Discovery Weight",
        description="Relative weight given to exact keyword matching when selecting tools.",
        tag="Tool Discovery",
    ),
    # rag.reranker
    "min_score": FieldDisplayMeta(
        label="Minimum Relevance Score",
        description="Lowest calibrated score (0.0 to 1.0) a passage must achieve to be kept.",
        tag="Reranker Pruning",
    ),
    "relative_ratio": FieldDisplayMeta(
        label="Relative Top-Match Cutoff Ratio",
        description="Minimum fraction of the top result's score required for lower-ranked results to survive.",
        tag="Reranker Pruning",
    ),
    "default_max_k": FieldDisplayMeta(
        label="Maximum Reranked Passages",
        description="Hard upper cap on passages passed to the AI after reranking.",
        tag="Reranker Pruning",
        unit="passages",
    ),
    "default_token_budget": FieldDisplayMeta(
        label="Reranked Context Token Budget",
        description="Maximum total tokens of retrieved passages injected into the prompt.",
        tag="Reranker Pruning",
        unit="tokens",
    ),
    "timeout_sec": FieldDisplayMeta(
        label="Timeout",
        description="Maximum time to wait before cancelling the request.",
        unit="seconds",
    ),
    "crag_min_confidence": FieldDisplayMeta(
        label="Query Rewrite Confidence Threshold",
        description="When top search confidence drops below this score, automatically rewrite and retry the search.",
        tag="Query Refinement",
    ),
    "crag_max_rewrites": FieldDisplayMeta(
        label="Maximum Query Rewrite Retries",
        description="Maximum automatic search-refinement retries per user question.",
        tag="Query Refinement",
        unit="retries",
    ),
    "crag_rewrite_temperature": FieldDisplayMeta(
        label="Query Rewrite Temperature",
        description="Sampling temperature used when rewriting low-confidence search queries.",
        tag="Query Refinement",
    ),
    "crag_rewrite_max_tokens": FieldDisplayMeta(
        label="Query Rewrite Max Tokens",
        description="Token limit for generating refined search queries.",
        tag="Query Refinement",
        unit="tokens",
    ),
    "crag_rewrite_timeout_sec": FieldDisplayMeta(
        label="Query Rewrite Timeout",
        description="Maximum wait time for generating a refined search query.",
        tag="Query Refinement",
        unit="seconds",
    ),
    "crag_soft_fallback_k": FieldDisplayMeta(
        label="Low-Confidence Fallback Passages",
        description="Number of best-effort passages kept if even rewritten searches stay below threshold.",
        tag="Query Refinement",
        unit="passages",
    ),
    "crag_max_concurrency": FieldDisplayMeta(
        label="Parallel Query Refinements",
        description="Maximum concurrent search refinement calls allowed per turn.",
        tag="Query Refinement",
    ),
    "manifest_max_qdrant_scan_points": FieldDisplayMeta(
        label="Document Outline Scan Limit",
        description="Maximum chunks scanned per document when assembling an outline manifest.",
        tag="Document Manifest",
        unit="chunks",
    ),
    "manifest_max_headings_per_doc": FieldDisplayMeta(
        label="Max Headings per Document Outline",
        description="Maximum section headings included per file in the prompt's document outline.",
        tag="Document Manifest",
        unit="headings",
    ),
    # router.execution nested blocks & fields
    "query_router": FieldDisplayMeta(
        label="Intent & Complexity Classifier",
        description="Fast classifier that routes each prompt to direct reply, single-step, multi-step, or full agent.",
        tag="Classifier",
    ),
    "snapshot": FieldDisplayMeta(
        label="Direct Reply (No Search)",
        description="Fast conversational replies that do not require document search or external tools.",
        tag="Direct Reply",
    ),
    "single_step": FieldDisplayMeta(
        label="Single-Step Search & Answer",
        description="Standard document-grounded Q&A with a single retrieval pass and optional tool call.",
        tag="Single-Step",
    ),
    "multi_step": FieldDisplayMeta(
        label="Multi-Step Research",
        description="Breaks complex questions into parallel sub-queries and synthesizes one answer.",
        tag="Multi-Step",
    ),
    "child_labourer": FieldDisplayMeta(
        label="Agent Worker Subtask",
        description="Execution limits for autonomous research and tool subtasks inside the full agent.",
        tag="Agent Worker",
    ),
    "coauthor": FieldDisplayMeta(
        label="Document Co-Authoring",
        description="Output limits for live CoWorkspace collaborative drafting tools.",
        tag="Co-Author",
    ),
    "temperature": FieldDisplayMeta(
        label="Response Creativity (Temperature)",
        description="Lower values (0.0–0.2) produce factual, consistent output; higher values increase variety.",
    ),
    "max_tokens": FieldDisplayMeta(
        label="Max Response Tokens",
        description="Upper limit on generated tokens for this execution step.",
        unit="tokens",
    ),
    "min_snapshot_confidence": FieldDisplayMeta(
        label="Direct Reply Confidence Threshold",
        description="Minimum classifier confidence required to answer directly without running document search.",
    ),
    "retrieve_top_k": FieldDisplayMeta(
        label="Initial Search Passages",
        description="Number of document passages fetched before reranking.",
        unit="passages",
    ),
    "rerank_max_k": FieldDisplayMeta(
        label="Max Kept Passages",
        description="Maximum passages kept after reranking.",
        unit="passages",
    ),
    "rerank_token_budget": FieldDisplayMeta(
        label="Context Token Budget",
        description="Maximum tokens of document context injected into the prompt.",
        unit="tokens",
    ),
    "max_tool_result_chars": FieldDisplayMeta(
        label="Max Tool Output Length",
        description="Character cap for any single tool result added to the conversation context.",
        unit="characters",
    ),
    "retrieve_top_k_per_query": FieldDisplayMeta(
        label="Search Passages per Sub-Query",
        description="Passages retrieved for each planned sub-query before merging.",
        unit="passages",
    ),
    "max_sub_queries": FieldDisplayMeta(
        label="Max Parallel Sub-Queries",
        description="Maximum sub-questions planned during multi-step research.",
    ),
    "per_step_timeout_sec": FieldDisplayMeta(
        label="Per-Step Timeout",
        description="Maximum duration allowed for each sub-query step.",
        unit="seconds",
    ),
    "max_observation_items": FieldDisplayMeta(
        label="Max Evidence Items per Subtask",
        description="Cap on retrieved observations retained per agent subtask.",
    ),
    "max_chars_per_item": FieldDisplayMeta(
        label="Max Characters per Evidence Item",
        description="Character truncation cap per individual evidence excerpt.",
        unit="characters",
    ),
    # agent.guardrails
    "stagnation_warn_threshold": FieldDisplayMeta(
        label="Repeat-Action Warning Threshold",
        description="Repeated identical tool calls before the agent is warned to change strategy.",
        tag="Loop Protection",
    ),
    "stagnation_block_threshold": FieldDisplayMeta(
        label="Repeat-Action Hard Stop Threshold",
        description="Repeated identical tool calls that trigger a hard stop to prevent infinite loops.",
        tag="Loop Protection",
    ),
    "soft_cycle_checkpoint": FieldDisplayMeta(
        label="Long-Run Pause Checkpoint",
        description="Agent cycles before pausing to let the user review progress and resume.",
        tag="Loop Protection",
        unit="cycles",
    ),
    "graph_recursion_limit": FieldDisplayMeta(
        label="Absolute Step Limit",
        description="Hard upper bound on LangGraph execution steps per agent run.",
        tag="Loop Protection",
        unit="steps",
    ),
    "hil_approval_ttl_sec": FieldDisplayMeta(
        label="Approval Request Expiration",
        description="How long a pending human-in-the-loop approval remains valid before expiring.",
        tag="Approvals",
        unit="seconds",
    ),
    "cowork_autosave_coalesce_sec": FieldDisplayMeta(
        label="Co-Author Autosave Window",
        description="Interval for grouping rapid collaborative document edits into one saved revision.",
        tag="Co-Authoring",
        unit="seconds",
    ),
    "mcp_tool_bypass_threshold": FieldDisplayMeta(
        label="Direct Tool Binding Limit",
        description="When a user has this many tools or fewer (default 12), bind all tools directly in alphabetical order for faster prompt caching without vector search.",
        tag="Tool Selection",
        unit="tools",
    ),
    "mcp_tool_retrieval_max_k": FieldDisplayMeta(
        label="Max Tools Selected per Intent",
        description="Hard ceiling on tools bound per intent to keep prompts fast and accurate.",
        tag="Tool Selection",
        unit="tools",
    ),
    "mcp_tool_retrieval_min_score": FieldDisplayMeta(
        label="Minimum Tool Match Score",
        description="Lowest relevance score required for an external tool to be selected.",
        tag="Tool Selection",
    ),
    "mcp_tool_recall_top_k": FieldDisplayMeta(
        label="Tool Candidate Pool Size",
        description="Number of tool candidates fetched before reranking down to the final selection.",
        tag="Tool Selection",
        unit="tools",
    ),
    "mcp_tool_token_budget": FieldDisplayMeta(
        label="Tool Schema Token Budget",
        description="Maximum tokens allocated to tool definitions in a single turn.",
        tag="Tool Selection",
        unit="tokens",
    ),
    # features.toggles
    "reranker_enabled": FieldDisplayMeta(
        label="Enable Search Reranking",
        description="Score and prune retrieved passages with the configured reranker for higher answer precision.",
        tag="Feature Flags",
    ),
    "crag_enabled": FieldDisplayMeta(
        label="Enable Automatic Query Refinement",
        description="Automatically rewrite and re-run document searches when initial recall confidence is low.",
        tag="Feature Flags",
    ),
    "web_search_enabled": FieldDisplayMeta(
        label="Enable Live Web Search",
        description="Allow agents to search public web pages and news when internal documents do not answer the question.",
        tag="Feature Flags",
    ),
    "max_file_size_bytes": FieldDisplayMeta(
        label="Maximum File Upload Size",
        description="Largest single file size accepted for document upload and ingestion.",
        tag="Uploads",
        unit="bytes",
    ),
    "attachment_inline_max_tokens": FieldDisplayMeta(
        label="Inline Attachment Token Limit",
        description="Total tokens of chat-attached documents injected directly into the prompt.",
        tag="Chat Attachments",
        unit="tokens",
    ),
    "attachment_small_doc_inline_max_tokens": FieldDisplayMeta(
        label="Small Document Full-Inline Limit",
        description="Documents below this token size are included in full rather than excerpted.",
        tag="Chat Attachments",
        unit="tokens",
    ),
    "attachment_max_image_bytes": FieldDisplayMeta(
        label="Maximum Attached Image Size",
        description="Largest image file size allowed for direct chat attachment inspection.",
        tag="Chat Attachments",
        unit="bytes",
    ),
    "attachment_max_image_dimension": FieldDisplayMeta(
        label="Max Attached Image Resolution",
        description="Maximum width or height (in pixels) before chat images are downscaled for vision models.",
        tag="Chat Attachments",
        unit="pixels",
    ),
    "attachment_scanned_pdf_min_chars": FieldDisplayMeta(
        label="Scanned PDF Detection Threshold",
        description="Pages with fewer extracted characters than this are treated as scanned images.",
        tag="Chat Attachments",
        unit="characters",
    ),
    "attachment_scanned_pdf_max_preview_pages": FieldDisplayMeta(
        label="Max Scanned PDF Preview Pages",
        description="Maximum pages rendered as images when previewing a scanned PDF attachment.",
        tag="Chat Attachments",
        unit="pages",
    ),
    "attachment_csv_preview_max_rows": FieldDisplayMeta(
        label="CSV Preview Row Limit",
        description="Rows shown in quick previews of attached CSV files.",
        tag="Chat Attachments",
        unit="rows",
    ),
    "attachment_csv_full_max_rows": FieldDisplayMeta(
        label="CSV Full Inline Row Limit",
        description="Maximum rows included inline for small attached CSV files.",
        tag="Chat Attachments",
        unit="rows",
    ),
    "attachment_xlsx_preview_max_rows": FieldDisplayMeta(
        label="Excel Preview Row Limit",
        description="Rows shown per sheet when previewing attached Excel spreadsheets.",
        tag="Chat Attachments",
        unit="rows",
    ),
    "attachment_xlsx_max_sheets": FieldDisplayMeta(
        label="Max Excel Sheets Previewed",
        description="Maximum worksheet tabs sampled from an attached Excel workbook.",
        tag="Chat Attachments",
        unit="sheets",
    ),
    "web_search_region": FieldDisplayMeta(
        label="Web Search Region",
        description="Region locale code for web search results (e.g., wt-wt for global, us-en, uk-en).",
        tag="Web Search",
    ),
    "web_search_safesearch": FieldDisplayMeta(
        label="Web SafeSearch Filter",
        description="Content filtering level for public web searches (On, Moderate, or Off).",
        tag="Web Search",
    ),
    "web_request_timeout_sec": FieldDisplayMeta(
        label="Web Fetch Timeout",
        description="Maximum wait time for public web searches and webpage downloads.",
        tag="Web Search",
        unit="seconds",
    ),
    "web_offline_cooldown_sec": FieldDisplayMeta(
        label="Offline Circuit-Breaker Cooldown",
        description="Seconds to pause web search retries after network connectivity fails.",
        tag="Web Search",
        unit="seconds",
    ),
    "web_scrape_max_chars": FieldDisplayMeta(
        label="Max Webpage Extracted Text",
        description="Character ceiling for Markdown extracted from a scraped webpage.",
        tag="Web Search",
        unit="characters",
    ),
    "web_scrape_max_bytes": FieldDisplayMeta(
        label="Max Webpage Download Size",
        description="Maximum raw HTTP response size downloaded when reading a webpage.",
        tag="Web Search",
        unit="bytes",
    ),
    # memory.config
    "active_sticky_threshold": FieldDisplayMeta(
        label="Stay-on-Topic Similarity Threshold",
        description="Cosine similarity required to keep a new turn inside the active conversation topic.",
        tag="Topic Tracking",
    ),
    "return_topic_threshold": FieldDisplayMeta(
        label="Resume-Prior-Topic Threshold",
        description="Minimum similarity required to reopen a previously discussed topic bucket.",
        tag="Topic Tracking",
    ),
    "return_margin": FieldDisplayMeta(
        label="Topic Switch Margin",
        description="Required score lead over the active topic before switching back to an older topic.",
        tag="Topic Tracking",
    ),
    "dedup_threshold": FieldDisplayMeta(
        label="Topic Deduplication Threshold",
        description="Similarity cutoff (0.85 default) for routing duplicate new topic proposals into an existing topic bucket without overwriting its summary.",
        tag="Topic Tracking",
    ),
    "default_max_brief_tokens": FieldDisplayMeta(
        label="Target Topic Brief Size",
        description="Target token size (1,200–1,500 default; 2,000 hard cap) for each Two-Band Living Topic Brief.",
        tag="Compaction",
        unit="tokens",
    ),
    "topic_prune": FieldDisplayMeta(
        label="Topic Memory Pruning Budget",
        description="Relevance thresholds and token cap for selecting recalled Topic Buckets (brief + uncompacted turns).",
        tag="Memory Recall",
    ),
    "turn_prune": FieldDisplayMeta(
        label="Past Turn Pruning Budget (Legacy)",
        description="Retained for compatibility; Topic Bucket v2 uses Topic-Only recall paired with on-demand turn inspection.",
        tag="Memory Recall",
    ),
    "max_k": FieldDisplayMeta(
        label="Max Recalled Items",
        description="Maximum items retained after pruning.",
    ),
    "token_budget": FieldDisplayMeta(
        label="Token Budget",
        description="Maximum tokens allocated for this memory tier.",
        unit="tokens",
    ),
    "recent_turns_limit": FieldDisplayMeta(
        label="Verbatim Recent Turns Kept",
        description="Number of latest conversation turns always kept verbatim in short-term memory.",
        tag="Short-Term Memory",
        unit="turns",
    ),
    "cold_archive_turn_gap": FieldDisplayMeta(
        label="Topic Archive Inactivity Gap",
        description="Turns of inactivity before an older topic is archived to cold storage.",
        tag="Compaction",
        unit="turns",
    ),
    "compaction_token_threshold": FieldDisplayMeta(
        label="Per-Topic Compaction Trigger",
        description="Uncompacted raw token count per topic (default 4,000) that triggers background Two-Band compaction.",
        tag="Compaction",
        unit="tokens",
    ),
    "global_memory_token_budget": FieldDisplayMeta(
        label="Global User Memory Budget",
        description="Maximum tokens injected from a user's private Tier 2 global preferences and rules.",
        tag="User Memory",
        unit="tokens",
    ),
    "folder_memory_token_budget": FieldDisplayMeta(
        label="Project / Folder Memory Budget",
        description="Maximum tokens injected from a folder's private Tier 3 project memory.",
        tag="User Memory",
        unit="tokens",
    ),
    "drift_flush_threshold": FieldDisplayMeta(
        label="Topic Drift Sensitivity",
        description="Similarity reference used for detecting sharp topic shifts in conversation memory.",
        tag="Topic Tracking",
    ),
    "topic_candidate_limit": FieldDisplayMeta(
        label="Topic Search Candidates",
        description="Maximum candidate topic buckets fetched before Two-Anchor pruning.",
        tag="Memory Recall",
    ),
    "turn_candidate_limit": FieldDisplayMeta(
        label="Turn Search Candidates (Legacy)",
        description="Retained for compatibility; Topic Bucket v2 uses Topic-Only search.",
        tag="Memory Recall",
    ),
    "max_uncompacted_batch": FieldDisplayMeta(
        label="Max Raw Turns Safety Cap",
        description="High turn-count safety ceiling (default 40) forcing compaction even for very short turns.",
        tag="Compaction",
        unit="turns",
    ),
    "summarizer_temperature": FieldDisplayMeta(
        label="Memory Summarizer Temperature",
        description="Sampling temperature used when writing topic summaries.",
        tag="Summarizer",
    ),
    "summarizer_max_tokens": FieldDisplayMeta(
        label="Memory Summarizer Token Cap",
        description="Maximum tokens generated per memory compaction summary.",
        tag="Summarizer",
        unit="tokens",
    ),
    "summarizer_timeout_sec": FieldDisplayMeta(
        label="Memory Summarizer Timeout",
        description="Maximum wait time for background memory summarization.",
        tag="Summarizer",
        unit="seconds",
    ),
    "lock_retry_attempts": FieldDisplayMeta(
        label="Memory Lock Retry Count",
        description="Retry attempts when another worker holds the conversation memory lock.",
        tag="Concurrency",
    ),
    "lock_retry_delay_sec": FieldDisplayMeta(
        label="Memory Lock Retry Delay",
        description="Pause between lock acquisition retries.",
        tag="Concurrency",
        unit="seconds",
    ),
    # rag.chunking
    "pdf_max_tokens": FieldDisplayMeta(
        label="PDF Chunk Max Tokens",
        description="Target maximum token size per chunk when splitting PDF documents.",
        tag="PDF Parsing",
        unit="tokens",
    ),
    "pdf_merge_peers": FieldDisplayMeta(
        label="Merge Adjacent Small PDF Sections",
        description="Combine short sibling paragraphs under the same heading into cleaner chunks.",
        tag="PDF Parsing",
    ),
    "pdf_image_scale": FieldDisplayMeta(
        label="PDF Page Render Scale",
        description="Resolution multiplier for extracting PDF images and OCR (1.0 is faster; 2.0 is sharper).",
        tag="PDF Parsing",
    ),
    "md_chunk_size": FieldDisplayMeta(
        label="Markdown Chunk Size",
        description="Target token size per chunk for Markdown files.",
        tag="Markdown",
        unit="tokens",
    ),
    "md_chunk_overlap": FieldDisplayMeta(
        label="Markdown Chunk Overlap",
        description="Overlapping tokens preserved between consecutive Markdown chunks.",
        tag="Markdown",
        unit="tokens",
    ),
    "txt_chunk_size": FieldDisplayMeta(
        label="Plain Text Chunk Size",
        description="Target token size per chunk for plain text and log files.",
        tag="Plain Text",
        unit="tokens",
    ),
    "txt_chunk_overlap": FieldDisplayMeta(
        label="Plain Text Chunk Overlap",
        description="Overlapping tokens preserved between consecutive plain text chunks.",
        tag="Plain Text",
        unit="tokens",
    ),
    "txt_buffer_size": FieldDisplayMeta(
        label="Semantic Splitter Sentence Window",
        description="Number of neighboring sentences grouped when evaluating semantic breakpoints.",
        tag="Plain Text",
        unit="sentences",
    ),
    "txt_breakpoint_percentile_threshold": FieldDisplayMeta(
        label="Semantic Breakpoint Percentile",
        description="Dissimilarity percentile (50–99) that triggers a new semantic chunk.",
        tag="Plain Text",
    ),
    "code_chunk_lines": FieldDisplayMeta(
        label="Code Chunk Target Lines",
        description="Target number of source lines per code chunk.",
        tag="Source Code",
        unit="lines",
    ),
    "code_chunk_lines_overlap": FieldDisplayMeta(
        label="Code Chunk Line Overlap",
        description="Overlapping lines retained between consecutive code chunks.",
        tag="Source Code",
        unit="lines",
    ),
    "code_max_chars": FieldDisplayMeta(
        label="Code Chunk Max Characters",
        description="Hard character ceiling per source code chunk.",
        tag="Source Code",
        unit="characters",
    ),
    "code_chunk_size": FieldDisplayMeta(
        label="Code Fallback Chunk Size",
        description="Fallback token size when a code file uses generic sentence splitting.",
        tag="Source Code",
        unit="tokens",
    ),
    "code_chunk_overlap": FieldDisplayMeta(
        label="Code Fallback Chunk Overlap",
        description="Fallback overlapping tokens for generic code splitting.",
        tag="Source Code",
        unit="tokens",
    ),
    "tabular_max_tokens": FieldDisplayMeta(
        label="Spreadsheet Chunk Max Tokens",
        description="Target token ceiling for spreadsheet summary chunks.",
        tag="Spreadsheets",
        unit="tokens",
    ),
    "tabular_small_table_row_limit": FieldDisplayMeta(
        label="Small Table Full-Inline Row Limit",
        description="Tables with this many rows or fewer are embedded in full instead of summarized.",
        tag="Spreadsheets",
        unit="rows",
    ),
    "image_caption_max_concurrency": FieldDisplayMeta(
        label="Parallel Image Captioning Workers",
        description="Maximum extracted images sent to the vision model concurrently during ingestion.",
        tag="Image Extraction",
    ),
    "image_caption_temperature": FieldDisplayMeta(
        label="Image Captioning Temperature",
        description="Sampling temperature used when generating searchable captions for extracted figures.",
        tag="Image Extraction",
    ),
    "image_min_px": FieldDisplayMeta(
        label="Minimum Extracted Image Size",
        description="Ignore tiny decorative icons smaller than this pixel width/height.",
        tag="Image Extraction",
        unit="pixels",
    ),
    "image_max_ratio": FieldDisplayMeta(
        label="Max Image Aspect Ratio",
        description="Ignore ultra-thin divider bars exceeding this width-to-height aspect ratio.",
        tag="Image Extraction",
    ),
    "embedder_max_concurrency": FieldDisplayMeta(
        label="Parallel Embedding Requests",
        description="Maximum concurrent embedding batches sent during document ingestion.",
        tag="Embeddings",
    ),
    "embedder_batch_size": FieldDisplayMeta(
        label="Embedding Batch Size",
        description="Number of document chunks embedded per API request.",
        tag="Embeddings",
        unit="chunks",
    ),
    "dedup_similarity_threshold": FieldDisplayMeta(
        label="Duplicate Document Score Cutoff",
        description="Combined score (0–100) above which an uploaded file is flagged as a duplicate.",
        tag="Deduplication",
    ),
    "dedup_sample_size": FieldDisplayMeta(
        label="Deduplication Sample Chunks",
        description="Representative chunks compared when checking for near-duplicate uploads.",
        tag="Deduplication",
        unit="chunks",
    ),
    "dedup_vector_weight": FieldDisplayMeta(
        label="Content Similarity Weight (%)",
        description="Share of the 100-point duplicate score based on vector content similarity.",
        tag="Deduplication",
        unit="%",
    ),
    "dedup_filename_weight": FieldDisplayMeta(
        label="Filename Similarity Weight (%)",
        description="Share of the 100-point duplicate score based on matching filenames.",
        tag="Deduplication",
        unit="%",
    ),
    "dedup_uploader_weight": FieldDisplayMeta(
        label="Same-Uploader Weight (%)",
        description="Share of the 100-point duplicate score when uploaded by the same user.",
        tag="Deduplication",
        unit="%",
    ),
    # mcp.guardrails
    "duckdb_max_rows": FieldDisplayMeta(
        label="SQL Query Max Returned Rows",
        description="Maximum rows a read-only analytical SQL query can return to the agent.",
        tag="SQL Analytics",
        unit="rows",
    ),
    "duckdb_max_query_length": FieldDisplayMeta(
        label="SQL Query Max Character Length",
        description="Maximum allowed SQL string length for spreadsheet analytics queries.",
        tag="SQL Analytics",
        unit="characters",
    ),
    "vision_max_question_length": FieldDisplayMeta(
        label="Vision Question Max Length",
        description="Maximum prompt length allowed when inspecting an image asset.",
        tag="Vision Tool",
        unit="characters",
    ),
    "vision_max_tokens": FieldDisplayMeta(
        label="Vision Inspection Max Tokens",
        description="Maximum response tokens for a single visual inspection call.",
        tag="Vision Tool",
        unit="tokens",
    ),
    "vision_timeout_sec": FieldDisplayMeta(
        label="Vision Inspection Timeout",
        description="Maximum time allowed for a visual inspection call.",
        tag="Vision Tool",
        unit="seconds",
    ),
    "vision_max_image_bytes": FieldDisplayMeta(
        label="Vision Tool Max Image Size",
        description="Largest image payload size permitted by the image inspection tool.",
        tag="Vision Tool",
        unit="bytes",
    ),
    "retrieval_max_query_length": FieldDisplayMeta(
        label="Document Search Tool Query Limit",
        description="Maximum character length of a search query issued by the agent.",
        tag="Document Tool",
        unit="characters",
    ),
    "retrieval_max_top_k": FieldDisplayMeta(
        label="Document Search Tool Max Results",
        description="Maximum new chunks returned per agent-initiated document search call.",
        tag="Document Tool",
        unit="chunks",
    ),
    "memory_max_turns": FieldDisplayMeta(
        label="Turn History Tool Max Turns",
        description="Maximum historical conversation turns inspectable in a single call.",
        tag="Memory Tool",
        unit="turns",
    ),
    "memory_max_id_length": FieldDisplayMeta(
        label="Turn Reference Max Length",
        description="Maximum identifier string length accepted by the turn-history lookup tool.",
        tag="Memory Tool",
        unit="characters",
    ),
    # cache.ttls
    "memory_hot_cache_ttl_sec": FieldDisplayMeta(
        label="Conversation Memory Cache TTL",
        description="How long hot conversation memory stays cached in Redis.",
        tag="Memory Cache",
        unit="seconds",
    ),
    "memory_write_lock_ttl_sec": FieldDisplayMeta(
        label="Memory Write Lock Expiry",
        description="Safety expiration for distributed conversation memory write locks.",
        tag="Memory Cache",
        unit="seconds",
    ),
    "attachment_preview_cache_ttl_sec": FieldDisplayMeta(
        label="Attachment Preview Cache TTL",
        description="How long extracted chat attachment previews stay cached.",
        tag="Cache",
        unit="seconds",
    ),
    "doc_manifest_cache_ttl_sec": FieldDisplayMeta(
        label="Document Outline Cache TTL",
        description="How long per-user document outline manifests stay cached.",
        tag="Cache",
        unit="seconds",
    ),
    "failed_login_window_sec": FieldDisplayMeta(
        label="Failed Login Lockout Window",
        description="Time window during which failed login attempts are counted.",
        tag="Auth Security",
        unit="seconds",
    ),
    "failed_login_max_attempts": FieldDisplayMeta(
        label="Max Failed Login Attempts",
        description="Consecutive failed sign-ins allowed before temporary lockout.",
        tag="Auth Security",
        unit="attempts",
    ),
    "sse_max_in_memory_events": FieldDisplayMeta(
        label="Live Stream In-Memory Event Buffer",
        description="Maximum streaming events kept per active run for fast reconnect replay.",
        tag="Live Streaming",
        unit="events",
    ),
    "sse_redis_stream_maxlen": FieldDisplayMeta(
        label="Redis Stream Max Events",
        description="Maximum events retained in Redis Streams for multi-worker reconnects.",
        tag="Live Streaming",
        unit="events",
    ),
    "sse_redis_stream_ttl_sec": FieldDisplayMeta(
        label="Redis Stream Retention",
        description="How long stream replay history stays in Redis after completion.",
        tag="Live Streaming",
        unit="seconds",
    ),
    "sse_completed_retention_sec": FieldDisplayMeta(
        label="Completed Run Buffer Retention",
        description="Seconds a finished run stays in local memory for late reconnecting clients.",
        tag="Live Streaming",
        unit="seconds",
    ),
    "sse_heartbeat_sec": FieldDisplayMeta(
        label="Stream Keep-Alive Heartbeat",
        description="Interval between SSE heartbeat pings to keep proxies from dropping idle connections.",
        tag="Live Streaming",
        unit="seconds",
    ),
    "cowork_max_buffered_yjs_updates": FieldDisplayMeta(
        label="Co-Author Realtime Update Buffer",
        description="Maximum collaborative CRDT edit updates buffered before flushing.",
        tag="Co-Authoring",
        unit="updates",
    ),
    "cowork_max_ws_binary_frame_bytes": FieldDisplayMeta(
        label="Co-Author Max WebSocket Frame",
        description="Largest binary sync frame accepted on collaborative editing WebSockets.",
        tag="Co-Authoring",
        unit="bytes",
    ),
    "cowork_live_draft_flush_interval_sec": FieldDisplayMeta(
        label="Co-Author Live Draft Flush Interval",
        description="Delay between flushing collaborative edits to the live draft snapshot.",
        tag="Co-Authoring",
        unit="seconds",
    ),
    # rate.limits
    "default_ip_max_requests": FieldDisplayMeta(
        label="Default Requests per IP",
        description="Default maximum requests allowed from a single IP address per window.",
        tag="IP Protection",
        unit="requests",
    ),
    "default_ip_window_sec": FieldDisplayMeta(
        label="IP Rate-Limit Window",
        description="Rolling window length for IP-based rate limits.",
        tag="IP Protection",
        unit="seconds",
    ),
    "default_user_max_requests": FieldDisplayMeta(
        label="Default Requests per User",
        description="Default maximum requests allowed per authenticated user per window.",
        tag="User Quotas",
        unit="requests",
    ),
    "default_user_window_sec": FieldDisplayMeta(
        label="User Rate-Limit Window",
        description="Rolling window length for user-based rate limits.",
        tag="User Quotas",
        unit="seconds",
    ),
    "global_multiplier": FieldDisplayMeta(
        label="Global Rate-Limit Scale Multiplier",
        description="Multiplier applied across route rate limits (1.0 = standard, 2.0 = double capacity).",
        tag="Global Scaling",
        unit="x",
    ),
}

# Explicit English labels for Tier 0 environment variables where generic humanization is awkward.
TIER_0_ENV_LABELS: dict[str, str] = {
    "APP_NAME": "Application Name",
    "ENVIRONMENT": "Deployment Environment",
    "DEBUG": "Debug Mode",
    "LOG_LEVEL": "Log Verbosity",
    "CORS_DEV_ORIGIN": "Allowed Development Origins (CORS)",
    "CORS_PROD_ORIGIN": "Allowed Production Origins (CORS)",
    "API_DOCS_URL": "Swagger API Docs Path",
    "API_REDOC_URL": "ReDoc API Docs Path",
    "OPENAPI_URL": "OpenAPI Schema Path",
    "GREETINGS_FILE_PATH": "Custom Greetings File Path",
    "SYSTEM_CONFIG_SEED_PATH": "Initial Configuration Seed File",
    "SYSTEM_CONFIG_POLL_INTERVAL_SEC": "Config Sync Poll Interval (Seconds)",
    "ENABLE_QDRANT": "Enable Qdrant Vector Store",
    "ENABLE_S3": "Enable Object Storage (S3)",
    "ENABLE_DUCKDB": "Enable Tabular Analytics (DuckDB)",
    "ENABLE_REDIS": "Enable Redis Cache & Streams",
    "ENABLE_LANGGRAPH_CHECKPOINTER": "Enable Durable Agent Checkpointing",
    "ENABLE_AUTH_MIDDLEWARE": "Enable Authentication Middleware",
    "ENABLE_WEB_SEARCH": "Enable Live Web Search (Startup Default)",
    "SECRET_HEADER_NAME": "Gateway Shared-Secret Header Name",
    "SECRET_HEADER_VALUE": "Gateway Shared-Secret Header Value",
    "ACCESS_JWT_SECRET_KEY": "Access Token Signing Secret",
    "REFRESH_JWT_SECRET_KEY": "Refresh Token Signing Secret",
    "ACCESS_JWT_EXPIRY_SEC": "Access Token Lifetime (Seconds)",
    "REFRESH_JWT_EXPIRY_SEC": "Refresh Token Lifetime (Seconds)",
    "JWT_ALGORITHM": "JWT Signing Algorithm",
    "COOKIE_SECURE": "HTTPS-Only Secure Cookies",
    "COOKIE_SAMESITE": "Cookie SameSite Policy",
    "SEED_SUPERADMIN_USERNAME": "Bootstrap Super Admin Username",
    "SEED_SUPERADMIN_EMAIL": "Bootstrap Super Admin Email",
    "SEED_SUPERADMIN_PASSWORD": "Bootstrap Super Admin Password",
    "MCP_CREDENTIAL_ENCRYPTION_KEY": "Tool Credential Encryption Key",
    "MCP_CREDENTIAL_KEY_VERSION": "Tool Credential Key Version",
    "MCP_SSRF_ALLOWED_HOSTS": "Allowed Internal Tool Hosts (SSRF Allowlist)",
    "MCP_TOOLS_COLLECTION_NAME": "Tool Catalog Vector Collection",
    "LLM_PROVIDER_URL": "AI Model Provider Endpoint URL",
    "LLM_API_KEY": "AI Model Provider API Key",
    "LLM_AUTH_REQUIRED": "Require AI Provider Authentication",
    "MAIN_LLM_MODEL_NAME": "Default Primary AI Model (Vision)",
    "ROUTER_LLM_MODEL_NAME": "Default Fast Routing Model",
    "LLM_REASONING_EFFORT": "Default Reasoning Effort",
    "LLM_IMAGE_DELIVERY": "Default Image Delivery Mode",
    "LLM_VALIDATE_VISION_ON_STARTUP": "Verify Model Vision Support on Startup",
    "EMBEDDING_MODEL_PROVIDER_URL": "Embedding Provider Endpoint URL",
    "EMBEDDING_MODEL_API_KEY": "Embedding Provider API Key",
    "EMBEDDING_AUTH_REQUIRED": "Require Embedding Authentication",
    "EMBEDDING_MODEL_NAME": "Embedding Model ID",
    "EMBEDDING_DIMENSIONS": "Embedding Vector Dimensions",
    "EMBEDDING_SEND_DIMENSIONS": "Send Embedding Dimensions Parameter",
    "SEMANTIC_CHUNKING_BACKEND": "Semantic Chunking Backend",
    "SEMANTIC_CHUNKING_MODEL": "Local Semantic Chunking Model",
    "SEMANTIC_CHUNKING_DEVICE": "Local Semantic Chunking Device",
    "WORKSPACE_CLASSIFIER_ENABLED": "Enable Workspace Auto-Assist Classifier",
    "WORKSPACE_CLASSIFIER_MODEL_NAME": "Workspace Zero-Shot Classifier Model",
    "WORKSPACE_CLASSIFIER_DEVICE": "Workspace Classifier Device",
    "WORKSPACE_CLASSIFIER_MAX_CONCURRENCY": "Workspace Classifier Max Concurrency",
    "WORKSPACE_CLASSIFIER_LOCAL_FILES_ONLY": "Workspace Classifier Offline-Only Mode",
    "TOKENIZER_ENCODING": "Tokenizer Encoding",
    "TIKTOKEN_CACHE_DIR": "Offline Tokenizer Cache Directory",
    "SPARSE_ENABLED": "Enable Keyword (BM25) Sparse Vectors",
    "SPARSE_MODEL_NAME": "Keyword Sparse Vector Model",
    "FASTEMBED_CACHE_PATH": "Offline Sparse Model Cache Directory",
    "DOCLING_ARTIFACTS_PATH": "Offline PDF Parser Model Directory",
    "DOCLING_OCR_ENABLED": "Enable PDF OCR Scanning",
    "RERANKER_ENABLED": "Enable Search Reranker (Startup Default)",
    "RERANKER_BACKEND": "Reranker Backend Adapter",
    "RERANKER_MODEL_PROVIDER_URL": "Reranker Endpoint URL",
    "RERANKER_PROVIDER": "Reranker Provider Name",
    "RERANKER_MODEL_API_KEY": "Reranker API Key",
    "RERANKER_MODEL_MODEL_NAME": "Default Reranker Model ID",
    "RERANKER_CALIBRATE_ON_STARTUP": "Calibrate Reranker on Startup",
    "DATABASE_URL": "PostgreSQL Connection URL",
    "TEST_DATABASE_URL": "Test PostgreSQL Connection URL",
    "DB_DISABLE_PREPARED_STATEMENTS": "Disable Prepared Statements (PgBouncer)",
    "DB_IO_SESSION_THROTTLING_TIME_S": "Session Activity Write Throttle (Seconds)",
    "LANGGRAPH_CHECKPOINTER_MIN_POOL_SIZE": "Checkpointer Pool Min Connections",
    "LANGGRAPH_CHECKPOINTER_MAX_POOL_SIZE": "Checkpointer Pool Max Connections",
    "QDRANT_API_KEY": "Qdrant API Key",
    "QDRANT_CLUSTER_ENDPOINT": "Qdrant Endpoint URL",
    "QDRANT_LOCAL_PATH": "Local Embedded Qdrant Path",
    "QDRANT_PREFER_GRPC": "Prefer Qdrant gRPC Transport",
    "QDRANT_COLLECTION_PREFIX": "Vector Collection Prefix",
    "S3_SERVICE_PROTOCOL": "Object Storage Protocol",
    "S3_ENDPOINT_URL": "Internal Object Storage URL",
    "S3_PUBLIC_ENDPOINT_URL": "Public Object Storage URL (Browser Links)",
    "S3_ADDRESSING_STYLE": "S3 URL Addressing Style",
    "S3_ACCESS_KEY": "S3 Access Key ID",
    "S3_SECRET_KEY": "S3 Secret Access Key",
    "S3_BUCKET_NAME": "S3 Storage Bucket Name",
    "S3_REGION": "S3 Storage Region",
    "S3_VERIFY_SSL": "Verify S3 TLS Certificate",
    "S3_AUTO_CREATE_BUCKET": "Auto-Create Storage Bucket on Startup",
    "EXPIRES_IN": "Signed File Link Expiry (Seconds)",
    "DUCKDB_BACKEND": "Tabular Store Backend",
    "DUCKDB_NAME": "Tabular Store File / Database Name",
    "DUCKDB_MOTHERDUCK_TOKEN": "MotherDuck Auth Token",
    "DUCKDB_S3_PARQUET_PREFIX": "S3 Parquet Folder Prefix",
    "REDIS_URL": "Redis Connection URL",
    "TEST_REDIS_URL": "Test Redis Connection URL",
    "REDIS_KEY": "Redis Password",
    "REDIS_SSL_CERT_REQS": "Redis TLS Certificate Verification",
}

_ACRONYM_MAP: dict[str, str] = {
    "ai": "AI",
    "api": "API",
    "bm25": "BM25",
    "cors": "CORS",
    "crag": "CRAG",
    "csv": "CSV",
    "db": "DB",
    "duckdb": "DuckDB",
    "grpc": "gRPC",
    "hil": "HIL",
    "html": "HTML",
    "http": "HTTP",
    "id": "ID",
    "ids": "IDs",
    "ip": "IP",
    "json": "JSON",
    "jwt": "JWT",
    "llm": "LLM",
    "mcp": "MCP",
    "md": "Markdown",
    "ocr": "OCR",
    "pdf": "PDF",
    "px": "Pixels",
    "rag": "RAG",
    "rrf": "RRF",
    "s3": "S3",
    "sec": "Seconds",
    "sql": "SQL",
    "sse": "SSE",
    "ssl": "SSL",
    "ssrf": "SSRF",
    "tls": "TLS",
    "ttl": "TTL",
    "txt": "Plain Text",
    "url": "URL",
    "usd": "USD",
    "vlm": "VLM",
    "ws": "WebSocket",
    "xlsx": "Excel",
    "yjs": "Yjs",
}


def humanize_config_key(raw_key: str) -> str:
    """Convert any snake_case, dotted, or SCREAMING_SNAKE config key into readable English."""
    cleaned = (raw_key or "").strip()
    if not cleaned:
        return ""
    tokens = [
        tok
        for tok in cleaned.replace(".", "_").replace("-", "_").split("_")
        if tok
    ]
    return " ".join(_ACRONYM_MAP.get(tok.lower(), tok.capitalize()) for tok in tokens)


def get_section_display_meta(section_key: str) -> SectionDisplayMeta:
    meta = SECTION_DISPLAY_META.get(section_key)
    if meta is not None:
        return meta
    return SectionDisplayMeta(
        label=humanize_config_key(section_key),
        category="General",
        tags=(),
    )


def get_field_display_meta(field_key: str) -> FieldDisplayMeta:
    meta = FIELD_DISPLAY_META.get(field_key)
    if meta is not None:
        return meta
    return FieldDisplayMeta(label=humanize_config_key(field_key))


def get_tier0_env_label(env_var: str) -> str:
    return TIER_0_ENV_LABELS.get(env_var) or humanize_config_key(env_var)


def get_tier0_group_label(group: str) -> str:
    return TIER_0_GROUP_LABELS.get(group) or humanize_config_key(group)


def _enrich_properties_dict(properties: dict[str, Any]) -> None:
    for prop_key, prop_schema in properties.items():
        if not isinstance(prop_schema, dict):
            continue
        meta = get_field_display_meta(prop_key)
        prop_schema["title"] = meta.label
        if meta.description and not prop_schema.get("description"):
            prop_schema["description"] = meta.description
        if meta.tag:
            prop_schema["x-tag"] = meta.tag
        if meta.unit:
            prop_schema["x-unit"] = meta.unit
        nested_props = prop_schema.get("properties")
        if isinstance(nested_props, dict):
            _enrich_properties_dict(nested_props)


def enrich_json_schema_labels(
    raw_schema: dict[str, Any],
    *,
    section_label: str,
    section_description: str,
) -> dict[str, Any]:
    """Return a copy of a Pydantic JSON Schema with human-friendly English titles & descriptions."""
    schema = deepcopy(raw_schema)
    schema["title"] = section_label
    if section_description:
        schema["description"] = section_description

    props = schema.get("properties")
    if isinstance(props, dict):
        _enrich_properties_dict(props)

    defs = schema.get("$defs")
    if isinstance(defs, dict):
        for def_key, def_schema in defs.items():
            if not isinstance(def_schema, dict):
                continue
            def_props = def_schema.get("properties")
            if isinstance(def_props, dict):
                _enrich_properties_dict(def_props)
            # Clean up Pydantic class-name titles like "QueryRouterExecConfig"
            if def_key.endswith("ExecConfig"):
                base = def_key[: -len("ExecConfig")]
                # Match snake_case key in FIELD_DISPLAY_META if present
                snake = "".join(
                    f"_{c.lower()}" if c.isupper() else c for c in base
                ).lstrip("_")
                def_schema["title"] = get_field_display_meta(snake).label
            elif def_key == "MemoryPruneBudgetConfig":
                def_schema["title"] = "Memory Pruning Budget"
            elif def_key == "ModelRate":
                def_schema["title"] = "Model Token Rate"

    return schema
