from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from core.settings import settings
from modules.mcp_server.registry.schema import ResolvedToolEntry
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.model_memory.shared.schema import (
    MemoryReadContext,
    MemoryTurnSummary,
)
from modules.rag.retriever.schema import RetrievedChunk
from shares.route_enums import PipelineRoute

RouterEventType = Literal[
    "route_selected",
    "step_started",
    "step_completed",
    "thought_delta",
    "token",
    "citations",
    "document_updated",
    "hil_required",
    "done",
    "error",
]


class InlineImageAttachment(BaseModel):
    """Direct multimodal image input passed to the LLM/VLM without RAG or tool calls."""

    document_id: UUID | None = Field(
        default=None,
        description="Optional uploaded Document UUID (None for rendered scanned-PDF preview pages).",
    )
    filename: str = Field(description="Human-readable filename or page label.")
    mime_type: str = Field(default="image/jpeg", description="Image MIME type.")
    image_url: str = Field(
        repr=False,
        description="Presigned S3 URL or inline base64 data URI reachable by the model.",
    )


class InlineDocumentAttachment(BaseModel):
    """Fast-extracted ephemeral text preview for an attached or still-ingesting document."""

    document_id: UUID = Field(description="Owning Document UUID.")
    filename: str = Field(description="Original filename shown to the model.")
    file_type: str = Field(default="unknown", description="File extension / type.")
    status: str = Field(default="pending", description="Current ingestion status.")
    content_text: str = Field(default="", description="Fast-extracted document text or table preview.")
    truncated: bool = Field(
        default=False,
        description="True when content_text was clipped to the per-turn token budget.",
    )
    note: str | None = Field(
        default=None,
        description="Optional factual note (e.g., still indexing remaining pages in background).",
    )


class TurnPointer(BaseModel):
    """Compact pointer to a semantically relevant past turn from conversation memory.

    Gives the model a 1-2 sentence preview alongside the turn_id so it can decide
    whether the summary is already enough or whether to call `inspect_prev_turns`
    for exact wording, numbers, or code from that turn.
    """

    turn_id: str = Field(
        description="Unique turn identifier passed to inspect_prev_turns if full details are needed."
    )
    summary: str = Field(
        description="Compact 1-2 sentence summary of what happened in that past turn."
    )
    turn_index: int | None = Field(
        default=None,
        ge=1,
        description="Optional chronological turn number in the thread to help disambiguate recency.",
    )
    score: float | None = Field(
        default=None,
        description="Optional semantic similarity score from Qdrant conversation_memory lookup.",
    )


# ===========================================================================================
# ROUTER PIPELINE MODELS (CLASSIFIER + SHARED STREAM ENVELOPE)
# ===========================================================================================


class RoutingRequest(BaseModel):
    """Input to `QueryRouter.classify` for selecting the lightest capable PipelineRoute."""

    query: str = Field(default="", description="Incoming user message.")
    has_pending_hil: bool = Field(
        default=False,
        description="True when the conversation has an active waiting_hil run (bypasses greetings).",
    )
    focus_topic_title: str | None = Field(
        default=None,
        description="Optional title of the active focus Topic Brief for follow-up awareness.",
    )
    recent_turn_hints: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Optional 1-3 compact recent turn hints to disambiguate short follow-ups.",
    )
    has_pinned_documents: bool = Field(
        default=False,
        description="True when the folder or conversation has pinned RAG documents in scope.",
    )
    has_inline_images: bool = Field(
        default=False,
        description="True when direct multimodal images are attached to this turn.",
    )
    has_inline_documents: bool = Field(
        default=False,
        description="True when fast-extracted inline document context is attached to this turn.",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


class RoutingDecision(BaseModel):
    """Validated classification output from `QueryRouter.classify`."""

    route: PipelineRoute = Field(description="Selected execution pipeline tier.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Clamped confidence score in [0.0, 1.0].",
    )
    reason: str = Field(description="Concise rationale or fast-path/fallback label.")
    needs_clarification: bool = Field(
        default=False,
        description="True when the request appears ambiguous and may need user clarification.",
    )
    fallback_used: bool = Field(
        default=False,
        description="True when asymmetric confidence gate or runtime error escalated to single_step.",
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Classification execution time in milliseconds.",
    )


class RouterStreamEvent(BaseModel):
    """Typed async event envelope yielded by router pipelines for FastAPI SSE streaming."""

    event: RouterEventType = Field(description="SSE event type name.")
    route: PipelineRoute | None = Field(
        default=None,
        description="Pipeline route emitting this event.",
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON-serializable event payload.",
    )


# ===========================================================================================
# SNAPSHOT MODELS (2-3 RECENT TURNS MEMORY ONLY)
# ===========================================================================================


class SnapshotRequest(BaseModel):
    """Fast direct-reply request capped to 2-3 recent turns of lightweight memory."""

    query: str | None = Field(default=None, description="User message.")
    conversation_summary: str | None = Field(
        default=None,
        description="Optional compact focus brief / conversation summary of the thread.",
    )
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 previous turn summaries (oldest first).",
    )
    recent_turns: list[MemoryTurnSummary] = Field(
        default_factory=list,
        max_length=3,
        description="Optional up to 3 recent turns directly from MemoryReadContext.recent_turns.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    inline_images: list[InlineImageAttachment] = Field(
        default_factory=list,
        description="Optional direct multimodal images sent straight to the model.",
    )
    inline_documents: list[InlineDocumentAttachment] = Field(
        default_factory=list,
        description="Optional fast-extracted inline document context.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace UUID when executing inside a Workspace Chat.",
    )
    sender_name: str | None = Field(
        default=None,
        description="Optional safe speaker display name for multi-user Workspace Chat.",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str | None) -> str | None:
        if q is None:
            return None
        cleaned = q.strip()
        return cleaned if cleaned else None


class SnapshotResponse(BaseModel):
    """Holding supershort, fast model response."""

    route: PipelineRoute = Field(
        default=PipelineRoute.SNAPSHOT,
        description="Pipeline route that produced this response.",
    )
    model_answer: str | None = Field(default=None, description="Concise direct reply.")
    model_name: str | None = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Model used.",
    )
    latency_ms: float = Field(description="Execution time in ms.")


# ===========================================================================================
# SINGLE STEP MODELS (FULL MEMORY CONTEXT + HYBRID RAG + 5 READ-ONLY MCP TOOLS)
# ===========================================================================================


class Citation(BaseModel):
    """Lightweight grounding reference pointing back to a retrieved chunk or external web source."""

    citation_index: int | None = Field(
        default=None,
        ge=1,
        description="1-based index matching the inline `[N]` anchor shown to the model.",
    )
    citation_type: str | None = Field(
        default=None,
        description="Optional explicit citation modality (text_chunk, image_asset, tabular_sql, external_url).",
    )
    chunk_id: UUID | None = Field(
        default=None,
        description="Chunk ID that supported the answer (None for external_url web citations).",
    )
    chunk_asset_id: UUID | None = Field(
        default=None,
        description="Optional ChunkAsset UUID for extracted image/figure citations.",
    )
    image_url: str | None = Field(
        default=None,
        description="Optional presigned image URL for extracted document figure citations.",
    )
    document_id: UUID | None = Field(default=None, description="Parent document ID.")
    source: str | None = Field(default=None, description="Document source URI, filename, or URL.")
    external_url: str | None = Field(
        default=None,
        description="Direct public HTTP/HTTPS URL for external_url web citations.",
    )
    source_title: str | None = Field(
        default=None,
        description="Human-readable page/article title for external_url web citations.",
    )
    page: int | None = Field(default=None, description="Page or sheet number.")
    path: str | None = Field(default=None, description="Section hierarchy path.")
    section_path: str | None = Field(
        default=None,
        description="Section breadcrumb hierarchy kept distinct from verbatim excerpt.",
    )
    excerpt: str | None = Field(
        default=None,
        description="Verbatim text/table excerpt from the retrieved document chunk or web snippet.",
    )
    bbox: list[int] | None = Field(
        default=None,
        description="Optional visual bounding box for PDF/image highlight.",
    )
    chunk_type: str = Field(default="text", description="Chunk type: text | table | image | code | external_url.")
    score: float | None = Field(default=None, description="Reranker or fusion score.")


class ToolCallTrace(BaseModel):
    """Minimal execution trace for a precision tool call made during single-step synthesis."""

    tool_name: str = Field(description="MCP tool name invoked by the model.")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments passed to the tool.")
    success: bool = Field(description="Whether the tool call completed without error.")
    latency_ms: float = Field(description="Tool execution time in milliseconds.")
    error: str | None = Field(default=None, description="Error message if the tool call failed.")


class SingleStepRequest(BaseModel):
    """Input payload for the single-step grounded RAG + MemoryReadContext + precision tools route."""

    query: str = Field(description="User message to answer.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user ID used to scope retrieval and MCP tool execution.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace UUID for Workspace Chat RAG and MCP scoping.",
    )
    channel_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace channel UUID for Workspace Canvas and MCP scoping.",
    )
    rag_collection_name: str | None = Field(
        default=None,
        description="Optional explicit Qdrant RAG collection override (defaults to user or workspace collection).",
    )
    sender_name: str | None = Field(
        default=None,
        description="Optional safe speaker display name for multi-user Workspace Chat.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to scope previous turn inspection.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated, reranked document chunks (skips internal retrieval when set).",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Full Topic Bucket memory context from PersonalMemoryService.read_context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    conversation_summary: str | None = Field(
        default=None,
        description="Legacy fallback rolling summary used only when memory_context is None.",
    )
    prev_turn_summaries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Legacy fallback up to 3 previous summarized turns when memory_context is None.",
    )
    relevant_turns: list[TurnPointer] = Field(
        default_factory=list,
        max_length=5,
        description="Legacy fallback compact turn pointers when memory_context is None.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned document ID scope enforced during retrieval & MCP expansion.",
    )
    inline_images: list[InlineImageAttachment] = Field(
        default_factory=list,
        description="Optional direct multimodal images attached to this turn.",
    )
    inline_documents: list[InlineDocumentAttachment] = Field(
        default_factory=list,
        description="Optional fast-extracted inline document context for attached or still-ingesting docs.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user policy allowlist intersecting single_step MCP tools.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override.",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    server_credentials: dict[UUID, dict[str, Any]] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="In-memory decrypted per-server MCP credentials (never serialized or checkpointed).",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str) -> str:
        cleaned = q.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class SingleStepResponse(BaseModel):
    """Grounded response produced by the single-step route."""

    route: PipelineRoute = Field(
        default=PipelineRoute.SINGLE_STEP,
        description="Pipeline route that produced this response.",
    )
    model_answer: str = Field(description="Final grounded answer returned to the user.")
    grounded: bool = Field(
        default=True,
        description="False when retrieved evidence was empty/weak and the model responded cautiously.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Retrieved chunks that grounded the answer.",
    )
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="Precision MCP tool calls executed during this turn.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Main LLM model used for synthesis.",
    )
    latency_ms: float = Field(description="Total route execution time in milliseconds.")


# ===========================================================================================
# MULTI-STEP MODELS (SEQUENTIAL RAG + EXTENDED TOOLS + FULL MEMORY CONTEXT)
# ===========================================================================================


class MultiStepStepLog(BaseModel):
    """Structured execution log entry for one step in the multi-step ReAct route."""

    step_number: int = Field(ge=1, description="1-based chronological step number.")
    step_type: Literal[
        "plan_subqueries",
        "retrieval",
        "plan_step",
        "tool_call",
        "verify",
        "synthesis",
    ] = Field(description="Category of step executed.")
    detail: str = Field(description="Concise summary of what the step did.")
    tool_name: str | None = Field(
        default=None,
        description="MCP tool name when step_type is 'tool_call'.",
    )
    success: bool = Field(default=True, description="Whether the step succeeded.")
    latency_ms: float = Field(default=0.0, ge=0.0, description="Step execution time in ms.")
    error: str | None = Field(default=None, description="Error string if the step failed.")


class MultiStepRequest(BaseModel):
    """Input payload for the linear-but-cyclical ReAct multi-step route."""

    query: str = Field(default="", description="User message requiring multi-doc or iterative investigation.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user ID used to scope per-user RAG retrieval and MCP tool calls.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace UUID for Workspace Chat RAG and MCP scoping.",
    )
    channel_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace channel UUID for Workspace Canvas and MCP scoping.",
    )
    rag_collection_name: str | None = Field(
        default=None,
        description="Optional explicit Qdrant RAG collection override.",
    )
    sender_name: str | None = Field(
        default=None,
        description="Optional safe speaker display name for multi-user Workspace Chat.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation thread ID used to isolate turn memory lookups.",
    )
    graph_thread_id: str | None = Field(
        default=None,
        description="LangGraph checkpointer thread_id (typically str(run_id)) for durable resume.",
    )
    resume_from_checkpoint: bool = Field(
        default=False,
        description="When True, resumes the LangGraph state from its last checkpointed node.",
    )
    resume_command: dict[str, Any] | None = Field(
        default=None,
        description="Optional payload passed into Command(resume=...) when resuming an interrupt.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated chunks (skips sub-query planning & retrieval when set).",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Full Topic Bucket memory context from PersonalMemoryService.read_context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned document ID allowlist enforced during retrieval & expansion.",
    )
    inline_images: list[InlineImageAttachment] = Field(
        default_factory=list,
        description="Optional direct multimodal images attached to this turn.",
    )
    inline_documents: list[InlineDocumentAttachment] = Field(
        default_factory=list,
        description="Optional fast-extracted inline document context for attached or still-ingesting docs.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user policy allowlist intersecting multi_step MCP tools.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override.",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    server_credentials: dict[UUID, dict[str, Any]] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="In-memory decrypted per-server MCP credentials (never serialized or checkpointed).",
    )
    soft_cycle_checkpoint: int = Field(
        default_factory=lambda: settings.AGENT_SOFT_CYCLE_CHECKPOINT,
        ge=1,
        description="Resumable soft cycle checkpoint threshold (replaces arbitrary hard tool caps).",
    )
    per_step_timeout_sec: float = Field(
        default=20.0,
        ge=1.0,
        le=120.0,
        description="Maximum seconds allowed for a single tool invocation.",
    )
    raise_on_connection_error: bool = Field(
        default=True,
        description="Propagate MCP connection errors so LangGraph checkpoints allow exact-node resume.",
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, q: str) -> str:
        return q.strip()


class MultiStepResponse(BaseModel):
    """Grounded multi-source response produced by the multi-step ReAct route."""

    route: PipelineRoute = Field(
        default=PipelineRoute.MULTI_STEP,
        description="Pipeline route that produced this response.",
    )
    status: Literal["completed", "blocked", "paused_checkpoint"] = Field(
        default="completed",
        description="Terminal or paused status of the multi-step ReAct execution.",
    )
    model_answer: str = Field(description="Final verified multi-source answer.")
    grounded: bool = Field(
        default=True,
        description="False when retrieved evidence was empty and the model responded cautiously.",
    )
    verification_passed: bool = Field(
        default=True,
        description="True when the ChildLabourer Verify gate confirmed task completion.",
    )
    cycles_used: int = Field(default=0, ge=0, description="Total ReAct cycles executed.")
    blocker_reason: str | None = Field(
        default=None,
        description="Structured blocker explanation when status == 'blocked'.",
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Decomposed search sub-queries executed during initial retrieval.",
    )
    steps: list[MultiStepStepLog] = Field(
        default_factory=list,
        description="Ordered log of steps executed.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated retrieved chunks supporting the answer.",
    )
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="MCP tool calls executed across ReAct cycles.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Main LLM model used for synthesis.",
    )
    latency_ms: float = Field(description="Total route execution time in milliseconds.")


# ===========================================================================================
# TOP-LEVEL ROUTER ORCHESTRATION DISPATCH REQUEST
# ===========================================================================================


class RouterDispatchRequest(BaseModel):
    """Unified input to `QueryRouter`'s compiled LangGraph classify-and-dispatch flow."""

    query: str = Field(default="", description="Incoming user message.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user UUID for memory read, RAG collection, and MCP tool scoping.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace UUID for Workspace Chat memory, RAG, and MCP scoping.",
    )
    channel_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace channel UUID for Workspace Canvas and MCP scoping.",
    )
    rag_collection_name: str | None = Field(
        default=None,
        description="Optional explicit Qdrant RAG collection override.",
    )
    sender_name: str | None = Field(
        default=None,
        description="Optional safe speaker display name for multi-user Workspace Chat.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation UUID string for memory read and turn inspection.",
    )
    graph_thread_id: str | None = Field(
        default=None,
        description="LangGraph checkpointer thread_id (typically str(run_id)) for durable resume.",
    )
    resume_from_checkpoint: bool = Field(
        default=False,
        description="When True, resumes a checkpointed multi_step/agentic run from its last node.",
    )
    resume_command: dict[str, Any] | None = Field(
        default=None,
        description="Optional payload passed into Command(resume=...) when resuming an interrupt.",
    )
    has_pending_hil: bool = Field(
        default=False,
        description="True when conversation has an active waiting_hil run (bypasses greetings).",
    )
    focus_topic_title: str | None = Field(
        default=None,
        description="Optional active focus topic title for classification follow-up awareness.",
    )
    recent_turn_hints: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Optional 1-3 compact recent turn hints for classifier context.",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Optional pre-fetched MemoryReadContext (skips internal memory read when set).",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned RAG document IDs in scope.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated chunks forwarded to retrieval routes.",
    )
    inline_images: list[InlineImageAttachment] = Field(
        default_factory=list,
        description="Optional direct multimodal images attached to this turn.",
    )
    inline_documents: list[InlineDocumentAttachment] = Field(
        default_factory=list,
        description="Optional fast-extracted inline document context for attached or still-ingesting docs.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user MCP tool policy allowlist.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override (forwarded to execution routes).",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    server_credentials: dict[UUID, dict[str, Any]] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="In-memory decrypted per-server MCP credentials (never serialized or checkpointed).",
    )
    per_step_timeout_sec: float = Field(
        default=20.0,
        ge=1.0,
        le=120.0,
        description="Per-tool timeout in seconds when dispatched to multi_step.",
    )
    approval_required_tools: set[str] = Field(
        default_factory=set,
        description="Tool names flagged requires_approval in mcp.user_tool_policies (enforced in agentic).",
    )
    checkpoint_state: dict[str, Any] | None = Field(
        default=None,
        description="Persisted HILCheckpoint JSON from agent.agent_runs when resuming a paused HIL run.",
    )
    hil_decision: "HILResumeDecision | None" = Field(
        default=None,
        description="User's approve/reject decision when resuming a paused HIL run.",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


# ===========================================================================================
# AGENTIC MODELS (SUPERVISOR + DYNAMIC SEND() CHILD LABOURERS + NATIVE LANGGRAPH INTERRUPT)
# ===========================================================================================


class SubTask(BaseModel):
    """Dynamic, tool-agnostic work assignment dispatched by the Supervisor to a ChildLabourer."""

    task_id: str = Field(min_length=1, max_length=64, description="Unique subtask ID in plan.")
    title: str = Field(min_length=1, max_length=200, description="Short human-readable task title.")
    goal: str = Field(default="", description="Concrete objective for this ChildLabourer.")
    instruction: str = Field(min_length=1, description="Execution directive for the ChildLabourer.")
    acceptance_criteria: list[str] = Field(
        default_factory=list,
        description="Criteria the ChildLabourer verifies before returning.",
    )
    tool_hints: list[str] = Field(
        default_factory=list,
        description="Optional capability hints seeding dynamic tool discovery.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Task IDs that must complete before this subtask runs.",
    )


class AgenticPlan(BaseModel):
    """Dynamic task plan produced/updated by the AgenticRouter Supervisor."""

    goal: str = Field(min_length=1, description="Overall user objective.")
    needs_clarification: bool = Field(
        default=False,
        description="True when required parameters are missing and the user must clarify first.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Clarifying question returned to the user when needs_clarification is True.",
    )
    subtasks: list[SubTask] = Field(
        default_factory=list,
        max_length=12,
        description="Dynamic subtasks assigned to parallel ChildLabourer workers.",
    )
    validation_criteria: list[str] = Field(
        default_factory=list,
        description="Overall goal acceptance criteria verified by supervisor_verify.",
    )


class SubTaskResult(BaseModel):
    """Verified outcome returned by a ChildLabourer back to the Supervisor."""

    task_id: str = Field(description="Completed SubTask ID.")
    title: str = Field(description="SubTask title.")
    status: Literal["succeeded", "blocked", "failed", "rejected", "skipped"] = Field(
        default="succeeded",
        description="Terminal outcome of this ChildLabourer assignment.",
    )
    output: str = Field(default="", description="Verified worker deliverable / findings.")
    cycles_used: int = Field(default=0, ge=0, description="ReAct cycles spent by this worker.")
    verification_passed: bool = Field(default=True, description="Whether worker verification passed.")
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="Tool calls made while executing this subtask.",
    )
    error: str | None = Field(default=None, description="Blocker, error, or rejection reason.")


class HILResumeDecision(BaseModel):
    """User's approval or rejection payload passed into LangGraph Command(resume=...)."""

    approved: bool = Field(description="True to execute the paused action, False to reject it.")
    user_feedback: str | None = Field(
        default=None,
        description="Optional user guidance or reason for rejection.",
    )


class AgenticRequest(BaseModel):
    """Input payload for the Supervisor + Send() ChildLabourer AgenticRouter LangGraph pipeline."""

    query: str = Field(default="", description="User prompt or resume guidance.")
    user_id: UUID | None = Field(
        default=None,
        description="Owning user UUID for RAG collection and MCP tool scoping.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace UUID for Workspace Chat scoping.",
    )
    channel_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace channel UUID for Workspace Canvas and MCP scoping.",
    )
    rag_collection_name: str | None = Field(
        default=None,
        description="Optional explicit Qdrant RAG collection override.",
    )
    sender_name: str | None = Field(
        default=None,
        description="Optional safe speaker display name for multi-user Workspace Chat.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation UUID string.",
    )
    graph_thread_id: str | None = Field(
        default=None,
        description="LangGraph checkpointer thread_id (typically str(run_id)) for durable resume.",
    )
    resume_from_checkpoint: bool = Field(
        default=False,
        description="When True, resumes the checkpointed graph from its last saved node.",
    )
    resume_command: dict[str, Any] | None = Field(
        default=None,
        description="Payload passed to Command(resume=...) when resuming native LangGraph interrupt().",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Full Topic Bucket memory context from PersonalMemoryService.read_context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned RAG document IDs in scope.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated chunks seeding ChildLabourer workers.",
    )
    inline_images: list[InlineImageAttachment] = Field(
        default_factory=list,
        description="Optional direct multimodal images attached to this turn.",
    )
    inline_documents: list[InlineDocumentAttachment] = Field(
        default_factory=list,
        description="Optional fast-extracted inline document context for attached or still-ingesting docs.",
    )
    allowed_tool_names: set[str] | None = Field(
        default=None,
        description="Optional user MCP tool policy allowlist.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override (forwarded to execution routes).",
    )
    resolved_tools: list[ToolCatalogItem | ResolvedToolEntry] | None = Field(
        default=None,
        description="Optional post-RBAC tool catalog resolved via MCPRegistryService.resolve_user_tools().",
    )
    server_credentials: dict[UUID, dict[str, Any]] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
        description="In-memory decrypted per-server MCP credentials (never serialized or checkpointed).",
    )
    approval_required_tools: set[str] = Field(
        default_factory=set,
        description="Server-enforced tool names requiring HIL approval (from mcp.user_tool_policies).",
    )
    checkpoint_state: dict[str, Any] | None = Field(
        default=None,
        description="Persisted run checkpoint metadata (e.g., langgraph_thread_id) when resuming.",
    )
    hil_decision: HILResumeDecision | None = Field(
        default=None,
        description="User approval/rejection decision mapped onto Command(resume=...).",
    )
    soft_cycle_checkpoint: int = Field(
        default_factory=lambda: settings.AGENT_SOFT_CYCLE_CHECKPOINT,
        ge=1,
        description="Resumable soft cycle checkpoint threshold for Supervisor & ChildLabourer.",
    )
    per_step_timeout_sec: float = Field(
        default=25.0,
        ge=1.0,
        le=120.0,
        description="Timeout in seconds for a single worker tool call.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override.",
    )
    raise_on_connection_error: bool = Field(
        default=True,
        description="Propagate MCP connection errors so LangGraph checkpoints allow exact-node resume.",
    )

    @field_validator("query")
    @classmethod
    def strip_agentic_query(cls, value: str) -> str:
        return value.strip()


class AgenticResponse(BaseModel):
    """Structured final, blocked, or interrupt-paused response produced by the agentic route."""

    route: PipelineRoute = Field(
        default=PipelineRoute.AGENTIC,
        description="Pipeline route that produced this response.",
    )
    status: Literal[
        "completed",
        "waiting_hil",
        "clarification_needed",
        "blocked",
        "paused_checkpoint",
    ] = Field(
        default="completed",
        description="Terminal or paused status (caller must NOT record memory on waiting_hil/paused_checkpoint).",
    )
    model_answer: str = Field(
        description="Final deliverable, clarification prompt, blocker summary, or HIL approval prompt."
    )
    plan: AgenticPlan | None = Field(default=None, description="Executed or paused AgenticPlan.")
    task_results: list[SubTaskResult] = Field(
        default_factory=list,
        description="ChildLabourer execution results in completion order.",
    )
    pending_hil: dict[str, Any] | None = Field(
        default=None,
        description="Native LangGraph interrupt payload when status == 'waiting_hil' or 'paused_checkpoint'.",
    )
    blocker_reason: str | None = Field(
        default=None,
        description="Structured blocker reason when status == 'blocked'.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated retrieved chunks supporting the final output.",
    )
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="All MCP tool calls executed across ChildLabourer workers.",
    )
    validation_passed: bool = Field(
        default=True,
        description="True when deliverables passed supervisor_verify.",
    )
    validation_retries: int = Field(
        default=0,
        ge=0,
        description="Number of supervisor verify-and-replan cycles performed.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.MAIN_LLM_MODEL_NAME,
        description="Main LLM model used for orchestration.",
    )
    latency_ms: float = Field(description="Total route execution time in milliseconds.")


# ===========================================================================================
# UNIVERSAL CHILD LABOURER (DYNAMIC REACT WORKER) DTOs
# ===========================================================================================


class ChildLabourerObservation(BaseModel):
    """Single observed outcome from an action or tool execution inside ChildLabourer."""

    cycle: int = Field(ge=1, description="1-based ReAct cycle number.")
    action_type: Literal["tool_call", "reasoning", "hil_rejected"] = Field(
        default="tool_call",
        description="Category of observed action.",
    )
    tool_name: str | None = Field(
        default=None,
        description="MCP tool name executed (None for pure reasoning steps).",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments passed to the tool.",
    )
    success: bool = Field(default=True, description="Whether the action succeeded.")
    output: str = Field(default="", description="Compact serialized tool output or reasoning.")
    error: str | None = Field(default=None, description="Error or rejection reason if failed.")


class ChildLabourerInput(BaseModel):
    """Tool-agnostic task contract passed into the universal `ChildLabourer` subgraph."""

    task_id: str = Field(
        default="task_1",
        min_length=1,
        max_length=64,
        description="Unique actor/task identifier used for tracing and StagnationTracker isolation.",
    )
    title: str = Field(
        default="Execute task",
        min_length=1,
        max_length=200,
        description="Short human-readable task title.",
    )
    goal: str = Field(
        min_length=1,
        description="Primary objective the ChildLabourer must accomplish and verify.",
    )
    instruction: str = Field(
        min_length=1,
        description="Detailed execution directive or user prompt for this task.",
    )
    acceptance_criteria: list[str] = Field(
        default_factory=list,
        description="Concrete criteria checked during the Verify phase before completion.",
    )
    tool_hints: list[str] = Field(
        default_factory=list,
        description="Optional initial capability hints (e.g. from Supervisor) to seed discovery.",
    )
    prior_context: str | None = Field(
        default=None,
        description="Optional upstream findings from earlier waves or prior turns.",
    )
    route: PipelineRoute = Field(
        default=PipelineRoute.AGENTIC,
        description="Owning route label used on emitted RouterStreamEvent envelopes.",
    )
    user_id: UUID | None = Field(
        default=None,
        description="Owning user UUID for RAG/MCP tenant scoping.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace UUID for Workspace Chat scoping.",
    )
    channel_id: UUID | None = Field(
        default=None,
        description="Optional owning workspace channel UUID for Workspace Canvas and MCP scoping.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Conversation thread ID for turn memory scoping.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional pinned RAG document IDs in scope.",
    )
    memory_context: MemoryReadContext | None = Field(
        default=None,
        description="Optional Topic Bucket conversation memory context.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional Folder + Conversation custom instructions.",
    )
    initial_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Optional pre-hydrated document chunks seeding this worker.",
    )
    inline_images: list[InlineImageAttachment] = Field(
        default_factory=list,
        description="Optional direct multimodal images attached to this turn.",
    )
    inline_documents: list[InlineDocumentAttachment] = Field(
        default_factory=list,
        description="Optional fast-extracted inline document previews attached to this turn.",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional per-request multimodal LLM model override.",
    )
    enable_hil: bool = Field(
        default=True,
        description="When True, HIL-flagged tools trigger native LangGraph interrupt().",
    )
    approval_required_tools: set[str] = Field(
        default_factory=set,
        description="Tool names requiring human approval before execution.",
    )
    per_step_timeout_sec: float = Field(
        default=25.0,
        ge=1.0,
        le=120.0,
        description="Timeout in seconds for a single MCP tool invocation.",
    )
    soft_cycle_checkpoint: int = Field(
        default_factory=lambda: settings.AGENT_SOFT_CYCLE_CHECKPOINT,
        ge=1,
        description="Resumable soft cycle checkpoint threshold (replaces hard tool caps).",
    )
    raise_on_connection_error: bool = Field(
        default=True,
        description=(
            "When True, MCP transport/connection errors propagate so LangGraph checkpoints "
            "preserve state for exact-node resume once the outage resolves."
        ),
    )


class ChildLabourerOutput(BaseModel):
    """Structured verified outcome returned by a `ChildLabourer` execution."""

    task_id: str = Field(description="Completed task ID.")
    title: str = Field(description="Completed task title.")
    status: Literal["succeeded", "blocked", "failed"] = Field(
        default="succeeded",
        description="Terminal outcome of this ChildLabourer run.",
    )
    output: str = Field(default="", description="Verified answer or work deliverable.")
    blocker_reason: str | None = Field(
        default=None,
        description="Structured explanation when status is 'blocked' or 'failed'.",
    )
    verification_passed: bool = Field(
        default=True,
        description="True when the Verify node confirmed acceptance criteria were met.",
    )
    verification_feedback: str | None = Field(
        default=None,
        description="Concise summary from the final Verify check.",
    )
    cycles_used: int = Field(default=0, ge=0, description="Number of ReAct cycles executed.")
    tool_calls: list[ToolCallTrace] = Field(
        default_factory=list,
        description="All MCP tool calls executed by this ChildLabourer.",
    )
    observations: list[ChildLabourerObservation] = Field(
        default_factory=list,
        description="Chronological observed action outcomes.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Deduplicated document citations gathered during execution.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Hydrated chunks collected during execution.",
    )
    latency_ms: float = Field(default=0.0, ge=0.0, description="Total worker execution time in ms.")


RouterDispatchRequest.model_rebuild()
