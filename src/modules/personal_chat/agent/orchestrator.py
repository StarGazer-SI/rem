import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
from decimal import Decimal
import time
from typing import Any
from uuid import UUID

from fastapi import Depends
from loguru import logger

from clients.langgraph_checkpointer import get_langgraph_checkpointer
from clients.postgres_client import postgres_session
from core.runtime_config import get_runtime_config
from core.settings import settings
from exceptions.app_exception import ConflictException, NotFoundException
from modules.coworkspace.latex import normalize_latex_markdown
from modules.mcp_server.registry.repository import MCPRegistryRepository
from modules.mcp_server.registry.service import MCPRegistryService, humanize_tool_name
from modules.model_memory.personal_chat.schema import (
    DelegatedTaskAction,
    HilDecisionAction,
    MemoryWriteRequest,
    TurnActionTrace,
    TurnToolAction,
)
from modules.model_memory.personal_chat.service import PersonalMemoryService
from modules.personal_chat.agent.attachment_loader import (
    AttachmentCandidate,
    AttachmentContextLoader,
    is_in_flight_status,
)
from modules.personal_chat.agent.model import (
    AgentRun,
    AgentStep,
    RunStatus,
    StepStatus,
    StepType,
)
from modules.personal_chat.agent.repository import (
    AgentRunRepository,
    quantize_cost,
)
from modules.personal_chat.agent.run_manager import (
    AgentRunManager,
    BufferedRunEvent,
    RunHandle,
    agent_run_manager,
)
from modules.personal_chat.agent.schema import (
    AgentRunListResponse,
    AgentRunResponse,
    AgentStepListResponse,
    AgentStepResponse,
    CancelRunResponse,
    ChatTurnResponse,
    RegenerateMessageRequest,
    ResumeRunRequest,
    SendChatMessageRequest,
    StartConversationMessageRequest,
)
from modules.personal_chat.agent.thought_sanitizer import (
    DEFAULT_MAX_THOUGHT_CHARS,
    sanitize_thought_text,
    sanitize_user_intent,
)
from modules.personal_chat.chat.model import (
    ConversationStatus,
    MessageRole,
    MessageStatus,
)
from modules.personal_chat.chat.repository import ChatRepository
from modules.personal_chat.chat.schema import (
    MessageAttachmentItem,
    MessageCitationItem,
)
from modules.personal_chat.chat.service import (
    ChatService,
    _resolve_active_path,
    get_personal_memory_service,
)
from modules.personal_chat.chat.title_generator import (
    ConversationTitleGenerator,
    DEFAULT_CONVERSATION_TITLE,
    is_default_conversation_title,
)
from modules.rag.document_source.schema import (
    build_highlight_snippet,
    extract_cited_indices,
    strip_invalid_citation_markers,
)
from modules.rag.ingestion_pipeline.model import IngestionStatus
from modules.rag.ingestion_pipeline.schema import is_image_mime_type
from modules.router.personal_chat.multimodal import DEFAULT_ATTACHMENT_PROMPT
from modules.router.personal_chat.query_router import QueryRouter
from modules.router.personal_chat.schema import RouterDispatchRequest
from modules.system.authentication.auth_repository import AuthenticationRepository
from modules.system.rbac.rbac_repository import RBACRepository
from modules.system.rbac.rbac_service import RBACService
from modules.system.session.session_repo import UserSessionRepository
from shares.route_enums import PipelineRoute
from utils.maintain_cache_key import MaintainCacheKeyUtils
from utils.pagination import decode_keyset_cursor, encode_keyset_cursor
from utils.schema_response import SchemaResponseDetails
from utils.tokenizer import count_tokens

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "bearer_token",
        "oauth_tokens",
        "encrypted_credentials",
        "password",
        "secret",
        "authorization",
        "access_token",
        "refresh_token",
    }
)

# Conservative default per-1M-token USD rates (strictly Decimal)
_DEFAULT_PROMPT_RATE_PER_1M = Decimal("0.150000")
_DEFAULT_COMPLETION_RATE_PER_1M = Decimal("0.600000")
_ONE_MILLION = Decimal("1000000")


def estimate_cost_usd(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    prompt_rate_per_1m: Decimal = _DEFAULT_PROMPT_RATE_PER_1M,
    completion_rate_per_1m: Decimal = _DEFAULT_COMPLETION_RATE_PER_1M,
) -> Decimal:
    """Compute exact Decimal USD cost (quantized to 6 decimal places, never float)."""
    p_cost = (Decimal(max(0, prompt_tokens)) * prompt_rate_per_1m) / _ONE_MILLION
    c_cost = (
        Decimal(max(0, completion_tokens)) * completion_rate_per_1m
    ) / _ONE_MILLION
    return quantize_cost(p_cost + c_cost)


def sanitize_step_payload(payload: Any, *, max_str_len: int = 1000) -> Any:
    """Strip secret keys and truncate oversized strings before saving to `agent.agent_steps`."""
    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        for k, v in payload.items():
            key_lower = str(k).lower()
            if key_lower in _SENSITIVE_KEYS:
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = sanitize_step_payload(v, max_str_len=max_str_len)
        return cleaned
    if isinstance(payload, list):
        return [sanitize_step_payload(item, max_str_len=max_str_len) for item in payload[:25]]
    if isinstance(payload, str) and len(payload) > max_str_len:
        return payload[:max_str_len] + "...[truncated]"
    return payload


def _map_step_type(raw_step: str) -> StepType:
    lowered = (raw_step or "").lower()
    if "retriev" in lowered or "subquer" in lowered or "discover" in lowered:
        return StepType.RAG_RETRIEVE
    if "tool" in lowered or "hil" in lowered:
        return StepType.TOOL_CALL
    if "doc" in lowered:
        return StepType.DOCUMENT_EDIT
    if "validat" in lowered or "verif" in lowered:
        return StepType.VALIDATION
    return StepType.SUBAGENT


def _run_to_response(run: AgentRun) -> AgentRunResponse:
    cp = getattr(run, "checkpoint_state", None)
    cp_dict = cp if isinstance(cp, dict) else {}
    return AgentRunResponse(
        id=run.id,
        conversation_id=run.conversation_id,
        owner_user_id=run.owner_user_id,
        trigger_message_id=run.trigger_message_id,
        response_message_id=run.response_message_id,
        route=run.route,
        status=run.status,
        router_reason=run.router_reason,
        plan_json=run.plan_json,
        model_name=run.model_name,
        prompt_tokens=run.prompt_tokens,
        completion_tokens=run.completion_tokens,
        estimated_cost_usd=quantize_cost(Decimal(str(run.estimated_cost_usd or 0))),
        latency_ms=run.latency_ms,
        error_message=run.error_message,
        resumable=bool(cp_dict.get("resumable")),
        pause_reason=(
            str(cp_dict["pause_reason"])
            if cp_dict.get("pause_reason") is not None
            else None
        ),
        started_at=run.started_at,
        completed_at=run.completed_at,
        created_at=run.created_at,
    )


def _step_to_response(step: AgentStep) -> AgentStepResponse:
    return AgentStepResponse(
        id=step.id,
        run_id=step.run_id,
        step_index=step.step_index,
        step_type=step.step_type,
        mcp_tool_id=step.mcp_tool_id,
        tool_display_name=humanize_tool_name(step.tool_name) if step.tool_name else None,
        status=step.status,
        input_payload=dict(step.input_payload or {}),
        output_payload=dict(step.output_payload) if step.output_payload else None,
        error_message=step.error_message,
        latency_ms=step.latency_ms,
        started_at=step.started_at,
        completed_at=step.completed_at,
    )


def get_query_router() -> QueryRouter:
    """DI provider for the compiled QueryRouter orchestrator backed by durable checkpointing."""
    return QueryRouter(
        memory_service=get_personal_memory_service(),
        checkpointer=get_langgraph_checkpointer(),
    )


def get_agent_run_manager() -> AgentRunManager:
    """DI provider returning the process-wide AgentRunManager singleton."""
    return agent_run_manager


# Human-friendly status labels for client-facing SSE progress events (never expose raw tool/route names).
_CLIENT_TOOL_LABELS: dict[str, tuple[str, str]] = {
    "run_duckdb_sql": ("Reading table...", "Finished reading table"),
    "list_tabular_tables": ("Inspecting available tables...", "Checked available tables"),
    "get_table_schema": ("Reading table schema...", "Read table schema"),
    "search_document_chunks": ("Searching documents...", "Searched documents"),
    "retrieve_documents": ("Searching documents...", "Searched documents"),
    "expand_chunk_context": ("Reading surrounding context...", "Read surrounding context"),
    "browse_document_outline": ("Reviewing document outline...", "Reviewed document outline"),
    "read_document_section": ("Reading document section...", "Read document section"),
    "inspect_image": ("Inspecting image...", "Inspected image"),
    "inspect_prev_turns": ("Reviewing earlier conversation...", "Reviewed earlier conversation"),
    "create_workspace_document": ("Drafting document...", "Created document"),
    "update_workspace_document": ("Updating document...", "Updated document"),
    "read_workspace_document": ("Reading document...", "Read document"),
    "list_workspace_documents": ("Checking documents...", "Checked documents"),
    "apply_document_edit": ("Updating document...", "Updated document"),
    "embed_existing_image": ("Embedding image...", "Embedded image"),
    "generate_chart_image": ("Generating chart...", "Generated chart"),
    "web_search": ("Searching the web...", "Searched the web"),
    "scrape_webpage": ("Reading webpage...", "Read webpage"),
}

_CLIENT_STEP_LABELS: dict[str, tuple[str, str]] = {
    "retrieve": ("Searching your documents…", "Searched your documents"),
    "retrieval": ("Searching your documents…", "Searched your documents"),
    "retrieve_all": ("Searching your documents…", "Searched your documents"),
    "crag_rewrite": ("Broadening search across your files…", "Refined document search"),
    "plan_subqueries": ("Analyzing your question…", "Focused search strategy"),
    "plan_step": ("Evaluating next step…", "Determined next step"),
    "plan": ("Analyzing your request…", "Ready to proceed"),
    "supervisor_plan": ("Analyzing your request…", "Ready to proceed"),
    "discover_tools": ("Selecting workspace capabilities…", "Selected capabilities"),
    "verify": ("Double-checking against your sources…", "Verified findings"),
    "supervisor_verify": ("Double-checking against your sources…", "Verified findings"),
    "synthesize": ("Drafting response…", "Finished drafting response"),
    "tool_call": ("Checking workspace data…", "Finished checking data"),
}

_GENERIC_TASK_TITLES = frozenset(
    {
        "multi-step analytical investigation",
        "execute task",
        "task",
        "single_step",
        "multi_step",
    }
)


def _format_filename_list(raw_names: Any, *, max_shown: int = 2) -> list[str]:
    if not isinstance(raw_names, list):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_names:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        cleaned.append(name[:64])
        if len(cleaned) >= max_shown + 2:
            break
    return cleaned


def _describe_files(names: list[str], total_count: int = 0) -> str:
    if not names:
        return ""
    if len(names) == 1:
        extra = max(0, total_count - 1)
        return f"{names[0]} and {extra} other {'file' if extra == 1 else 'files'}" if extra > 0 else names[0]
    shown = names[:2]
    extra = max(len(names) - 2, total_count - len(shown), 0)
    if extra > 0:
        return f"{shown[0]}, {shown[1]}, and {extra} more"
    return f"{shown[0]} and {shown[1]}"


def _format_pages_detail(raw_pages: Any) -> str | None:
    if not isinstance(raw_pages, list):
        return None
    pages = sorted({int(p) for p in raw_pages if isinstance(p, int) and p > 0})[:4]
    if not pages:
        return None
    if len(pages) == 1:
        return f"Page {pages[0]}"
    return "Pages " + ", ".join(str(p) for p in pages)


def format_client_step_event(
    event_name: str,
    step_data: dict[str, Any],
) -> dict[str, Any]:
    """Translate raw internal tool/step metadata into smart, sanitized client SSE payloads.

    Combines Option 1 (contextual metadata like filenames, page hits, match counts,
    safe query snippets) with Option 3a (sanitized planner ``user_facing_intent``)
    while strictly stripping internal tool IDs, UUIDs, raw SQL, and router internals.
    """
    is_completed = event_name == "step_completed"
    idx = 1 if is_completed else 0

    raw_tool = str(step_data.get("tool_name") or step_data.get("tool") or "").strip().lower()
    raw_step = str(step_data.get("step") or step_data.get("task_type") or "").strip().lower()
    args = step_data.get("arguments") if isinstance(step_data.get("arguments"), dict) else {}

    user_intent = sanitize_user_intent(step_data.get("user_facing_intent"), max_len=110)
    detail: str | None = None
    sources: list[str] = []

    if raw_tool:
        pair = _CLIENT_TOOL_LABELS.get(raw_tool)
        if pair is None:
            if "sql" in raw_tool or "table" in raw_tool or "duckdb" in raw_tool:
                pair = ("Analyzing spreadsheet data…", "Calculated spreadsheet results")
            elif "image" in raw_tool or "vision" in raw_tool:
                pair = ("Inspecting image…", "Inspected image")
            elif "search" in raw_tool or "retriev" in raw_tool or "chunk" in raw_tool:
                pair = ("Searching your documents…", "Searched your documents")
            elif "turn" in raw_tool or "memory" in raw_tool:
                pair = ("Reviewing earlier conversation…", "Reviewed earlier conversation")
            elif "doc" in raw_tool:
                pair = ("Working on document…", "Updated document")
            else:
                pair = ("Using connected tool...", "Finished using tool")
        label = pair[idx]

        # Enrich with safe, sanitized query/title snippets on tool start.
        if not is_completed:
            raw_query = args.get("query") or args.get("search_query") or args.get("rewritten_query")
            safe_query = sanitize_user_intent(
                str(raw_query) if isinstance(raw_query, str) else None, max_len=64
            )
            raw_title = args.get("title") or args.get("document_title")
            safe_title = sanitize_user_intent(
                str(raw_title) if isinstance(raw_title, str) else None, max_len=56
            )
            if raw_tool == "web_search" and safe_query:
                label = f'Searching the web for "{safe_query}"…'
            elif raw_tool in {"search_document_chunks", "retrieve_documents"} and safe_query:
                label = f'Searching documents for "{safe_query}"…'
            elif raw_tool == "create_workspace_document" and safe_title:
                label = f'Drafting "{safe_title}"…'
            elif raw_tool in {"update_workspace_document", "apply_document_edit"} and safe_title:
                label = f'Updating "{safe_title}"…'
            elif raw_tool == "read_workspace_document" and safe_title:
                label = f'Reading "{safe_title}"…'
    elif raw_step in {"retrieval", "retrieve", "retrieve_all"}:
        if not is_completed:
            doc_names = _format_filename_list(step_data.get("doc_filenames"))
            doc_count = int(step_data.get("doc_count") or len(doc_names))
            sources = doc_names[:3]
            if doc_names:
                label = f"Searching {_describe_files(doc_names, doc_count)}…"
            else:
                label = "Searching your documents…"
            sub_q_count = step_data.get("sub_query_count")
            if isinstance(sub_q_count, int) and sub_q_count > 1:
                detail = f"Running {sub_q_count} focused lookups"
        else:
            chunk_count = int(step_data.get("chunk_count") or 0)
            src_names = _format_filename_list(step_data.get("source_filenames"))
            sources = src_names[:3]
            pages_detail = _format_pages_detail(step_data.get("pages"))
            if chunk_count > 0:
                noun = "passage" if chunk_count == 1 else "passages"
                if src_names:
                    label = f"Found {chunk_count} relevant {noun} in {_describe_files(src_names)}"
                else:
                    label = f"Found {chunk_count} relevant {noun}"
                detail = pages_detail
            else:
                label = "No matching passages found in your documents"
    elif raw_step == "crag_rewrite":
        if not is_completed:
            label = "Broadening search across your files…"
        else:
            chunk_count = int(step_data.get("chunk_count") or 0)
            if chunk_count > 0:
                noun = "passage" if chunk_count == 1 else "passages"
                label = f"Found {chunk_count} {noun} after refining search"
            else:
                label = "Refined document search"
    elif raw_step == "plan_subqueries":
        if not is_completed:
            doc_names = _format_filename_list(step_data.get("doc_filenames"))
            sources = doc_names[:3]
            label = (
                f"Analyzing how to search {_describe_files(doc_names)}…"
                if doc_names
                else "Analyzing your question…"
            )
        else:
            sub_count = int(step_data.get("sub_query_count") or len(step_data.get("sub_queries") or []))
            if user_intent:
                label = user_intent
                if sub_count > 1:
                    detail = f"{sub_count} focused lookups"
            elif sub_count > 1:
                label = f"Breaking lookup into {sub_count} focused angles"
            else:
                label = "Focused search strategy"
    elif raw_step == "supervisor_plan":
        cycle = int(step_data.get("cycle") or 1)
        if not is_completed:
            doc_names = _format_filename_list(step_data.get("doc_filenames"))
            sources = doc_names[:3]
            if cycle > 1:
                label = "Reviewing findings for next step…"
            elif doc_names:
                label = f"Analyzing your request across {_describe_files(doc_names)}…"
            else:
                label = "Analyzing your request…"
        else:
            decision = str(step_data.get("decision") or "").lower()
            raw_titles = step_data.get("task_titles")
            safe_titles = [
                t
                for item in (raw_titles if isinstance(raw_titles, list) else [])
                if (t := sanitize_user_intent(str(item), max_len=60))
                and t.lower() not in _GENERIC_TASK_TITLES
            ][:2]
            if user_intent:
                label = user_intent
                if safe_titles:
                    detail = " · ".join(safe_titles)
            elif decision == "verify":
                label = "Gathered enough evidence — double-checking"
            elif decision == "clarify":
                label = "Preparing a clarifying question"
            elif safe_titles:
                label = f"Investigating: {' & '.join(safe_titles)}"
            else:
                label = "Mapped out the next steps"
    elif raw_step == "plan_step":
        raw_title = step_data.get("title")
        safe_title = sanitize_user_intent(
            str(raw_title) if isinstance(raw_title, str) else None, max_len=64
        )
        if safe_title and safe_title.lower() in _GENERIC_TASK_TITLES:
            safe_title = None
        if not is_completed:
            label = f"Working on {safe_title}…" if safe_title else "Analyzing findings…"
        else:
            decision = str(step_data.get("decision") or "").lower()
            if user_intent:
                label = user_intent
            elif decision == "verify":
                label = "Ready to verify findings"
            elif safe_title:
                label = f"Progressing on {safe_title}"
            else:
                label = "Determined next step"
    elif raw_step in {"verify", "supervisor_verify"}:
        if not is_completed:
            label = "Double-checking against your sources…"
        else:
            passed = step_data.get("passed")
            label = "Verified findings" if passed is not False else "Refining answer for completeness"
    elif raw_step in _CLIENT_STEP_LABELS:
        label = _CLIENT_STEP_LABELS[raw_step][idx]
    else:
        label = "Completed step" if is_completed else "Analyzing…"

    payload: dict[str, Any] = {"label": label}
    if detail:
        payload["detail"] = detail
    if sources:
        payload["sources"] = sources
    if is_completed:
        payload["success"] = step_data.get("success", not bool(step_data.get("error")))
        if isinstance(step_data.get("latency_ms"), (int, float)):
            payload["latency_ms"] = step_data["latency_ms"]
    return payload


def _sanitize_done_payload_for_client(
    done_payload: dict[str, Any],
    *,
    run_id: UUID,
    conversation_id: UUID,
    user_message_id: UUID,
    assistant_message_id: UUID,
    user_message_created_at: datetime,
    assistant_message_created_at: datetime,
    final_answer: str,
) -> dict[str, Any]:
    """Build client-facing SSE `done` payload with timestamps and without internal route/tool names."""
    sanitized = {
        k: v
        for k, v in done_payload.items()
        if k not in {"route", "router_reason", "tool_traces", "plan", "sub_queries"}
    }
    sanitized.update(
        {
            "run_id": str(run_id),
            "conversation_id": str(conversation_id),
            "user_message_id": str(user_message_id),
            "assistant_message_id": str(assistant_message_id),
            "user_message_created_at": user_message_created_at.isoformat(),
            "assistant_message_created_at": assistant_message_created_at.isoformat(),
            "created_at": assistant_message_created_at.isoformat(),
            "model_answer": final_answer,
        }
    )
    return sanitized


class ChatOrchestratorService:
    """Detached background chat turn orchestrator with short-lived DB sessions & SSE event bus.

    Key architectural guarantees:
    1. NEVER holds a request-scoped DB session open across LLM streaming or background execution.
       Every DB interaction opens a short-lived `postgres_session()` transaction and closes it.
    2. Spawns the AI turn inside `AgentRunManager` (`asyncio.create_task`), decoupled from HTTP
       client lifetime—switching tabs, closing the browser, or sending a request in another chat
       NEVER interrupts an in-progress thought, tool call, or response generation.
    3. Re-attachable via `GET /runs/{run_id}/stream?after_seq=N`; cancellable ONLY via explicit
       `POST /runs/{run_id}/cancel` or graceful server shutdown.
    """

    def __init__(
        self,
        *,
        query_router: QueryRouter,
        memory_service: PersonalMemoryService,
        run_manager: AgentRunManager,
        session_factory_provider: Callable[[], Any] = postgres_session,
        mcp_tools_resolver: Callable[[UUID, Any], Any] | None = None,
        attachment_loader: AttachmentContextLoader | None = None,
        title_generator: ConversationTitleGenerator | None = None,
    ) -> None:
        self.query_router = query_router
        self.memory_service = memory_service
        self.run_manager = run_manager
        self._session_factory_provider = session_factory_provider
        self._mcp_tools_resolver = mcp_tools_resolver
        self._attachment_loader = attachment_loader or AttachmentContextLoader()
        self._title_generator = title_generator
        self._memory_write_locks: dict[UUID, asyncio.Lock] = {}

    def _get_title_generator(self) -> ConversationTitleGenerator:
        if self._title_generator is None:
            self._title_generator = ConversationTitleGenerator()
        return self._title_generator

    @staticmethod
    def _extract_attachment_ids_from_metadata(metadata_json: Any) -> list[UUID]:
        if not isinstance(metadata_json, dict):
            return []
        raw_list = metadata_json.get("attachments")
        if not isinstance(raw_list, list):
            return []
        ids: list[UUID] = []
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("document_id") or entry.get("documentId")
            if raw_id:
                try:
                    ids.append(UUID(str(raw_id)))
                except (ValueError, TypeError):
                    pass
        return list(dict.fromkeys(ids))

    async def _resolve_turn_attachments_and_candidates(
        self,
        *,
        chat_repo: Any,
        owner_user_id: UUID,
        explicit_doc_ids: list[UUID],
        pinned_doc_ids: list[UUID],
    ) -> tuple[list[dict[str, Any]], list[MessageAttachmentItem], list[AttachmentCandidate]]:
        """Validate explicit attachments and gather any still-ingesting pinned docs for carryover."""
        lookup_ids = list(dict.fromkeys([*explicit_doc_ids, *pinned_doc_ids]))
        if not lookup_ids or not hasattr(chat_repo, "get_owned_documents_by_ids"):
            if explicit_doc_ids:
                raise NotFoundException(
                    message="One or more attached documents were not found.",
                    error_code="DOCUMENT_NOT_FOUND",
                )
            return [], [], []

        docs = await chat_repo.get_owned_documents_by_ids(
            owner_user_id=owner_user_id,
            document_ids=lookup_ids,
        )
        docs_by_id = {doc.id: doc for doc in docs}

        missing_explicit = [did for did in explicit_doc_ids if did not in docs_by_id]
        if missing_explicit:
            raise NotFoundException(
                message="One or more attached documents were not found.",
                error_code="DOCUMENT_NOT_FOUND",
            )

        persisted_dicts: list[dict[str, Any]] = []
        attachment_items: list[MessageAttachmentItem] = []
        candidates: list[AttachmentCandidate] = []
        seen_candidate_ids: set[UUID] = set()

        for did in explicit_doc_ids:
            doc = docs_by_id[did]
            kind = "image" if is_image_mime_type(doc.mime_type) else "document"
            status_val = (
                doc.status
                if isinstance(doc.status, IngestionStatus)
                else IngestionStatus(str(doc.status))
            )
            persisted_dicts.append(
                {
                    "document_id": str(doc.id),
                    "filename": doc.filename,
                    "file_type": doc.file_type,
                    "mime_type": doc.mime_type,
                    "file_size_bytes": doc.file_size_bytes,
                    "kind": kind,
                    "status": status_val.value,
                }
            )
            attachment_items.append(
                MessageAttachmentItem(
                    document_id=doc.id,
                    filename=doc.filename,
                    file_type=doc.file_type,
                    mime_type=doc.mime_type,
                    file_size_bytes=doc.file_size_bytes,
                    kind=kind,
                    status=status_val,
                )
            )
            candidates.append(
                AttachmentCandidate(
                    document_id=doc.id,
                    filename=doc.filename,
                    file_type=doc.file_type,
                    mime_type=doc.mime_type,
                    storage_key=getattr(doc, "storage_key", None),
                    status=status_val,
                    file_size_bytes=doc.file_size_bytes,
                    explicitly_attached=True,
                )
            )
            seen_candidate_ids.add(doc.id)

        # Carry over any conversation-pinned documents that are STILL ingesting (Turn 2+ safety)
        for did in pinned_doc_ids:
            if did in seen_candidate_ids:
                continue
            doc = docs_by_id.get(did)
            if doc is None or is_image_mime_type(doc.mime_type):
                continue
            status_val = (
                doc.status
                if isinstance(doc.status, IngestionStatus)
                else IngestionStatus(str(doc.status))
            )
            if is_in_flight_status(status_val):
                candidates.append(
                    AttachmentCandidate(
                        document_id=doc.id,
                        filename=doc.filename,
                        file_type=doc.file_type,
                        mime_type=doc.mime_type,
                        storage_key=getattr(doc, "storage_key", None),
                        status=status_val,
                        file_size_bytes=doc.file_size_bytes,
                        explicitly_attached=False,
                    )
                )
                seen_candidate_ids.add(doc.id)

        return persisted_dicts, attachment_items, candidates

    def _require_session_factory(self) -> Any:
        factory = self._session_factory_provider()
        if factory is None:
            raise RuntimeError(
                "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
            )
        return factory

    async def _resolve_user_mcp_tools(
        self,
        *,
        db: Any,
        owner_user_id: UUID,
    ) -> tuple[list[Any] | None, set[str] | None, set[str], dict[UUID, dict[str, Any]]]:
        """Resolve live post-RBAC MCP tools & in-memory decrypted credentials inside a short DB tx."""
        if self._mcp_tools_resolver is not None:
            resolved = await self._mcp_tools_resolver(owner_user_id, db)
            if resolved is None:
                return None, None, set(), {}
            return (
                list(resolved.tools) if resolved.tools else None,
                set(resolved.allowed_tool_names) if resolved.tools else None,
                set(resolved.approval_required_tools),
                dict(getattr(resolved, "server_credentials", None) or {}),
            )

        try:
            cache_utils = MaintainCacheKeyUtils()
            rbac_svc = RBACService(
                rbac_repo=RBACRepository(db=db),
                auth_repo=AuthenticationRepository(db=db),
                session_repo=UserSessionRepository(db=db),
                cache_utils=cache_utils,
            )
            mcp_svc = MCPRegistryService(
                repo=MCPRegistryRepository(db=db),
                rbac_service=rbac_svc,
            )
            resolved = await mcp_svc.resolve_user_tools(user_id=owner_user_id)
            if not resolved.tools:
                return None, None, set(), {}
            return (
                list(resolved.tools),
                set(resolved.allowed_tool_names),
                set(resolved.approval_required_tools),
                dict(resolved.server_credentials or {}),
            )
        except Exception as exc:
            logger.warning(
                "Falling back to built-in FastMCP tools for user={} ({}: {}).",
                owner_user_id,
                type(exc).__name__,
                exc,
            )
            return None, None, set(), {}

    # ------------------------------------------------------------------
    # Pre-Run Setup (Short-Lived DB Transaction) + Spawn Detached Worker
    # ------------------------------------------------------------------

    async def start_new_conversation_turn(
        self,
        *,
        owner_user_id: UUID,
        payload: StartConversationMessageRequest,
    ) -> tuple[RunHandle, UUID, UUID, UUID, UUID]:
        """Atomically create a conversation + its first turn in ONE DB tx and spawn the detached worker.

        Guarantees that no empty conversation is ever created unless a real user message is persisted.
        Returns `(handle, conversation_id, run_id, user_msg_id, assistant_msg_id)`.
        """
        session_factory = self._require_session_factory()
        initial_title = payload.title or DEFAULT_CONVERSATION_TITLE
        should_auto_title = is_default_conversation_title(initial_title)

        async with session_factory() as db:
            chat_repo = ChatRepository(db=db)
            agent_repo = AgentRunRepository(db=db)
            chat_svc = ChatService(
                repo=chat_repo,
                memory_service=self.memory_service,
                s3_service=None,
            )

            if payload.folder_id is not None:
                folder = await chat_repo.get_owned_folder(
                    owner_user_id=owner_user_id,
                    folder_id=payload.folder_id,
                )
                if folder is None:
                    raise NotFoundException(
                        message="Folder not found.",
                        error_code="FOLDER_NOT_FOUND",
                    )

            # Validate explicit attachments BEFORE creating the conversation row
            persisted_attachments, attachment_items, explicit_candidates = (
                await self._resolve_turn_attachments_and_candidates(
                    chat_repo=chat_repo,
                    owner_user_id=owner_user_id,
                    explicit_doc_ids=list(payload.attachment_document_ids),
                    pinned_doc_ids=[],
                )
            )

            try:
                conv = await chat_repo.create_conversation(
                    owner_user_id=owner_user_id,
                    title=initial_title,
                    folder_id=payload.folder_id,
                    custom_instructions=payload.custom_instructions,
                    model_override=payload.model_override,
                )
                conversation_id = conv.id

                # Auto-pin non-image staged attachments to the newly created conversation
                if hasattr(chat_repo, "pin_document_to_conversation"):
                    for att_item in attachment_items:
                        if att_item.kind != "image":
                            await chat_repo.pin_document_to_conversation(
                                conversation_id=conversation_id,
                                document_id=att_item.document_id,
                                pinned_by_user_id=owner_user_id,
                            )

                effective_ctx = await chat_svc.resolve_effective_context(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                )
                resolved_tools, allowed_tool_names, hil_tools, server_creds = (
                    await self._resolve_user_mcp_tools(
                        db=db,
                        owner_user_id=owner_user_id,
                    )
                )

                # Carry over any still-ingesting folder-pinned documents alongside explicit attachments
                pinned_doc_ids = list(effective_ctx.pinned_document_ids or [])
                if pinned_doc_ids:
                    _, _, attachment_candidates = (
                        await self._resolve_turn_attachments_and_candidates(
                            chat_repo=chat_repo,
                            owner_user_id=owner_user_id,
                            explicit_doc_ids=list(payload.attachment_document_ids),
                            pinned_doc_ids=pinned_doc_ids,
                        )
                    )
                else:
                    attachment_candidates = explicit_candidates

                turn_index = 1
                effective_query = payload.content or DEFAULT_ATTACHMENT_PROMPT
                prompt_tokens_est = count_tokens(effective_query)
                model_name = (
                    effective_ctx.effective_model or settings.MAIN_LLM_MODEL_NAME
                )
                user_meta = (
                    {"attachments": persisted_attachments}
                    if persisted_attachments
                    else {}
                )

                user_msg = await agent_repo.create_message(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=None,
                    turn_index=turn_index,
                    role=MessageRole.USER,
                    content=payload.content,
                    status=MessageStatus.COMPLETED,
                    token_count=prompt_tokens_est,
                    metadata_json=user_meta,
                )
                assistant_msg = await agent_repo.create_message(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=user_msg.id,
                    turn_index=turn_index,
                    role=MessageRole.ASSISTANT,
                    content="",
                    status=MessageStatus.STREAMING,
                    model_name=model_name,
                )
                run = await agent_repo.create_run(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    trigger_message_id=user_msg.id,
                    response_message_id=assistant_msg.id,
                    route=PipelineRoute.SINGLE_STEP,
                    model_name=model_name,
                    status=RunStatus.RUNNING,
                )
                if hasattr(agent_repo, "update_conversation_after_turn"):
                    await agent_repo.update_conversation_after_turn(
                        conversation_id=conversation_id,
                        active_leaf_message_id=assistant_msg.id,
                        status=ConversationStatus.ACTIVE,
                        increment_turn_count=False,
                    )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

            run_id = run.id
            user_msg_id = user_msg.id
            assistant_msg_id = assistant_msg.id
            user_msg_created_at = getattr(user_msg, "created_at", None) or datetime.now(
                timezone.utc
            )

        dispatch_req = RouterDispatchRequest(
            query=effective_query,
            user_id=owner_user_id,
            thread_id=str(conversation_id),
            graph_thread_id=str(run_id),
            has_pending_hil=False,
            custom_instructions=effective_ctx.custom_instructions,
            document_ids=effective_ctx.pinned_document_ids or None,
            allowed_tool_names=allowed_tool_names,
            resolved_tools=resolved_tools,
            server_credentials=server_creds,
            approval_required_tools=hil_tools,
            model_name=model_name,
        )

        handle = self.run_manager.start_run(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            worker_factory=lambda h: self._execute_detached_run(
                handle=h,
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                run_id=run_id,
                user_message_id=user_msg_id,
                assistant_message_id=assistant_msg_id,
                user_message_created_at=user_msg_created_at,
                turn_index=turn_index,
                model_name=model_name,
                dispatch_req=dispatch_req,
                prompt_tokens_est=prompt_tokens_est,
                attachment_candidates=attachment_candidates,
                attachment_items=attachment_items,
                should_auto_title=should_auto_title,
                raw_user_content=payload.content,
            ),
        )
        return handle, conversation_id, run_id, user_msg_id, assistant_msg_id

    async def start_message_turn(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        payload: SendChatMessageRequest,
    ) -> tuple[RunHandle, UUID, UUID, UUID]:
        """Run pre-stream DB setup, spawn detached background worker, and return `(handle, run_id, user_msg_id, assistant_msg_id)`."""
        session_factory = self._require_session_factory()

        async with session_factory() as db:
            chat_repo = ChatRepository(db=db)
            agent_repo = AgentRunRepository(db=db)
            chat_svc = ChatService(
                repo=chat_repo,
                memory_service=self.memory_service,
                s3_service=None,
            )

            conv = await chat_repo.get_conversation_by_id(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            if conv is None:
                raise NotFoundException(
                    message="Conversation not found.",
                    error_code="CONVERSATION_NOT_FOUND",
                )
            if conv.status == ConversationStatus.WAITING_HIL:
                from modules.personal_chat.agent.hil_service import (
                    HILApprovalService,
                    parse_natural_language_hil_decision,
                )
                from modules.personal_chat.agent.schema import DecideHILRequest

                # Sweep any stale expired approvals first
                expired = await agent_repo.expire_stale_hil_approvals(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                )
                active_hil = await agent_repo.get_active_pending_hil_for_conversation(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                )
                if active_hil is None:
                    for exp in expired:
                        await agent_repo.update_run(
                            run_id=exp.run_id,
                            updates={
                                "status": RunStatus.FAILED,
                                "error_message": "Human-in-the-Loop approval expired.",
                                "completed_at": datetime.now(timezone.utc),
                            },
                        )
                        await agent_repo.release_document_locks_for_run(run_id=exp.run_id)
                    await agent_repo.update_conversation_status(
                        conversation_id=conversation_id,
                        status=ConversationStatus.ACTIVE,
                    )
                    await db.commit()
                else:
                    nl_decision = parse_natural_language_hil_decision(payload.content)
                    if nl_decision is not None:
                        pending_id = active_hil.id
                        await db.commit()
                        hil_svc = HILApprovalService(orchestrator=self)
                        return await hil_svc.decide_and_resume(
                            owner_user_id=owner_user_id,
                            approval_id=pending_id,
                            payload=DecideHILRequest(
                                decision=nl_decision,
                                user_feedback=payload.content,
                                stream=payload.stream,
                            ),
                        )
                    raise ConflictException(
                        message=(
                            "Conversation is awaiting Human-in-the-Loop approval before "
                            "accepting new messages. Approve or reject the pending action first."
                        ),
                        error_code="CONVERSATION_WAITING_HIL",
                        details={"approval_id": str(active_hil.id)},
                    )

            explicit_branch_edit = "parent_message_id" in payload.model_fields_set
            parent_id = (
                payload.parent_message_id
                if explicit_branch_edit
                else conv.active_leaf_message_id
            )
            branch_diverged = (
                explicit_branch_edit and parent_id != conv.active_leaf_message_id
            )
            if payload.parent_message_id is not None:
                parent_msg = await agent_repo.get_message_by_id(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    message_id=payload.parent_message_id,
                )
                if parent_msg is None:
                    raise NotFoundException(
                        message="Referenced parent_message_id not found in this conversation.",
                        error_code="PARENT_MESSAGE_NOT_FOUND",
                    )

            branch_active_asst_ids: list[UUID] | None = None
            if (
                branch_diverged
                and self.memory_service is not None
                and hasattr(chat_repo, "list_all_messages_for_conversation")
            ):
                if parent_id is None:
                    branch_active_asst_ids = []
                else:
                    all_msgs = await chat_repo.list_all_messages_for_conversation(
                        conversation_id=conversation_id,
                    )
                    ancestor_path = _resolve_active_path(all_msgs, parent_id)
                    branch_active_asst_ids = [
                        m.id for m in ancestor_path if m.role == MessageRole.ASSISTANT
                    ]

            effective_ctx = await chat_svc.resolve_effective_context(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            has_pending_hil = await agent_repo.has_pending_hil(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            resolved_tools, allowed_tool_names, hil_tools, server_creds = (
                await self._resolve_user_mcp_tools(
                    db=db,
                    owner_user_id=owner_user_id,
                )
            )

            persisted_attachments, attachment_items, attachment_candidates = (
                await self._resolve_turn_attachments_and_candidates(
                    chat_repo=chat_repo,
                    owner_user_id=owner_user_id,
                    explicit_doc_ids=list(payload.attachment_document_ids),
                    pinned_doc_ids=list(effective_ctx.pinned_document_ids or []),
                )
            )

            turn_index = await agent_repo.get_next_turn_index(
                conversation_id=conversation_id
            )
            raw_conv_title = getattr(conv, "title", None)
            should_auto_title = (
                turn_index == 1
                and isinstance(raw_conv_title, str)
                and is_default_conversation_title(raw_conv_title)
            )
            effective_query = payload.content or DEFAULT_ATTACHMENT_PROMPT
            prompt_tokens_est = count_tokens(effective_query)
            model_name = effective_ctx.effective_model or settings.MAIN_LLM_MODEL_NAME
            user_meta = (
                {"attachments": persisted_attachments}
                if persisted_attachments
                else {}
            )

            try:
                user_msg = await agent_repo.create_message(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=parent_id,
                    turn_index=turn_index,
                    role=MessageRole.USER,
                    content=payload.content,
                    status=MessageStatus.COMPLETED,
                    token_count=prompt_tokens_est,
                    metadata_json=user_meta,
                )
                assistant_msg = await agent_repo.create_message(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=user_msg.id,
                    turn_index=turn_index,
                    role=MessageRole.ASSISTANT,
                    content="",
                    status=MessageStatus.STREAMING,
                    model_name=model_name,
                )
                run = await agent_repo.create_run(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    trigger_message_id=user_msg.id,
                    response_message_id=assistant_msg.id,
                    route=PipelineRoute.SINGLE_STEP,
                    model_name=model_name,
                    status=RunStatus.RUNNING,
                )
                # Anchor the new turn on the active branch immediately so even an abrupt
                # cancel or server kill never causes the turn to vanish on hard refresh.
                if hasattr(agent_repo, "update_conversation_after_turn"):
                    await agent_repo.update_conversation_after_turn(
                        conversation_id=conversation_id,
                        active_leaf_message_id=assistant_msg.id,
                        status=ConversationStatus.ACTIVE,
                        increment_turn_count=False,
                    )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

            run_id = run.id
            user_msg_id = user_msg.id
            assistant_msg_id = assistant_msg.id
            user_msg_created_at = getattr(user_msg, "created_at", None) or datetime.now(timezone.utc)

        # Sync memory active branch BEFORE spawning the detached run so abandoned-branch
        # topics/turns never leak into an edited message branch.
        if branch_active_asst_ids is not None and self.memory_service is not None:
            try:
                await self.memory_service.on_branch_switch(
                    user_id=owner_user_id,
                    conversation_id=conversation_id,
                    active_assistant_message_ids=branch_active_asst_ids,
                )
            except Exception as exc:
                logger.warning(
                    "Memory branch sync on message edit failed for conv={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )

        # Spawn detached background task (DB session above is ALREADY closed!)
        dispatch_req = RouterDispatchRequest(
            query=effective_query,
            user_id=owner_user_id,
            thread_id=str(conversation_id),
            graph_thread_id=str(run_id),
            has_pending_hil=has_pending_hil,
            custom_instructions=effective_ctx.custom_instructions,
            document_ids=effective_ctx.pinned_document_ids or None,
            allowed_tool_names=allowed_tool_names,
            resolved_tools=resolved_tools,
            server_credentials=server_creds,
            approval_required_tools=hil_tools,
            model_name=model_name,
        )

        handle = self.run_manager.start_run(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            worker_factory=lambda h: self._execute_detached_run(
                handle=h,
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                run_id=run_id,
                user_message_id=user_msg_id,
                assistant_message_id=assistant_msg_id,
                user_message_created_at=user_msg_created_at,
                turn_index=turn_index,
                model_name=model_name,
                dispatch_req=dispatch_req,
                prompt_tokens_est=prompt_tokens_est,
                attachment_candidates=attachment_candidates,
                attachment_items=attachment_items,
                should_auto_title=should_auto_title,
                raw_user_content=payload.content,
            ),
        )
        return handle, run_id, user_msg_id, assistant_msg_id

    async def start_regenerate_turn(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        message_id: UUID,
        payload: RegenerateMessageRequest,
    ) -> tuple[RunHandle, UUID, UUID, UUID]:
        """Branch a new assistant sibling under the original user prompt and spawn a detached run."""
        session_factory = self._require_session_factory()

        async with session_factory() as db:
            chat_repo = ChatRepository(db=db)
            agent_repo = AgentRunRepository(db=db)
            chat_svc = ChatService(
                repo=chat_repo,
                memory_service=self.memory_service,
                s3_service=None,
            )

            conv = await chat_repo.get_conversation_by_id(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            if conv is None:
                raise NotFoundException(
                    message="Conversation not found.",
                    error_code="CONVERSATION_NOT_FOUND",
                )
            if conv.status == ConversationStatus.WAITING_HIL:
                raise ConflictException(
                    message="Conversation is awaiting Human-in-the-Loop approval.",
                    error_code="CONVERSATION_WAITING_HIL",
                )

            target_msg = await agent_repo.get_message_by_id(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                message_id=message_id,
            )
            if target_msg is None:
                raise NotFoundException(
                    message="Message not found in this conversation.",
                    error_code="MESSAGE_NOT_FOUND",
                )

            if target_msg.role == MessageRole.ASSISTANT and target_msg.parent_message_id:
                user_msg = await agent_repo.get_message_by_id(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    message_id=target_msg.parent_message_id,
                )
                if user_msg is None:
                    raise NotFoundException(
                        message="Triggering user message not found for regeneration.",
                        error_code="PARENT_MESSAGE_NOT_FOUND",
                    )
            else:
                user_msg = target_msg

            effective_ctx = await chat_svc.resolve_effective_context(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            resolved_tools, allowed_tool_names, hil_tools, server_creds = (
                await self._resolve_user_mcp_tools(
                    db=db,
                    owner_user_id=owner_user_id,
                )
            )
            regen_explicit_ids = self._extract_attachment_ids_from_metadata(
                getattr(user_msg, "metadata_json", None)
            )
            _, regen_attachment_items, regen_attachment_candidates = (
                await self._resolve_turn_attachments_and_candidates(
                    chat_repo=chat_repo,
                    owner_user_id=owner_user_id,
                    explicit_doc_ids=regen_explicit_ids,
                    pinned_doc_ids=list(effective_ctx.pinned_document_ids or []),
                )
            )
            model_name = effective_ctx.effective_model or settings.MAIN_LLM_MODEL_NAME
            user_query = (user_msg.content or "").strip() or DEFAULT_ATTACHMENT_PROMPT
            prompt_tokens_est = user_msg.token_count or count_tokens(user_query)

            regen_active_asst_ids: list[UUID] | None = None
            if (
                self.memory_service is not None
                and hasattr(chat_repo, "list_all_messages_for_conversation")
            ):
                prior_parent = getattr(user_msg, "parent_message_id", None)
                if prior_parent is None:
                    regen_active_asst_ids = []
                else:
                    all_msgs = await chat_repo.list_all_messages_for_conversation(
                        conversation_id=conversation_id,
                    )
                    ancestor_path = _resolve_active_path(all_msgs, prior_parent)
                    regen_active_asst_ids = [
                        m.id for m in ancestor_path if m.role == MessageRole.ASSISTANT
                    ]

            try:
                assistant_msg = await agent_repo.create_message(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=user_msg.id,
                    turn_index=user_msg.turn_index,
                    role=MessageRole.ASSISTANT,
                    content="",
                    status=MessageStatus.STREAMING,
                    model_name=model_name,
                )
                run = await agent_repo.create_run(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    trigger_message_id=user_msg.id,
                    response_message_id=assistant_msg.id,
                    route=PipelineRoute.SINGLE_STEP,
                    model_name=model_name,
                    status=RunStatus.RUNNING,
                )
                # Anchor the new turn on the active branch immediately so even an abrupt
                # cancel or server kill never causes the turn to vanish on hard refresh.
                if hasattr(agent_repo, "update_conversation_after_turn"):
                    await agent_repo.update_conversation_after_turn(
                        conversation_id=conversation_id,
                        active_leaf_message_id=assistant_msg.id,
                        status=ConversationStatus.ACTIVE,
                        increment_turn_count=False,
                    )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

            run_id = run.id
            user_msg_id = user_msg.id
            assistant_msg_id = assistant_msg.id
            user_msg_created_at = getattr(user_msg, "created_at", None) or datetime.now(timezone.utc)
            turn_index = user_msg.turn_index

        # Deactivate superseded assistant reply (and any downstream turns on old branch)
        # before the regenerated run reads conversation memory.
        if regen_active_asst_ids is not None and self.memory_service is not None:
            try:
                await self.memory_service.on_branch_switch(
                    user_id=owner_user_id,
                    conversation_id=conversation_id,
                    active_assistant_message_ids=regen_active_asst_ids,
                )
            except Exception as exc:
                logger.warning(
                    "Memory branch sync on regenerate failed for conv={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )

        dispatch_req = RouterDispatchRequest(
            query=user_query,
            user_id=owner_user_id,
            thread_id=str(conversation_id),
            graph_thread_id=str(run_id),
            has_pending_hil=False,
            custom_instructions=effective_ctx.custom_instructions,
            document_ids=effective_ctx.pinned_document_ids or None,
            allowed_tool_names=allowed_tool_names,
            resolved_tools=resolved_tools,
            server_credentials=server_creds,
            approval_required_tools=hil_tools,
            model_name=model_name,
        )

        handle = self.run_manager.start_run(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            worker_factory=lambda h: self._execute_detached_run(
                handle=h,
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                run_id=run_id,
                user_message_id=user_msg_id,
                assistant_message_id=assistant_msg_id,
                user_message_created_at=user_msg_created_at,
                turn_index=turn_index,
                model_name=model_name,
                dispatch_req=dispatch_req,
                prompt_tokens_est=prompt_tokens_est,
                increment_turn_count=False,
                attachment_candidates=regen_attachment_candidates,
                attachment_items=regen_attachment_items,
            ),
        )
        return handle, run_id, user_msg_id, assistant_msg_id

    async def start_resume_run(
        self,
        *,
        owner_user_id: UUID,
        run_id: UUID,
        payload: ResumeRunRequest,
    ) -> tuple[RunHandle, UUID, UUID, UUID]:
        """Resume a failed or soft-checkpoint-paused run from its exact LangGraph checkpoint."""
        existing_handle = self.run_manager.get_handle(
            run_id=run_id,
            owner_user_id=owner_user_id,
        )
        if existing_handle is not None and not existing_handle.finished:
            raise ConflictException(
                message="Agent run is already actively executing.",
                error_code="AGENT_RUN_ALREADY_RUNNING",
            )

        session_factory = self._require_session_factory()
        async with session_factory() as db:
            chat_repo = ChatRepository(db=db)
            agent_repo = AgentRunRepository(db=db)
            chat_svc = ChatService(
                repo=chat_repo,
                memory_service=self.memory_service,
                s3_service=None,
            )

            run = await agent_repo.get_run_by_id(
                owner_user_id=owner_user_id,
                run_id=run_id,
            )
            if run is None:
                raise NotFoundException(
                    message="Agent run not found.",
                    error_code="AGENT_RUN_NOT_FOUND",
                )
            if run.status == RunStatus.RUNNING:
                raise ConflictException(
                    message="Agent run is currently running.",
                    error_code="AGENT_RUN_ALREADY_RUNNING",
                )

            cp = run.checkpoint_state if isinstance(run.checkpoint_state, dict) else {}
            if not cp.get("resumable") or not cp.get("langgraph_thread_id"):
                raise ConflictException(
                    message="This agent run does not have a resumable LangGraph checkpoint.",
                    error_code="RUN_NOT_RESUMABLE",
                )
            pause_reason = str(cp.get("pause_reason") or "error")
            if pause_reason == "hil":
                raise ConflictException(
                    message="This run is awaiting Human-in-the-Loop approval; use the HIL decision endpoint.",
                    error_code="RUN_WAITING_HIL",
                )

            route_raw = cp.get("route") or run.route
            resume_route = (
                route_raw
                if isinstance(route_raw, PipelineRoute)
                else PipelineRoute(str(route_raw))
            )
            if resume_route not in (PipelineRoute.MULTI_STEP, PipelineRoute.AGENTIC):
                raise ConflictException(
                    message=f"Route '{resume_route.value}' does not support checkpoint resume.",
                    error_code="RUN_NOT_RESUMABLE",
                )

            conversation_id = run.conversation_id
            user_msg_id = run.trigger_message_id
            assistant_msg_id = run.response_message_id
            if assistant_msg_id is None:
                raise ConflictException(
                    message="Agent run has no target assistant message to resume.",
                    error_code="RUN_NOT_RESUMABLE",
                )

            trigger_msg = await agent_repo.get_message_by_id(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                message_id=user_msg_id,
            )
            user_query = trigger_msg.content if trigger_msg is not None else ""
            user_msg_created_at = (
                getattr(trigger_msg, "created_at", None) or datetime.now(timezone.utc)
            )
            turn_index = trigger_msg.turn_index if trigger_msg is not None else 1
            prompt_tokens_est = (
                trigger_msg.token_count
                if (trigger_msg is not None and trigger_msg.token_count)
                else count_tokens(user_query)
            )

            # Re-verify LIVE RBAC tools & fresh effective context on resume!
            effective_ctx = await chat_svc.resolve_effective_context(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            resolved_tools, allowed_tool_names, hil_tools, server_creds = (
                await self._resolve_user_mcp_tools(
                    db=db,
                    owner_user_id=owner_user_id,
                )
            )
            model_name = effective_ctx.effective_model or run.model_name
            langgraph_thread_id = str(cp["langgraph_thread_id"])

            try:
                await agent_repo.update_run(
                    run_id=run_id,
                    updates={
                        "status": RunStatus.RUNNING,
                        "error_message": None,
                        "completed_at": None,
                    },
                )
                await agent_repo.update_message(
                    message_id=assistant_msg_id,
                    updates={"status": MessageStatus.STREAMING},
                )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        resume_cmd: dict[str, Any] | None = None
        if pause_reason == "soft_checkpoint":
            resume_cmd = {"user_guidance": payload.user_guidance}

        dispatch_req = RouterDispatchRequest(
            query=payload.user_guidance or user_query,
            user_id=owner_user_id,
            thread_id=str(conversation_id),
            graph_thread_id=langgraph_thread_id,
            resume_from_checkpoint=(resume_cmd is None),
            resume_command=resume_cmd,
            custom_instructions=effective_ctx.custom_instructions,
            document_ids=effective_ctx.pinned_document_ids or None,
            allowed_tool_names=allowed_tool_names,
            resolved_tools=resolved_tools,
            server_credentials=server_creds,
            approval_required_tools=hil_tools,
            checkpoint_state=cp,
            model_name=model_name,
        )

        handle = self.run_manager.start_run(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            worker_factory=lambda h: self._execute_detached_run(
                handle=h,
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                run_id=run_id,
                user_message_id=user_msg_id,
                assistant_message_id=assistant_msg_id,
                user_message_created_at=user_msg_created_at,
                turn_index=turn_index,
                model_name=model_name,
                dispatch_req=dispatch_req,
                prompt_tokens_est=prompt_tokens_est,
                increment_turn_count=False,
                resume_route=resume_route,
            ),
        )
        return handle, run_id, user_msg_id, assistant_msg_id

    # ------------------------------------------------------------------
    # Detached Background Worker (Survives HTTP Disconnect / Tab Switch)
    # ------------------------------------------------------------------

    async def _enrich_citations_isolated(
        self,
        *,
        owner_user_id: UUID,
        raw_citations: list[dict[str, Any]],
        answer_text: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Enrich raw router citations with human filenames, ChunkAsset links, image URLs, and SSE dicts.

        Returns ``(enriched_internal_citations, client_sse_citations)`` using a short-lived DB
        lookup for Document & ChunkAsset metadata without holding any session across streaming.
        """
        if not raw_citations:
            return [], []

        doc_ids: list[UUID] = []
        image_chunk_ids: list[UUID] = []
        for c in raw_citations:
            raw_did = c.get("document_id")
            if raw_did:
                try:
                    doc_ids.append(UUID(str(raw_did)))
                except (ValueError, TypeError):
                    pass
            raw_type = str(c.get("citation_type") or c.get("chunk_type") or "").lower()
            raw_cid = c.get("chunk_id") or c.get("qdrant_chunk_id")
            if raw_cid and raw_type in ("image", "image_asset"):
                try:
                    image_chunk_ids.append(UUID(str(raw_cid)))
                except (ValueError, TypeError):
                    pass

        docs_by_id: dict[UUID, Any] = {}
        assets_by_chunk_id: dict[UUID, Any] = {}
        if doc_ids or image_chunk_ids:
            try:
                session_factory = self._require_session_factory()
                async with session_factory() as db:
                    chat_repo = ChatRepository(db=db)
                    if doc_ids and hasattr(chat_repo, "get_owned_documents_by_ids"):
                        docs = await chat_repo.get_owned_documents_by_ids(
                            owner_user_id=owner_user_id,
                            document_ids=doc_ids,
                        )
                        docs_by_id = {d.id: d for d in docs}
                    if image_chunk_ids and hasattr(
                        chat_repo, "get_owned_chunk_assets_by_chunk_ids"
                    ):
                        assets = await chat_repo.get_owned_chunk_assets_by_chunk_ids(
                            owner_user_id=owner_user_id,
                            chunk_ids=image_chunk_ids,
                        )
                        assets_by_chunk_id = {a.chunk_id: a for a in assets}
            except Exception as exc:
                logger.warning(
                    "Citation metadata hydration skipped ({}: {}).",
                    type(exc).__name__,
                    exc,
                )

        # Sign presigned download URLs for any image citations missing a hydrated image_url
        signed_urls_by_chunk_id: dict[UUID, str] = {}
        to_sign: list[tuple[UUID, str]] = []
        for c in raw_citations:
            if c.get("image_url"):
                continue
            raw_cid = c.get("chunk_id") or c.get("qdrant_chunk_id")
            if not raw_cid:
                continue
            try:
                cid_uuid = UUID(str(raw_cid))
            except (ValueError, TypeError):
                continue
            asset = assets_by_chunk_id.get(cid_uuid)
            storage_key = getattr(asset, "storage_key", None) if asset is not None else None
            if storage_key:
                to_sign.append((cid_uuid, storage_key))

        if to_sign:
            try:
                s3_svc = getattr(self._attachment_loader, "s3", None)
                if s3_svc is None:
                    from database.s3_service import S3StorageService

                    s3_svc = S3StorageService()

                async def _sign_one(cid: UUID, key: str) -> tuple[UUID, str | None]:
                    try:
                        url = await s3_svc.generate_download_url(
                            object_key=key,
                            expires_in=settings.EXPIRES_IN,
                        )
                        return cid, url
                    except Exception:
                        return cid, None

                signed = await asyncio.gather(*(_sign_one(cid, key) for cid, key in to_sign))
                signed_urls_by_chunk_id = {cid: url for cid, url in signed if url}
            except Exception as exc:
                logger.warning(
                    "Citation image URL signing skipped ({}: {}).",
                    type(exc).__name__,
                    exc,
                )

        cited_indices = extract_cited_indices(answer_text)
        enriched_internal: list[dict[str, Any]] = []
        client_sse: list[dict[str, Any]] = []

        for pos, raw in enumerate(raw_citations, start=1):
            entry = dict(raw)
            raw_idx = entry.get("citation_index")
            cit_idx = int(raw_idx) if isinstance(raw_idx, int) and raw_idx >= 1 else pos
            entry["citation_index"] = cit_idx

            doc_uuid: UUID | None = None
            if entry.get("document_id"):
                try:
                    doc_uuid = UUID(str(entry["document_id"]))
                except (ValueError, TypeError):
                    doc_uuid = None
            doc = docs_by_id.get(doc_uuid) if doc_uuid is not None else None

            chunk_id_val = entry.get("chunk_id") or entry.get("qdrant_chunk_id")
            chunk_uuid: UUID | None = None
            if chunk_id_val is not None:
                try:
                    chunk_uuid = UUID(str(chunk_id_val))
                except (ValueError, TypeError):
                    chunk_uuid = None
            chunk_asset = (
                assets_by_chunk_id.get(chunk_uuid) if chunk_uuid is not None else None
            )

            raw_type = str(
                entry.get("citation_type") or entry.get("chunk_type") or "text_chunk"
            ).lower()
            if raw_type in ("image", "image_asset") or chunk_asset is not None:
                normalized_type = "image_asset"
            elif raw_type in ("table", "tabular_sql", "duckdb_sql", "sql"):
                normalized_type = "tabular_sql"
            elif raw_type in ("url", "external_url", "web"):
                normalized_type = "external_url"
            else:
                normalized_type = raw_type or "text_chunk"

            chunk_asset_id = (
                getattr(chunk_asset, "id", None)
                if chunk_asset is not None
                else entry.get("chunk_asset_id")
            )
            image_url = entry.get("image_url") or (
                signed_urls_by_chunk_id.get(chunk_uuid) if chunk_uuid is not None else None
            )

            doc_filename = (
                getattr(doc, "filename", None)
                if doc is not None
                else entry.get("document_filename")
            )
            file_type = getattr(doc, "file_type", None) if doc is not None else entry.get("file_type")
            mime_type = getattr(doc, "mime_type", None) if doc is not None else entry.get("mime_type")
            section_path = entry.get("section_path") or entry.get("path")
            excerpt = str(entry.get("excerpt") or "").strip()[:2000] or None
            page_num = entry.get("page") if entry.get("page") is not None else entry.get("page_number")
            bbox = entry.get("bbox") if isinstance(entry.get("bbox"), list) else None
            if bbox is None and chunk_asset is not None:
                raw_bbox = getattr(chunk_asset, "bbox", None)
                if raw_bbox:
                    bbox = list(raw_bbox)
            cited_in_answer = (cit_idx in cited_indices) if cited_indices else True

            entry["citation_type"] = normalized_type
            entry["chunk_asset_id"] = chunk_asset_id
            entry["image_url"] = image_url
            entry["document_filename"] = doc_filename
            entry["file_type"] = file_type
            entry["mime_type"] = mime_type
            entry["section_path"] = section_path
            entry["excerpt"] = excerpt
            entry["bbox"] = bbox
            entry["cited_in_answer"] = cited_in_answer
            enriched_internal.append(entry)

            external_url = entry.get("external_url") or (
                entry.get("source")
                if normalized_type == "external_url"
                else None
            )
            source_title = entry.get("source_title")
            entry["external_url"] = external_url
            entry["source_title"] = source_title
            client_sse.append(
                {
                    "citationIndex": cit_idx,
                    "citationType": normalized_type,
                    "documentId": str(doc_uuid) if doc_uuid is not None else None,
                    "documentFilename": doc_filename,
                    "fileType": file_type,
                    "mimeType": mime_type,
                    "chunkAssetId": str(chunk_asset_id) if chunk_asset_id is not None else None,
                    "qdrantChunkId": str(chunk_id_val) if chunk_id_val is not None else None,
                    "pageNumber": page_num,
                    "sectionPath": section_path,
                    "excerpt": excerpt,
                    "snippet": build_highlight_snippet(excerpt),
                    "bbox": bbox,
                    "citedInAnswer": cited_in_answer,
                    "relevanceScore": entry.get("score") if entry.get("score") is not None else entry.get("relevance_score"),
                    "imageUrl": image_url,
                    "externalUrl": external_url,
                    "sourceTitle": source_title,
                }
            )

        return enriched_internal, client_sse

    async def _persist_step_isolated(
        self,
        *,
        run_id: UUID,
        step_index: int,
        step_data: dict[str, Any],
    ) -> None:
        session_factory = self._require_session_factory()
        step_name = str(step_data.get("step") or step_data.get("task_type") or "subtask")
        step_type = _map_step_type(step_name)
        failed = step_data.get("success") is False or bool(step_data.get("error"))
        status = StepStatus.FAILED if failed else StepStatus.SUCCEEDED
        latency_raw = step_data.get("latency_ms")
        latency_ms = int(latency_raw) if isinstance(latency_raw, (int, float)) and latency_raw >= 0 else None

        try:
            async with session_factory() as db:
                repo = AgentRunRepository(db=db)
                await repo.create_step(
                    run_id=run_id,
                    step_index=step_index,
                    step_type=step_type,
                    status=status,
                    tool_name=(
                        str(step_data["tool_name"])
                        if step_data.get("tool_name")
                        else None
                    ),
                    input_payload=sanitize_step_payload(
                        {"step": step_name, "arguments": step_data.get("arguments")}
                    ),
                    output_payload=sanitize_step_payload(step_data),
                    error_message=(
                        str(step_data["error"])[:500]
                        if step_data.get("error")
                        else None
                    ),
                    latency_ms=latency_ms,
                )
                await db.commit()
        except Exception as exc:
            logger.warning(
                "Incremental step logging failed for run={} step={} ({}: {}).",
                run_id,
                step_index,
                type(exc).__name__,
                exc,
            )

    @staticmethod
    def _build_turn_action_trace(
        *,
        route: PipelineRoute,
        done_payload: dict[str, Any],
        document_events: list[dict[str, Any]],
        dispatch_req: RouterDispatchRequest,
    ) -> TurnActionTrace | None:
        """Build a compact, secret-free `TurnActionTrace` persisted on `memory.memory_turns`."""
        tool_actions: list[TurnToolAction] = []
        raw_tool_calls = done_payload.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            for tc in raw_tool_calls[:20]:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("tool_name") or "").strip()
                if not tname:
                    continue
                raw_args = tc.get("arguments")
                args_summary = ""
                if isinstance(raw_args, dict) and raw_args:
                    safe_args = sanitize_step_payload(raw_args, max_str_len=120)
                    parts = [
                        f"{k}={v}"
                        for k, v in list(safe_args.items())[:4]
                        if v is not None and str(v).strip()
                    ]
                    args_summary = ", ".join(parts)[:240]
                tool_actions.append(
                    TurnToolAction(
                        tool=tname,
                        target=args_summary[:160] or None,
                        ok=bool(tc.get("success", True)),
                        note=(str(tc["error"])[:240] if tc.get("error") else None),
                    )
                )

        delegated_tasks: list[DelegatedTaskAction] = []
        raw_task_results = done_payload.get("task_results")
        if isinstance(raw_task_results, list):
            for tr in raw_task_results[:10]:
                if not isinstance(tr, dict):
                    continue
                title = str(tr.get("title") or tr.get("task_id") or "Sub-task").strip()[:160]
                status = str(tr.get("status") or "succeeded").strip()[:32]
                out_text = str(tr.get("output") or tr.get("error") or "").strip()
                outcome = " ".join(out_text.split())[:280] or None
                delegated_tasks.append(
                    DelegatedTaskAction(
                        title=title,
                        status=status,
                        outcome=outcome,
                    )
                )

        hil_decisions: list[HilDecisionAction] = []
        hil_dec = getattr(dispatch_req, "hil_decision", None)
        if hil_dec is not None:
            dec_val = str(getattr(hil_dec, "decision", "") or "").strip()[:32]
            tname = str(getattr(hil_dec, "tool_name", None) or "action").strip()[:160]
            if dec_val:
                hil_decisions.append(
                    HilDecisionAction(
                        action=tname,
                        decision=dec_val,
                    )
                )
        elif isinstance(getattr(dispatch_req, "resume_command", None), dict):
            rc = dispatch_req.resume_command
            dec_val = str(rc.get("decision") or "").strip()[:32]
            if dec_val:
                hil_decisions.append(
                    HilDecisionAction(
                        action=str(rc.get("tool_name") or "action").strip()[:160],
                        decision=dec_val,
                    )
                )

        docs_touched: list[str] = []
        seen_docs: set[str] = set()
        for ev in document_events:
            label = str(ev.get("title") or ev.get("document_id") or "").strip()
            if label and label not in seen_docs:
                seen_docs.add(label)
                docs_touched.append(label[:140])

        if not (tool_actions or delegated_tasks or hil_decisions or docs_touched):
            return TurnActionTrace(route=route.value)

        return TurnActionTrace(
            route=route.value,
            tools=tool_actions,
            delegated_tasks=delegated_tasks,
            hil_decisions=hil_decisions,
            documents_touched=docs_touched[:12],
        )

    def _schedule_background_memory_write(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        user_message_id: UUID,
        assistant_message_id: UUID,
        turn_index: int,
        user_query: str,
        assistant_answer: str,
        route_used: str | None = None,
        action_trace: TurnActionTrace | None = None,
    ) -> None:
        """Fire serialized background memory write with retry backoff on cross-replica lock busy."""
        if not assistant_answer.strip():
            return

        conv_lock = self._memory_write_locks.setdefault(conversation_id, asyncio.Lock())
        write_req = MemoryWriteRequest(
            user_id=owner_user_id,
            conversation_id=conversation_id,
            turn_index=turn_index,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            user_query=user_query,
            assistant_answer=assistant_answer,
            route_used=route_used,
            action_trace=action_trace,
        )

        async def _write_job() -> None:
            retry_delays = (0.75, 1.5, 3.0)
            try:
                async with conv_lock:
                    for attempt in range(len(retry_delays) + 1):
                        result = await self.memory_service.record_turn(write_req)
                        if (
                            getattr(result, "skipped", False)
                            and getattr(result, "skip_reason", None) == "write_lock_busy"
                            and attempt < len(retry_delays)
                        ):
                            await asyncio.sleep(retry_delays[attempt])
                            continue
                        break
            except Exception as exc:
                logger.warning(
                    "Background memory write failed for conv={} turn={} ({}: {}).",
                    conversation_id,
                    turn_index,
                    type(exc).__name__,
                    exc,
                )
            finally:
                # Reclaim idle per-conversation lock entry when no other waiter holds it
                if not conv_lock.locked():
                    self._memory_write_locks.pop(conversation_id, None)

        asyncio.create_task(_write_job(), name=f"memory-write-{conversation_id}-{turn_index}")

    async def _auto_title_conversation(
        self,
        *,
        handle: RunHandle,
        owner_user_id: UUID,
        conversation_id: UUID,
        user_query: str,
        attachment_filenames: list[str],
        assistant_answer: str | None = None,
    ) -> str | None:
        """Generate and conditionally persist a first-topic title, emitting a live SSE event."""
        try:
            generated = await self._get_title_generator().generate_title(
                user_query=user_query,
                assistant_answer=assistant_answer,
                attachment_filenames=attachment_filenames,
            )
            if not generated or is_default_conversation_title(generated):
                return None

            session_factory = self._require_session_factory()
            async with session_factory() as db:
                agent_repo = AgentRunRepository(db=db)
                if not hasattr(agent_repo, "update_conversation_title_if_default"):
                    return None
                updated = await agent_repo.update_conversation_title_if_default(
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    new_title=generated,
                )
                await db.commit()

            if not updated:
                return None

            if not handle.finished:
                await handle.publish(
                    event="conversation_title_updated",
                    route=None,
                    data={
                        "conversation_id": str(conversation_id),
                        "title": generated,
                    },
                )
            return generated
        except Exception as exc:
            logger.warning(
                "Auto-title update skipped for conv={} ({}: {}).",
                conversation_id,
                type(exc).__name__,
                exc,
            )
            return None

    async def _execute_detached_run(
        self,
        *,
        handle: RunHandle,
        owner_user_id: UUID,
        conversation_id: UUID,
        run_id: UUID,
        user_message_id: UUID,
        assistant_message_id: UUID,
        turn_index: int,
        model_name: str,
        dispatch_req: RouterDispatchRequest,
        prompt_tokens_est: int,
        increment_turn_count: bool = True,
        resume_route: PipelineRoute | None = None,
        user_message_created_at: datetime | None = None,
        attachment_candidates: list[AttachmentCandidate] | None = None,
        attachment_items: list[MessageAttachmentItem] | None = None,
        should_auto_title: bool = False,
        raw_user_content: str | None = None,
    ) -> ChatTurnResponse | None:
        start_ts = time.perf_counter()
        resolved_user_created_at = user_message_created_at or datetime.now(timezone.utc)
        resolved_attachments = list(attachment_items or [])
        attachment_filenames = [
            item.filename for item in resolved_attachments if item.filename
        ]
        user_text_for_title = (
            raw_user_content if raw_user_content is not None else dispatch_req.query
        ).strip()
        has_substantive_title_query = bool(
            user_text_for_title
            and user_text_for_title != DEFAULT_ATTACHMENT_PROMPT
            and len(user_text_for_title) >= 4
        )
        title_task: asyncio.Task[str | None] | None = None
        resolved_conversation_title: str | None = None
        selected_route = resume_route or PipelineRoute.SINGLE_STEP
        router_reason: str | None = None
        answer_tokens: list[str] = []
        emitted_thought_chars = 0
        raw_citations: list[dict[str, Any]] = []
        document_events: list[dict[str, Any]] = []
        done_payload: dict[str, Any] = {}
        pending_hil_payload: dict[str, Any] | None = None
        step_counter = 0

        await handle.publish(
            event="run_started",
            route=None,
            data={
                "run_id": str(run_id),
                "conversation_id": str(conversation_id),
                "user_message_id": str(user_message_id),
                "assistant_message_id": str(assistant_message_id),
                "user_message_created_at": resolved_user_created_at.isoformat(),
                "attachments": [
                    item.model_dump(mode="json", by_alias=True)
                    for item in resolved_attachments
                ],
                "resumed": resume_route is not None,
            },
        )

        # Kick off first-topic title generation in parallel when opening prompt has real text
        if should_auto_title and resume_route is None and has_substantive_title_query:
            title_task = asyncio.create_task(
                self._auto_title_conversation(
                    handle=handle,
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    user_query=user_text_for_title,
                    attachment_filenames=attachment_filenames,
                ),
                name=f"auto-title-{conversation_id}",
            )

        try:
            if attachment_candidates and resume_route is None:
                doc_candidates = [
                    c for c in attachment_candidates if not is_image_mime_type(c.mime_type)
                ]
                has_doc_candidates = bool(doc_candidates)
                doc_names = _format_filename_list(
                    [c.filename for c in doc_candidates if c.filename]
                )
                if has_doc_candidates:
                    read_label = (
                        f"Reading {_describe_files(doc_names, len(doc_candidates))}…"
                        if doc_names
                        else "Reading attached file…"
                    )
                    await handle.publish(
                        event="step_started",
                        route=None,
                        data={
                            "status": "running",
                            "label": read_label,
                            **({"sources": doc_names[:3]} if doc_names else {}),
                        },
                    )
                inline_images, inline_docs = await self._attachment_loader.load(
                    attachment_candidates
                )
                if has_doc_candidates:
                    done_label = (
                        f"Read {_describe_files(doc_names, len(doc_candidates))}"
                        if doc_names
                        else "Finished reading attached file"
                    )
                    await handle.publish(
                        event="step_completed",
                        route=None,
                        data={
                            "status": "completed",
                            "label": done_label,
                            **({"sources": doc_names[:3]} if doc_names else {}),
                        },
                    )
                if inline_images or inline_docs:
                    dispatch_req = dispatch_req.model_copy(
                        update={
                            "inline_images": inline_images,
                            "inline_documents": inline_docs,
                        }
                    )

            event_stream = (
                self.query_router.stream_resume(
                    route=resume_route,
                    request=dispatch_req,
                )
                if resume_route is not None
                else self.query_router.stream(dispatch_req)
            )
            async for router_event in event_stream:
                ev_name = router_event.event
                ev_route = router_event.route
                ev_data = dict(router_event.data or {})

                if ev_name == "route_selected":
                    # Capture internally for AgentRun audit/evals; never expose route choice in client SSE.
                    selected_route = ev_route
                    router_reason = ev_data.get("reason")
                    continue
                if ev_name == "token":
                    delta = str(ev_data.get("delta") or "")
                    if delta:
                        answer_tokens.append(delta)
                elif ev_name == "thought_delta":
                    raw_thought = str(ev_data.get("delta") or "")
                    if raw_thought and emitted_thought_chars < DEFAULT_MAX_THOUGHT_CHARS:
                        safe_thought = sanitize_thought_text(raw_thought)
                        if safe_thought:
                            remaining = DEFAULT_MAX_THOUGHT_CHARS - emitted_thought_chars
                            if emitted_thought_chars > 0:
                                prefix = "\n" if raw_thought.startswith("\n") else " "
                            else:
                                prefix = ""
                            piece = f"{prefix}{safe_thought}"[:remaining]
                            if piece:
                                emitted_thought_chars += len(piece)
                                await handle.publish(
                                    event="thought_delta",
                                    route=None,
                                    data={"delta": piece},
                                )
                    continue
                elif ev_name == "citations":
                    cits = ev_data.get("citations")
                    if isinstance(cits, list):
                        raw_list = [c for c in cits if isinstance(c, dict)]
                        enriched_internal, client_sse_cits = (
                            await self._enrich_citations_isolated(
                                owner_user_id=owner_user_id,
                                raw_citations=raw_list,
                                answer_text="".join(answer_tokens),
                            )
                        )
                        raw_citations = enriched_internal
                        await handle.publish(
                            event="citations",
                            route=None,
                            data={"citations": client_sse_cits},
                        )
                    continue
                elif ev_name == "step_started":
                    await handle.publish(
                        event="step_started",
                        route=None,
                        data=format_client_step_event("step_started", ev_data),
                    )
                    continue
                elif ev_name == "step_completed":
                    step_counter += 1
                    await self._persist_step_isolated(
                        run_id=run_id,
                        step_index=step_counter,
                        step_data=ev_data,
                    )
                    await handle.publish(
                        event="step_completed",
                        route=None,
                        data=format_client_step_event("step_completed", ev_data),
                    )
                    continue
                elif ev_name == "document_updated":
                    document_events.append(ev_data)
                elif ev_name == "hil_required":
                    pending_hil_payload = ev_data
                elif ev_name == "done":
                    # Defer client `done` frame until DB finalization completes so it carries
                    # the persisted assistant_message_created_at and strips internal route metadata.
                    done_payload = ev_data
                    continue

                await handle.publish(
                    event=ev_name,
                    route=None,
                    data=ev_data,
                )

            final_answer = (
                str(done_payload.get("model_answer") or "").strip()
                or "".join(answer_tokens).strip()
            )
            # Clean any out-of-range/hallucinated `[N]` markers and refresh cited_in_answer flags
            valid_cit_indices = {
                int(c.get("citation_index") or idx)
                for idx, c in enumerate(raw_citations, start=1)
            }
            final_answer = strip_invalid_citation_markers(final_answer, valid_cit_indices)
            final_answer = normalize_latex_markdown(final_answer)
            cited_in_final = extract_cited_indices(final_answer)
            citation_meta_map: dict[str, dict[str, Any]] = {}
            for idx, c in enumerate(raw_citations, start=1):
                c_idx = int(c.get("citation_index") or idx)
                c["citation_index"] = c_idx
                c["cited_in_answer"] = (c_idx in cited_in_final) if cited_in_final else True
                citation_meta_map[str(c_idx)] = {
                    "section_path": c.get("section_path") or c.get("path"),
                    "bbox": c.get("bbox"),
                    "cited_in_answer": c["cited_in_answer"],
                    "external_url": c.get("external_url"),
                    "source_title": c.get("source_title"),
                }

            final_model = str(done_payload.get("model_name") or model_name)
            completion_tokens_est = count_tokens(final_answer)
            prompt_rate, completion_rate = get_runtime_config().pricing_models.rate_for(
                final_model
            )
            cost_usd = estimate_cost_usd(
                prompt_tokens=prompt_tokens_est,
                completion_tokens=completion_tokens_est,
                prompt_rate_per_1m=prompt_rate,
                completion_rate_per_1m=completion_rate,
            )
            total_latency_ms = int((time.perf_counter() - start_ts) * 1000)

            is_waiting_hil = (
                pending_hil_payload is not None
                or done_payload.get("status") == "waiting_hil"
            )
            is_paused_checkpoint = done_payload.get("status") == "paused_checkpoint"
            is_paused = is_waiting_hil or is_paused_checkpoint

            final_run_status = (
                RunStatus.WAITING_HIL if is_paused else RunStatus.COMPLETED
            )
            final_conv_status = (
                ConversationStatus.WAITING_HIL
                if is_waiting_hil
                else ConversationStatus.ACTIVE
            )

            persisted_checkpoint: dict[str, Any] | None = None
            raw_hil_cp: dict[str, Any] = {}
            if is_paused:
                raw_cp = pending_hil_payload or done_payload.get("pending_hil") or {}
                raw_hil_cp = raw_cp if isinstance(raw_cp, dict) else {}
                persisted_checkpoint = {
                    **raw_hil_cp,
                    "langgraph_thread_id": dispatch_req.graph_thread_id or str(run_id),
                    "route": selected_route.value,
                    "resumable": True,
                    "pause_reason": "hil" if is_waiting_hil else "soft_checkpoint",
                }

            # Post-stream finalization in a fresh short-lived DB transaction
            session_factory = self._require_session_factory()
            async with session_factory() as db:
                agent_repo = AgentRunRepository(db=db)
                if is_waiting_hil:
                    step_counter += 1
                    hil_tool_name = (
                        str(raw_hil_cp.get("tool_name") or "").strip() or None
                    )
                    hil_args = sanitize_step_payload(
                        raw_hil_cp.get("proposed_payload")
                        if isinstance(raw_hil_cp.get("proposed_payload"), dict)
                        else {}
                    )
                    hil_step = await agent_repo.create_step(
                        run_id=run_id,
                        step_index=step_counter,
                        step_type=StepType.TOOL_CALL,
                        status=StepStatus.WAITING_HIL,
                        tool_name=hil_tool_name,
                        input_payload=hil_args if isinstance(hil_args, dict) else {},
                    )
                    friendly_hil_label = humanize_tool_name(hil_tool_name)
                    hil_row = await agent_repo.create_hil_approval(
                        run_id=run_id,
                        step_id=hil_step.id,
                        conversation_id=conversation_id,
                        owner_user_id=owner_user_id,
                        action_type=str(raw_hil_cp.get("action_type") or "mcp_tool_call"),
                        action_summary=str(
                            raw_hil_cp.get("action_summary")
                            or f"Approve execution of {friendly_hil_label}"
                        ),
                        proposed_payload={
                            "tool_name": hil_tool_name,
                            "task_id": raw_hil_cp.get("task_id"),
                            "arguments": hil_args,
                        },
                        ttl_sec=settings.HIL_APPROVAL_TTL_SEC,
                    )
                    if persisted_checkpoint is not None:
                        persisted_checkpoint["hil_approval_id"] = str(hil_row.id)
                        persisted_checkpoint["hil_expires_at"] = (
                            hil_row.expires_at.isoformat()
                        )
                assistant_meta: dict[str, Any] = {
                    "route": selected_route.value,
                    "run_id": str(run_id),
                }
                if citation_meta_map:
                    assistant_meta["citation_meta"] = citation_meta_map
                await agent_repo.update_message(
                    message_id=assistant_message_id,
                    updates={
                        "content": final_answer,
                        "status": MessageStatus.COMPLETED,
                        "model_name": final_model,
                        "token_count": completion_tokens_est,
                        "metadata_json": assistant_meta,
                    },
                )
                persisted_cits = (
                    await agent_repo.bulk_create_citations(
                        message_id=assistant_message_id,
                        citations=raw_citations,
                    )
                    if raw_citations
                    else []
                )
                assistant_completed_at = datetime.now(timezone.utc)
                await agent_repo.update_run(
                    run_id=run_id,
                    updates={
                        "route": selected_route,
                        "status": final_run_status,
                        "router_reason": router_reason,
                        "plan_json": done_payload.get("plan"),
                        "checkpoint_state": persisted_checkpoint,
                        "model_name": final_model,
                        "prompt_tokens": prompt_tokens_est,
                        "completion_tokens": completion_tokens_est,
                        "estimated_cost_usd": cost_usd,
                        "latency_ms": total_latency_ms,
                        "completed_at": assistant_completed_at,
                    },
                )
                await agent_repo.update_conversation_after_turn(
                    conversation_id=conversation_id,
                    active_leaf_message_id=assistant_message_id,
                    status=final_conv_status,
                    increment_turn_count=increment_turn_count,
                )
                await agent_repo.release_document_locks_for_run(run_id=run_id)
                hydrated_run = await agent_repo.get_run_by_id(
                    owner_user_id=owner_user_id,
                    run_id=run_id,
                )
                persisted_assistant_msg = (
                    await agent_repo.get_message_by_id(
                        owner_user_id=owner_user_id,
                        conversation_id=conversation_id,
                        message_id=assistant_message_id,
                    )
                    if hasattr(agent_repo, "get_message_by_id")
                    else None
                )
                assistant_msg_created_at = (
                    getattr(persisted_assistant_msg, "created_at", None)
                    or assistant_completed_at
                )
                await db.commit()

            await handle.publish(
                event="done",
                route=None,
                data=_sanitize_done_payload_for_client(
                    done_payload,
                    run_id=run_id,
                    conversation_id=conversation_id,
                    user_message_id=user_message_id,
                    assistant_message_id=assistant_message_id,
                    user_message_created_at=resolved_user_created_at,
                    assistant_message_created_at=assistant_msg_created_at,
                    final_answer=final_answer,
                ),
            )

            # Background Topic Bucket memory write (NEVER on waiting_hil or paused_checkpoint)
            if not is_paused:
                action_trace = self._build_turn_action_trace(
                    route=selected_route,
                    done_payload=done_payload,
                    document_events=document_events,
                    dispatch_req=dispatch_req,
                )
                self._schedule_background_memory_write(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    user_message_id=user_message_id,
                    assistant_message_id=assistant_message_id,
                    turn_index=turn_index,
                    user_query=dispatch_req.query,
                    assistant_answer=final_answer,
                    route_used=selected_route.value,
                    action_trace=action_trace,
                )

            # Finalize or trigger first-topic auto-title (bounded wait so stream never hangs)
            if should_auto_title and resume_route is None:
                if title_task is None:
                    title_task = asyncio.create_task(
                        self._auto_title_conversation(
                            handle=handle,
                            owner_user_id=owner_user_id,
                            conversation_id=conversation_id,
                            user_query=user_text_for_title,
                            attachment_filenames=attachment_filenames,
                            assistant_answer=final_answer,
                        ),
                        name=f"auto-title-{conversation_id}",
                    )
                    title_wait_sec = 4.0
                else:
                    title_wait_sec = 2.5

                try:
                    resolved_conversation_title = await asyncio.wait_for(
                        asyncio.shield(title_task),
                        timeout=title_wait_sec,
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    logger.debug(
                        "Auto-title for conv={} still running after {:.1f}s; continuing in background.",
                        conversation_id,
                        title_wait_sec,
                    )
                except Exception:
                    resolved_conversation_title = None

            raw_cit_by_idx = {
                int(c.get("citation_index") or idx): c
                for idx, c in enumerate(raw_citations, start=1)
            }
            cit_items = [
                MessageCitationItem(
                    id=c.id,
                    citation_index=c.citation_index,
                    citation_type=c.citation_type,
                    document_id=c.document_id,
                    document_filename=raw_cit_by_idx.get(c.citation_index, {}).get("document_filename"),
                    file_type=raw_cit_by_idx.get(c.citation_index, {}).get("file_type"),
                    mime_type=raw_cit_by_idx.get(c.citation_index, {}).get("mime_type"),
                    chunk_asset_id=c.chunk_asset_id,
                    tabular_table_id=c.tabular_table_id,
                    qdrant_chunk_id=c.qdrant_chunk_id,
                    page_number=c.page_number,
                    section_path=raw_cit_by_idx.get(c.citation_index, {}).get("section_path"),
                    relevance_score=c.relevance_score,
                    excerpt=c.excerpt,
                    bbox=raw_cit_by_idx.get(c.citation_index, {}).get("bbox"),
                    cited_in_answer=bool(
                        raw_cit_by_idx.get(c.citation_index, {}).get("cited_in_answer", True)
                    ),
                    external_url=raw_cit_by_idx.get(c.citation_index, {}).get("external_url"),
                    source_title=raw_cit_by_idx.get(c.citation_index, {}).get("source_title"),
                )
                for c in persisted_cits
            ]
            run_resp = (
                _run_to_response(hydrated_run)
                if hydrated_run is not None
                else AgentRunResponse(
                    id=run_id,
                    conversation_id=conversation_id,
                    owner_user_id=owner_user_id,
                    trigger_message_id=user_message_id,
                    response_message_id=assistant_message_id,
                    route=selected_route,
                    status=final_run_status,
                    router_reason=router_reason,
                    model_name=final_model,
                    prompt_tokens=prompt_tokens_est,
                    completion_tokens=completion_tokens_est,
                    estimated_cost_usd=cost_usd,
                    latency_ms=total_latency_ms,
                    started_at=datetime.now(timezone.utc),
                    completed_at=datetime.now(timezone.utc),
                    created_at=datetime.now(timezone.utc),
                )
            )
            turn_response = ChatTurnResponse(
                conversation_id=conversation_id,
                conversation_title=resolved_conversation_title,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                user_message_created_at=resolved_user_created_at,
                assistant_message_created_at=assistant_msg_created_at,
                attachments=resolved_attachments,
                run=run_resp,
                answer=final_answer,
                citations=cit_items,
                response_details=SchemaResponseDetails(
                    status=True,
                    description="Chat turn completed successfully.",
                    count=1,
                ),
            )
            await handle.mark_finished(turn_response)
            return turn_response

        except asyncio.CancelledError:
            logger.info("Detached agent run={} explicitly cancelled.", run_id)
            partial_answer = "".join(answer_tokens).strip()
            try:
                await asyncio.shield(
                    self._finalize_terminated_run(
                        run_id=run_id,
                        conversation_id=conversation_id,
                        assistant_message_id=assistant_message_id,
                        partial_answer=partial_answer,
                        msg_status=MessageStatus.CANCELLED,
                        run_status=RunStatus.CANCELLED,
                        error_message="Cancelled by user.",
                        start_ts=start_ts,
                        route=selected_route,
                        increment_turn_count=increment_turn_count,
                        raw_citations=raw_citations,
                    )
                )
            except asyncio.CancelledError:
                pass
            await handle.publish(
                event="error",
                route=None,
                data={
                    "code": "RUN_CANCELLED",
                    "message": "Generation cancelled by user.",
                    "run_id": str(run_id),
                    "user_message_id": str(user_message_id),
                    "assistant_message_id": str(assistant_message_id),
                    "partial_answer": partial_answer,
                },
            )
            await handle.mark_finished(None)
            raise

        except Exception as exc:
            logger.exception(
                "Detached agent run={} failed ({}: {}).",
                run_id,
                type(exc).__name__,
                exc,
            )
            partial_answer = "".join(answer_tokens).strip()
            resumable_on_error = selected_route in (
                PipelineRoute.MULTI_STEP,
                PipelineRoute.AGENTIC,
            )
            error_checkpoint: dict[str, Any] | None = (
                {
                    "langgraph_thread_id": dispatch_req.graph_thread_id or str(run_id),
                    "route": selected_route.value,
                    "resumable": True,
                    "pause_reason": "error",
                    "failed_error": f"{type(exc).__name__}: {exc}"[:500],
                }
                if resumable_on_error
                else None
            )
            await self._finalize_terminated_run(
                run_id=run_id,
                conversation_id=conversation_id,
                assistant_message_id=assistant_message_id,
                partial_answer=partial_answer,
                msg_status=MessageStatus.FAILED,
                run_status=RunStatus.FAILED,
                error_message=f"{type(exc).__name__}: {exc}"[:1000],
                start_ts=start_ts,
                route=selected_route,
                checkpoint_state=error_checkpoint,
                increment_turn_count=increment_turn_count,
                raw_citations=raw_citations,
            )
            await handle.publish(
                event="error",
                route=None,
                data={
                    "code": "RUN_FAILED",
                    "message": f"Chat execution failed: {type(exc).__name__}",
                    "run_id": str(run_id),
                    "resumable": resumable_on_error,
                },
            )
            await handle.mark_finished(None)
            return None

    async def _finalize_terminated_run(
        self,
        *,
        run_id: UUID,
        conversation_id: UUID | None = None,
        assistant_message_id: UUID,
        partial_answer: str,
        msg_status: MessageStatus,
        run_status: RunStatus,
        error_message: str,
        start_ts: float,
        route: PipelineRoute | None = None,
        checkpoint_state: dict[str, Any] | None = None,
        increment_turn_count: bool = True,
        raw_citations: list[dict[str, Any]] | None = None,
    ) -> None:
        """Short-lived cleanup transaction marking cancelled/failed, anchoring active leaf, saving partial citations & releasing locks."""
        try:
            session_factory = self._require_session_factory()
            async with session_factory() as db:
                repo = AgentRunRepository(db=db)
                terminated_meta: dict[str, Any] = {
                    "run_id": str(run_id),
                    "interrupted": True,
                    "cancelled": msg_status == MessageStatus.CANCELLED,
                }
                if route is not None:
                    terminated_meta["route"] = route.value
                await repo.update_message(
                    message_id=assistant_message_id,
                    updates={
                        "content": partial_answer,
                        "status": msg_status,
                        "token_count": count_tokens(partial_answer) if partial_answer else 0,
                        "metadata_json": terminated_meta,
                    },
                )
                if raw_citations:
                    try:
                        await repo.bulk_create_citations(
                            message_id=assistant_message_id,
                            citations=raw_citations,
                        )
                    except Exception:
                        pass
                run_updates: dict[str, Any] = {
                    "status": run_status,
                    "error_message": error_message,
                    "latency_ms": int((time.perf_counter() - start_ts) * 1000),
                    "completed_at": datetime.now(timezone.utc),
                }
                if route is not None:
                    run_updates["route"] = route
                if checkpoint_state is not None:
                    run_updates["checkpoint_state"] = checkpoint_state
                await repo.update_run(
                    run_id=run_id,
                    updates=run_updates,
                )
                if conversation_id is not None and hasattr(repo, "update_conversation_after_turn"):
                    await repo.update_conversation_after_turn(
                        conversation_id=conversation_id,
                        active_leaf_message_id=assistant_message_id,
                        status=ConversationStatus.ACTIVE,
                        increment_turn_count=increment_turn_count,
                    )
                await repo.release_document_locks_for_run(run_id=run_id)
                await db.commit()
        except Exception as exc:
            logger.warning(
                "Cleanup DB tx failed for terminated run={} ({}: {}).",
                run_id,
                type(exc).__name__,
                exc,
            )

    # ------------------------------------------------------------------
    # SSE Re-Attach, Explicit Cancel & Keyset Run History Queries
    # ------------------------------------------------------------------

    async def stream_run_sse(
        self,
        *,
        owner_user_id: UUID,
        run_id: UUID,
        after_seq: int = 0,
    ) -> AsyncIterator[str]:
        """Stream SSE frames for an active or recently finished run (safe to disconnect & re-attach)."""
        handle = self.run_manager.get_handle(
            run_id=run_id,
            owner_user_id=owner_user_id,
        )
        if handle is not None:
            async for buffered in handle.subscribe(after_seq=after_seq):
                yield buffered.to_sse()
            return

        # Verify ownership in Postgres before attempting Redis replay
        session_factory = self._require_session_factory()
        async with session_factory() as db:
            run = await AgentRunRepository(db=db).get_run_by_id(
                owner_user_id=owner_user_id,
                run_id=run_id,
            )
            if run is None:
                raise NotFoundException(
                    message="Agent run not found.",
                    error_code="AGENT_RUN_NOT_FOUND",
                )

        replayed: list[BufferedRunEvent] = await self.run_manager.subscribe_redis_replay(
            run_id=run_id,
            after_seq=after_seq,
        )
        for ev in replayed:
            yield ev.to_sse()

    async def cancel_run(
        self,
        *,
        owner_user_id: UUID,
        run_id: UUID,
    ) -> CancelRunResponse:
        session_factory = self._require_session_factory()
        async with session_factory() as db:
            run = await AgentRunRepository(db=db).get_run_by_id(
                owner_user_id=owner_user_id,
                run_id=run_id,
            )
            if run is None:
                raise NotFoundException(
                    message="Agent run not found.",
                    error_code="AGENT_RUN_NOT_FOUND",
                )
            current_status = run.status

        cancelled = await self.run_manager.cancel_run(
            run_id=run_id,
            owner_user_id=owner_user_id,
        )
        if cancelled:
            current_status = RunStatus.CANCELLED
        return CancelRunResponse(
            run_id=run_id,
            status=current_status,
            cancelled=cancelled,
            response_details=SchemaResponseDetails(
                status=True,
                description=(
                    "Agent run cancelled successfully."
                    if cancelled
                    else f"Agent run is already in terminal state '{current_status.value}'."
                ),
                count=1,
            ),
        )

    async def list_runs(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 20,
        cursor: str | None = None,
    ) -> AgentRunListResponse:
        cursor_ts, cursor_id = (
            decode_keyset_cursor(cursor) if cursor else (None, None)
        )
        session_factory = self._require_session_factory()
        async with session_factory() as db:
            conv = await ChatRepository(db=db).get_conversation_by_id(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            if conv is None:
                raise NotFoundException(
                    message="Conversation not found.",
                    error_code="CONVERSATION_NOT_FOUND",
                )
            rows, has_more = await AgentRunRepository(db=db).list_runs_by_conversation(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                limit=limit,
                cursor_ts=cursor_ts,
                cursor_id=cursor_id,
            )

        items = [_run_to_response(r) for r in rows]
        next_cursor = (
            encode_keyset_cursor(rows[-1].created_at, rows[-1].id)
            if (has_more and rows)
            else None
        )
        return AgentRunListResponse(
            conversation_id=conversation_id,
            runs=items,
            next_cursor=next_cursor,
            has_more=has_more,
            response_details=SchemaResponseDetails(
                status=True,
                description="Agent runs retrieved successfully.",
                count=len(items),
            ),
        )

    async def list_steps(
        self,
        *,
        owner_user_id: UUID,
        run_id: UUID,
    ) -> AgentStepListResponse:
        session_factory = self._require_session_factory()
        async with session_factory() as db:
            repo = AgentRunRepository(db=db)
            run = await repo.get_run_by_id(
                owner_user_id=owner_user_id,
                run_id=run_id,
            )
            if run is None:
                raise NotFoundException(
                    message="Agent run not found.",
                    error_code="AGENT_RUN_NOT_FOUND",
                )
            rows = await repo.list_steps_by_run(
                owner_user_id=owner_user_id,
                run_id=run_id,
            )
        items = [_step_to_response(r) for r in rows]
        return AgentStepListResponse(
            run_id=run_id,
            steps=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Agent run steps retrieved successfully.",
                count=len(items),
            ),
        )


def get_chat_orchestrator_service(
    query_router: QueryRouter = Depends(get_query_router),
    memory_service: PersonalMemoryService = Depends(get_personal_memory_service),
    run_manager: AgentRunManager = Depends(get_agent_run_manager),
) -> ChatOrchestratorService:
    """FastAPI DI factory for ChatOrchestratorService (keeps OpenAPI schema clean)."""
    return ChatOrchestratorService(
        query_router=query_router,
        memory_service=memory_service,
        run_manager=run_manager,
    )


__all__ = [
    "ChatOrchestratorService",
    "estimate_cost_usd",
    "sanitize_step_payload",
    "get_query_router",
    "get_agent_run_manager",
    "get_chat_orchestrator_service",
]
