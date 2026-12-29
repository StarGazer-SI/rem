from datetime import datetime, timezone
import re
from typing import Any, Literal
from uuid import UUID

from fastapi import Depends
from loguru import logger

from exceptions.app_exception import (
    ConflictException,
    ForbiddenException,
    NotFoundException,
)
from modules.mcp_server.registry.service import humanize_tool_name
from modules.personal_chat.agent.model import (
    HILApproval,
    HILStatus,
    RunStatus,
)
from modules.personal_chat.agent.orchestrator import (
    ChatOrchestratorService,
    get_chat_orchestrator_service,
)
from modules.personal_chat.agent.repository import AgentRunRepository
from modules.personal_chat.agent.run_manager import RunHandle
from modules.personal_chat.agent.schema import (
    DecideHILRequest,
    HILApprovalDetailResponse,
    HILApprovalListResponse,
    HILApprovalResponse,
)
from modules.personal_chat.chat.model import ConversationStatus, MessageStatus
from modules.personal_chat.chat.repository import ChatRepository
from modules.personal_chat.chat.service import ChatService
from modules.router.personal_chat.schema import HILResumeDecision, RouterDispatchRequest
from shares.route_enums import PipelineRoute
from utils.schema_response import SchemaResponseDetails
from utils.tokenizer import count_tokens

_PUNCT_CLEAN_RE = re.compile(r"[^\w\s]+")
_WHITESPACE_RE = re.compile(r"\s+")

_APPROVE_EXACT: frozenset[str] = frozenset(
    {
        "approve",
        "approved",
        "yes",
        "y",
        "ok",
        "okay",
        "proceed",
        "continue",
        "confirm",
        "confirmed",
        "go ahead",
        "yes proceed",
        "approved proceed",
        "i approve",
        "i approved",
        "i approved proceed",
        "approve it",
        "do it",
        "lgtm",
    }
)
_REJECT_EXACT: frozenset[str] = frozenset(
    {
        "reject",
        "rejected",
        "no",
        "n",
        "cancel",
        "deny",
        "denied",
        "stop",
        "abort",
        "decline",
        "do not proceed",
        "dont proceed",
        "no cancel",
        "i reject",
        "i rejected",
    }
)
_APPROVE_PREFIXES: tuple[str, ...] = (
    "approve ",
    "approved ",
    "i approve ",
    "i approved ",
    "yes proceed",
    "yes approve",
    "yes go ahead",
    "yes please",
    "ok proceed",
    "okay proceed",
    "go ahead ",
)
_REJECT_PREFIXES: tuple[str, ...] = (
    "reject ",
    "rejected ",
    "i reject ",
    "deny ",
    "cancel ",
    "no cancel",
    "no reject",
    "no stop",
    "no abort",
    "no do not",
    "no dont",
)


def parse_natural_language_hil_decision(
    text: str,
) -> Literal["approved", "rejected"] | None:
    """Deterministically parse natural-language chat replies when a conversation is WAITING_HIL.

    Prevents replies like ``"ok"`` or ``"I approved. Proceed."`` from falling through to
    ``snapshot`` greetings and routes them straight to the HIL resume state machine.
    """
    cleaned = _WHITESPACE_RE.sub(" ", _PUNCT_CLEAN_RE.sub(" ", (text or "").lower())).strip()
    if not cleaned:
        return None
    if cleaned in _APPROVE_EXACT or any(cleaned.startswith(p) for p in _APPROVE_PREFIXES):
        return "approved"
    if cleaned in _REJECT_EXACT or any(cleaned.startswith(p) for p in _REJECT_PREFIXES):
        return "rejected"
    return None


def _approval_to_response(row: HILApproval) -> HILApprovalResponse:
    payload = dict(row.proposed_payload or {})
    raw_tool_name = payload.pop("tool_name", None)
    tool_display_name = (
        humanize_tool_name(raw_tool_name)
        if isinstance(raw_tool_name, str) and raw_tool_name.strip()
        else None
    )
    return HILApprovalResponse(
        id=row.id,
        run_id=row.run_id,
        step_id=row.step_id,
        conversation_id=row.conversation_id,
        owner_user_id=row.owner_user_id,
        action_type=row.action_type,
        action_summary=row.action_summary,
        tool_display_name=tool_display_name,
        proposed_payload=payload,
        status=row.status,
        user_feedback=row.user_feedback,
        decided_at=row.decided_at,
        expires_at=row.expires_at,
        created_at=row.created_at,
    )


class HILApprovalService:
    """Durable Human-in-the-Loop approval state machine & LangGraph Command(resume=...) bridge.

    Security & concurrency invariants:
    1. Atomic conditional claim (`WHERE status='pending' AND expires_at > now()`) prevents
       concurrent double-click execution races (returns `409 Conflict`).
    2. Strict expiry enforcement: expired approvals are marked `EXPIRED`, release any held
       document locks, reset `conversations.status = 'active'`, and reject execution (`409`).
    3. Live RBAC re-verification on resume: re-calls `MCPRegistryService.resolve_user_tools`
       before executing an approved tool; if permissions were revoked or the MCP server was
       deactivated while paused, blocks execution with `403 Forbidden` and cleans up state.
    4. Never holds a PostgreSQL session open across resumed SSE streaming.
    """

    def __init__(self, *, orchestrator: ChatOrchestratorService) -> None:
        self.orchestrator = orchestrator

    async def _cleanup_expired_approvals(
        self,
        *,
        agent_repo: AgentRunRepository,
        owner_user_id: UUID,
        expired_rows: list[HILApproval],
    ) -> None:
        """Reset runs/conversations & release locks for newly expired HIL approvals."""
        for exp in expired_rows:
            await agent_repo.update_run(
                run_id=exp.run_id,
                updates={
                    "status": RunStatus.FAILED,
                    "error_message": "Human-in-the-Loop approval expired before decision.",
                    "completed_at": datetime.now(timezone.utc),
                },
            )
            await agent_repo.release_document_locks_for_run(run_id=exp.run_id)
            still_pending = await agent_repo.has_pending_hil(
                owner_user_id=owner_user_id,
                conversation_id=exp.conversation_id,
            )
            if not still_pending:
                await agent_repo.update_conversation_status(
                    conversation_id=exp.conversation_id,
                    status=ConversationStatus.ACTIVE,
                )

    async def list_pending(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID | None = None,
        limit: int = 50,
    ) -> HILApprovalListResponse:
        """Sweep stale expired rows and return the user's active pending HIL inbox."""
        session_factory = self.orchestrator._require_session_factory()
        async with session_factory() as db:
            agent_repo = AgentRunRepository(db=db)
            expired = await agent_repo.expire_stale_hil_approvals(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )
            if expired:
                await self._cleanup_expired_approvals(
                    agent_repo=agent_repo,
                    owner_user_id=owner_user_id,
                    expired_rows=expired,
                )
            rows = await agent_repo.list_pending_hil_approvals(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                limit=limit,
            )
            await db.commit()

        items = [_approval_to_response(r) for r in rows]
        return HILApprovalListResponse(
            approvals=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Pending HIL approvals retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_detail(
        self,
        *,
        owner_user_id: UUID,
        approval_id: UUID,
    ) -> HILApprovalDetailResponse:
        """Inspect a single HIL approval record (sweeping it to EXPIRED if past TTL)."""
        session_factory = self.orchestrator._require_session_factory()
        async with session_factory() as db:
            agent_repo = AgentRunRepository(db=db)
            row = await agent_repo.get_hil_approval_by_id(
                owner_user_id=owner_user_id,
                approval_id=approval_id,
            )
            if row is None:
                raise NotFoundException(
                    message="HIL approval not found.",
                    error_code="HIL_APPROVAL_NOT_FOUND",
                )
            now = datetime.now(timezone.utc)
            if row.status == HILStatus.PENDING and row.expires_at <= now:
                expired = await agent_repo.expire_stale_hil_approvals(
                    owner_user_id=owner_user_id,
                    conversation_id=row.conversation_id,
                )
                if expired:
                    await self._cleanup_expired_approvals(
                        agent_repo=agent_repo,
                        owner_user_id=owner_user_id,
                        expired_rows=expired,
                    )
                await db.commit()
                row = await agent_repo.get_hil_approval_by_id(
                    owner_user_id=owner_user_id,
                    approval_id=approval_id,
                )
                assert row is not None

        return HILApprovalDetailResponse(
            approval=_approval_to_response(row),
            response_details=SchemaResponseDetails(
                status=True,
                description="HIL approval retrieved successfully.",
                count=1,
            ),
        )

    async def decide_and_resume(
        self,
        *,
        owner_user_id: UUID,
        approval_id: UUID,
        payload: DecideHILRequest,
    ) -> tuple[RunHandle, UUID, UUID, UUID]:
        """Atomically claim a pending HIL approval, re-verify live RBAC, and resume LangGraph."""
        target_status = (
            HILStatus.APPROVED
            if payload.decision == "approved"
            else HILStatus.REJECTED
        )
        session_factory = self.orchestrator._require_session_factory()

        async with session_factory() as db:
            chat_repo = ChatRepository(db=db)
            agent_repo = AgentRunRepository(db=db)
            chat_svc = ChatService(
                repo=chat_repo,
                memory_service=self.orchestrator.memory_service,
                s3_service=None,
            )

            claimed = await agent_repo.claim_pending_hil_approval(
                owner_user_id=owner_user_id,
                approval_id=approval_id,
                target_status=target_status,
                user_feedback=payload.user_feedback,
            )

            if claimed is None:
                existing = await agent_repo.get_hil_approval_by_id(
                    owner_user_id=owner_user_id,
                    approval_id=approval_id,
                )
                if existing is None:
                    raise NotFoundException(
                        message="HIL approval not found.",
                        error_code="HIL_APPROVAL_NOT_FOUND",
                    )
                now = datetime.now(timezone.utc)
                if existing.status == HILStatus.EXPIRED or (
                    existing.status == HILStatus.PENDING and existing.expires_at <= now
                ):
                    if existing.status == HILStatus.PENDING:
                        expired = await agent_repo.expire_stale_hil_approvals(
                            owner_user_id=owner_user_id,
                            conversation_id=existing.conversation_id,
                        )
                        if expired:
                            await self._cleanup_expired_approvals(
                                agent_repo=agent_repo,
                                owner_user_id=owner_user_id,
                                expired_rows=expired,
                            )
                        await db.commit()
                    raise ConflictException(
                        message="This HIL approval has expired and can no longer be executed.",
                        error_code="HIL_APPROVAL_EXPIRED",
                    )
                raise ConflictException(
                    message=f"HIL approval was already decided (status={existing.status.value}).",
                    error_code="HIL_APPROVAL_ALREADY_DECIDED",
                )

            run = await agent_repo.get_run_by_id(
                owner_user_id=owner_user_id,
                run_id=claimed.run_id,
            )
            if run is None or run.response_message_id is None:
                await db.rollback()
                raise NotFoundException(
                    message="Associated agent run not found for this HIL approval.",
                    error_code="AGENT_RUN_NOT_FOUND",
                )

            existing_handle = self.orchestrator.run_manager.get_handle(
                run_id=run.id,
                owner_user_id=owner_user_id,
            )
            if existing_handle is not None and not existing_handle.finished:
                await db.rollback()
                raise ConflictException(
                    message="Associated agent run is already actively executing.",
                    error_code="AGENT_RUN_ALREADY_RUNNING",
                )

            cp = run.checkpoint_state if isinstance(run.checkpoint_state, dict) else {}
            langgraph_thread_id = str(cp.get("langgraph_thread_id") or run.id)
            proposed = dict(claimed.proposed_payload or {})
            gated_tool_name = (
                proposed.get("tool_name")
                if isinstance(proposed.get("tool_name"), str)
                else cp.get("tool_name")
            )

            # Re-verify LIVE RBAC permissions & mcp_servers.is_active BEFORE executing!
            resolved_tools, allowed_tool_names, hil_tools, server_creds = (
                await self.orchestrator._resolve_user_mcp_tools(
                    db=db,
                    owner_user_id=owner_user_id,
                )
            )
            if (
                target_status == HILStatus.APPROVED
                and gated_tool_name
                and allowed_tool_names is not None
                and gated_tool_name not in allowed_tool_names
            ):
                logger.warning(
                    "Blocking HIL approval={} resume for user={}: tool '{}' revoked or server inactive.",
                    approval_id,
                    owner_user_id,
                    gated_tool_name,
                )
                friendly_tool_label = humanize_tool_name(gated_tool_name)
                await agent_repo.update_run(
                    run_id=run.id,
                    updates={
                        "status": RunStatus.FAILED,
                        "error_message": (
                            f"Permission for tool '{friendly_tool_label}' was revoked "
                            "or its MCP server was deactivated before HIL resume."
                        ),
                        "completed_at": datetime.now(timezone.utc),
                    },
                )
                await agent_repo.update_message(
                    message_id=run.response_message_id,
                    updates={
                        "status": MessageStatus.FAILED,
                        "content": (
                            f"Approval blocked: your access to {friendly_tool_label} "
                            "was revoked or the connected integration is no longer active."
                        ),
                    },
                )
                await agent_repo.update_conversation_status(
                    conversation_id=run.conversation_id,
                    status=ConversationStatus.ACTIVE,
                )
                await agent_repo.release_document_locks_for_run(run_id=run.id)
                await db.commit()
                raise ForbiddenException(
                    message=(
                        f"Access to tool '{friendly_tool_label}' was revoked "
                        "or its MCP server is inactive."
                    ),
                    error_code="MCP_TOOL_PERMISSION_REVOKED",
                )

            effective_ctx = await chat_svc.resolve_effective_context(
                owner_user_id=owner_user_id,
                conversation_id=run.conversation_id,
            )
            trigger_msg = await agent_repo.get_message_by_id(
                owner_user_id=owner_user_id,
                conversation_id=run.conversation_id,
                message_id=run.trigger_message_id,
            )
            user_query = trigger_msg.content if trigger_msg is not None else ""
            turn_index = trigger_msg.turn_index if trigger_msg is not None else 1
            prompt_tokens_est = (
                trigger_msg.token_count
                if (trigger_msg is not None and trigger_msg.token_count)
                else count_tokens(user_query)
            )
            model_name = effective_ctx.effective_model or run.model_name
            conversation_id = run.conversation_id
            run_id = run.id
            user_msg_id = run.trigger_message_id
            assistant_msg_id = run.response_message_id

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
                await agent_repo.update_conversation_status(
                    conversation_id=conversation_id,
                    status=ConversationStatus.ACTIVE,
                )
                if target_status == HILStatus.REJECTED:
                    await agent_repo.release_document_locks_for_run(run_id=run_id)
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        approved_bool = target_status == HILStatus.APPROVED
        hil_decision = HILResumeDecision(
            approved=approved_bool,
            user_feedback=payload.user_feedback,
        )
        dispatch_req = RouterDispatchRequest(
            query=payload.user_feedback or user_query,
            user_id=owner_user_id,
            thread_id=str(conversation_id),
            graph_thread_id=langgraph_thread_id,
            has_pending_hil=True,
            resume_command=hil_decision.model_dump(mode="json"),
            hil_decision=hil_decision,
            custom_instructions=effective_ctx.custom_instructions,
            document_ids=effective_ctx.pinned_document_ids or None,
            allowed_tool_names=allowed_tool_names,
            model_name=model_name,
            resolved_tools=resolved_tools,
            server_credentials=server_creds,
            approval_required_tools=hil_tools,
            checkpoint_state=cp,
        )

        handle = self.orchestrator.run_manager.start_run(
            run_id=run_id,
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            worker_factory=lambda h: self.orchestrator._execute_detached_run(
                handle=h,
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                run_id=run_id,
                user_message_id=user_msg_id,
                assistant_message_id=assistant_msg_id,
                turn_index=turn_index,
                model_name=model_name,
                dispatch_req=dispatch_req,
                prompt_tokens_est=prompt_tokens_est,
                increment_turn_count=False,
                resume_route=PipelineRoute.AGENTIC,
            ),
        )
        return handle, run_id, user_msg_id, assistant_msg_id


def get_hil_approval_service(
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
) -> HILApprovalService:
    """FastAPI DI factory for HILApprovalService."""
    return HILApprovalService(orchestrator=orchestrator)


__all__ = [
    "HILApprovalService",
    "get_hil_approval_service",
    "parse_natural_language_hil_decision",
]
