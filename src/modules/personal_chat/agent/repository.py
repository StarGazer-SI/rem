from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from uuid import UUID

from fastapi import Depends
from sqlalchemy import func, select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from modules.personal_chat.agent.model import (
    AgentRun,
    AgentStep,
    HILApproval,
    HILStatus,
    RunStatus,
    StepStatus,
    StepType,
)
from modules.personal_chat.chat.model import (
    CitationType,
    Conversation,
    ConversationStatus,
    Message,
    MessageCitation,
    MessageRole,
    MessageStatus,
)
from modules.personal_chat.chat.title_generator import DEFAULT_CONVERSATION_TITLE
from modules.coworkspace.model import WorkspaceDocument
from shares.route_enums import PipelineRoute

_SCORE_QUANT = Decimal("0.0001")
_COST_QUANT = Decimal("0.000001")


def quantize_cost(value: Decimal) -> Decimal:
    return max(Decimal("0"), value).quantize(_COST_QUANT, rounding=ROUND_HALF_UP)


def quantize_score(value: float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(value)).quantize(_SCORE_QUANT, rounding=ROUND_HALF_UP)


class AgentRunRepository:
    """Async SQLAlchemy 2.0 flush-only repository for agent runs, steps, messages & citations."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Messages & Turn Indexing
    # ------------------------------------------------------------------

    async def get_message_by_id(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        message_id: UUID,
    ) -> Message | None:
        stmt = (
            select(Message)
            .where(
                Message.id == message_id,
                Message.conversation_id == conversation_id,
                Message.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def get_next_turn_index(self, *, conversation_id: UUID) -> int:
        stmt = select(func.coalesce(func.max(Message.turn_index), 0)).where(
            Message.conversation_id == conversation_id
        )
        max_idx = (await self.db.execute(stmt)).scalar_one()
        return int(max_idx or 0) + 1

    async def create_message(
        self,
        *,
        conversation_id: UUID,
        owner_user_id: UUID,
        parent_message_id: UUID | None,
        turn_index: int,
        role: MessageRole,
        content: str,
        status: MessageStatus = MessageStatus.COMPLETED,
        model_name: str | None = None,
        token_count: int | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> Message:
        msg = Message(
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
            parent_message_id=parent_message_id,
            turn_index=turn_index,
            role=role,
            content=content,
            status=status,
            model_name=model_name,
            token_count=token_count,
            metadata_json=metadata_json or {},
        )
        self.db.add(msg)
        await self.db.flush()
        return msg

    async def update_message(
        self,
        *,
        message_id: UUID,
        updates: dict[str, Any],
    ) -> None:
        stmt = (
            update(Message)
            .where(Message.id == message_id)
            .values(**updates)
        )
        await self.db.execute(stmt)
        await self.db.flush()

    async def bulk_create_citations(
        self,
        *,
        message_id: UUID,
        citations: list[dict[str, Any]],
    ) -> list[MessageCitation]:
        rows: list[MessageCitation] = []
        for idx, raw in enumerate(citations, start=1):
            raw_type = str(raw.get("citation_type") or raw.get("chunk_type") or "text_chunk").lower()
            if raw_type in ("image", "image_asset"):
                cit_type = CitationType.IMAGE_ASSET
            elif raw_type in ("table", "tabular_sql", "duckdb_sql", "sql"):
                cit_type = CitationType.TABULAR_SQL
            elif raw_type in ("url", "external_url", "web"):
                cit_type = CitationType.EXTERNAL_URL
            else:
                try:
                    cit_type = CitationType(raw_type)
                except ValueError:
                    cit_type = CitationType.TEXT_CHUNK

            raw_idx = raw.get("citation_index")
            resolved_idx = int(raw_idx) if isinstance(raw_idx, int) and raw_idx >= 1 else idx
            verbatim_excerpt = str(raw.get("excerpt") or "").strip()
            fallback_path = str(raw.get("section_path") or raw.get("path") or "").strip()
            resolved_excerpt = (verbatim_excerpt or fallback_path)[:2000] or None

            row = MessageCitation(
                message_id=message_id,
                citation_index=resolved_idx,
                citation_type=cit_type,
                document_id=raw.get("document_id"),
                chunk_asset_id=raw.get("chunk_asset_id"),
                tabular_table_id=raw.get("tabular_table_id"),
                qdrant_chunk_id=raw.get("chunk_id") or raw.get("qdrant_chunk_id"),
                page_number=raw.get("page") or raw.get("page_number"),
                relevance_score=quantize_score(raw.get("score") or raw.get("relevance_score")),
                excerpt=resolved_excerpt,
            )
            self.db.add(row)
            rows.append(row)
        if rows:
            await self.db.flush()
        return rows

    async def update_conversation_after_turn(
        self,
        *,
        conversation_id: UUID,
        active_leaf_message_id: UUID,
        status: ConversationStatus | None = None,
        increment_turn_count: bool = True,
    ) -> None:
        now = datetime.now(timezone.utc)
        values: dict[str, Any] = {
            "active_leaf_message_id": active_leaf_message_id,
            "last_message_at": now,
        }
        if status is not None:
            values["status"] = status
        if increment_turn_count:
            values["turn_count"] = Conversation.turn_count + 1

        stmt = (
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(**values)
        )
        await self.db.execute(stmt)
        await self.db.flush()

    async def update_conversation_title_if_default(
        self,
        *,
        conversation_id: UUID,
        owner_user_id: UUID,
        new_title: str,
    ) -> bool:
        """Atomically rename a conversation ONLY if its title is still the default ('New Chat').

        Prevents race conditions from overwriting a user's manual rename or explicit custom title.
        """
        cleaned = new_title.strip()[:255]
        if not cleaned:
            return False
        stmt = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == owner_user_id,
                func.lower(func.trim(Conversation.title))
                == DEFAULT_CONVERSATION_TITLE.lower(),
            )
            .values(title=cleaned)
            .returning(Conversation.id)
        )
        updated_id = (await self.db.execute(stmt)).scalar_one_or_none()
        if updated_id is not None:
            await self.db.flush()
            return True
        return False

    # ------------------------------------------------------------------
    # Agent Runs & Steps
    # ------------------------------------------------------------------

    async def create_run(
        self,
        *,
        conversation_id: UUID,
        owner_user_id: UUID,
        trigger_message_id: UUID,
        response_message_id: UUID | None,
        route: PipelineRoute,
        model_name: str,
        status: RunStatus = RunStatus.RUNNING,
    ) -> AgentRun:
        run = AgentRun(
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
            trigger_message_id=trigger_message_id,
            response_message_id=response_message_id,
            route=route,
            status=status,
            model_name=model_name,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=Decimal("0.000000"),
            started_at=datetime.now(timezone.utc),
        )
        self.db.add(run)
        await self.db.flush()
        return run

    async def update_run(
        self,
        *,
        run_id: UUID,
        updates: dict[str, Any],
    ) -> None:
        if "estimated_cost_usd" in updates and isinstance(
            updates["estimated_cost_usd"], Decimal
        ):
            updates["estimated_cost_usd"] = quantize_cost(updates["estimated_cost_usd"])
        stmt = update(AgentRun).where(AgentRun.id == run_id).values(**updates)
        await self.db.execute(stmt)
        await self.db.flush()

    async def create_step(
        self,
        *,
        run_id: UUID,
        step_index: int,
        step_type: StepType,
        status: StepStatus = StepStatus.SUCCEEDED,
        tool_name: str | None = None,
        mcp_tool_id: UUID | None = None,
        input_payload: dict[str, Any] | None = None,
        output_payload: dict[str, Any] | None = None,
        error_message: str | None = None,
        latency_ms: int | None = None,
    ) -> AgentStep:
        now = datetime.now(timezone.utc)
        step = AgentStep(
            run_id=run_id,
            step_index=step_index,
            step_type=step_type,
            mcp_tool_id=mcp_tool_id,
            tool_name=tool_name,
            status=status,
            input_payload=input_payload or {},
            output_payload=output_payload,
            error_message=error_message,
            latency_ms=latency_ms,
            started_at=now,
            completed_at=now if status in (StepStatus.SUCCEEDED, StepStatus.FAILED, StepStatus.SKIPPED) else None,
        )
        self.db.add(step)
        await self.db.flush()
        return step

    async def release_document_locks_for_run(self, *, run_id: UUID) -> None:
        """Clear any workspace document edit locks held by `run_id`."""
        stmt = (
            update(WorkspaceDocument)
            .where(WorkspaceDocument.locked_by_run_id == run_id)
            .values(locked_by_run_id=None)
        )
        await self.db.execute(stmt)
        await self.db.flush()

    async def has_pending_hil(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> bool:
        """Fast check backed by partial index `ix_agent_hil_conv_pending`."""
        now = datetime.now(timezone.utc)
        stmt = (
            select(HILApproval.id)
            .where(
                HILApproval.owner_user_id == owner_user_id,
                HILApproval.conversation_id == conversation_id,
                HILApproval.status == HILStatus.PENDING,
                HILApproval.expires_at > now,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none() is not None

    async def create_hil_approval(
        self,
        *,
        run_id: UUID,
        step_id: UUID | None,
        conversation_id: UUID,
        owner_user_id: UUID,
        action_type: str,
        action_summary: str,
        proposed_payload: dict[str, Any],
        ttl_sec: int = 3600,
    ) -> HILApproval:
        """Persist a durable PENDING HIL approval checkpoint (flush-only)."""
        now = datetime.now(timezone.utc)
        row = HILApproval(
            run_id=run_id,
            step_id=step_id,
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
            action_type=action_type[:100],
            action_summary=action_summary[:500],
            proposed_payload=proposed_payload,
            status=HILStatus.PENDING,
            expires_at=now + timedelta(seconds=max(60, ttl_sec)),
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def expire_stale_hil_approvals(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID | None = None,
    ) -> list[HILApproval]:
        """Sweep expired PENDING HIL rows to EXPIRED and return the expired records."""
        now = datetime.now(timezone.utc)
        stmt = (
            update(HILApproval)
            .where(
                HILApproval.owner_user_id == owner_user_id,
                HILApproval.status == HILStatus.PENDING,
                HILApproval.expires_at <= now,
            )
            .values(status=HILStatus.EXPIRED, decided_at=now)
            .returning(HILApproval)
        )
        if conversation_id is not None:
            stmt = stmt.where(HILApproval.conversation_id == conversation_id)
        expired = list((await self.db.execute(stmt)).scalars().all())
        if expired:
            await self.db.flush()
        return expired

    async def list_pending_hil_approvals(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID | None = None,
        limit: int = 50,
    ) -> list[HILApproval]:
        """List active non-expired pending HIL approvals for the user's inbox."""
        now = datetime.now(timezone.utc)
        stmt = select(HILApproval).where(
            HILApproval.owner_user_id == owner_user_id,
            HILApproval.status == HILStatus.PENDING,
            HILApproval.expires_at > now,
        )
        if conversation_id is not None:
            stmt = stmt.where(HILApproval.conversation_id == conversation_id)
        stmt = stmt.order_by(HILApproval.created_at.desc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def get_hil_approval_by_id(
        self,
        *,
        owner_user_id: UUID,
        approval_id: UUID,
    ) -> HILApproval | None:
        stmt = (
            select(HILApproval)
            .where(
                HILApproval.id == approval_id,
                HILApproval.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def get_active_pending_hil_for_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> HILApproval | None:
        """Fetch latest active pending HIL for a conversation (uses `ix_agent_hil_conv_pending`)."""
        now = datetime.now(timezone.utc)
        stmt = (
            select(HILApproval)
            .where(
                HILApproval.owner_user_id == owner_user_id,
                HILApproval.conversation_id == conversation_id,
                HILApproval.status == HILStatus.PENDING,
                HILApproval.expires_at > now,
            )
            .order_by(HILApproval.created_at.desc())
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def claim_pending_hil_approval(
        self,
        *,
        owner_user_id: UUID,
        approval_id: UUID,
        target_status: HILStatus,
        user_feedback: str | None = None,
    ) -> HILApproval | None:
        """Atomically claim a PENDING non-expired HIL row (prevents double-execution races)."""
        now = datetime.now(timezone.utc)
        stmt = (
            update(HILApproval)
            .where(
                HILApproval.id == approval_id,
                HILApproval.owner_user_id == owner_user_id,
                HILApproval.status == HILStatus.PENDING,
                HILApproval.expires_at > now,
            )
            .values(
                status=target_status,
                user_feedback=user_feedback,
                decided_at=now,
            )
            .returning(HILApproval)
        )
        claimed = (await self.db.execute(stmt)).scalars().first()
        if claimed is not None:
            await self.db.flush()
        return claimed

    async def update_conversation_status(
        self,
        *,
        conversation_id: UUID,
        status: ConversationStatus,
    ) -> None:
        stmt = (
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(status=status)
        )
        await self.db.execute(stmt)
        await self.db.flush()

    async def list_runs_by_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 20,
        cursor_ts: datetime | None = None,
        cursor_id: UUID | None = None,
    ) -> tuple[list[AgentRun], bool]:
        """Keyset-paginated run history backed by `ix_agent_runs_conv_created_id_desc`."""
        stmt = select(AgentRun).where(
            AgentRun.owner_user_id == owner_user_id,
            AgentRun.conversation_id == conversation_id,
        )
        if cursor_ts is not None and cursor_id is not None:
            stmt = stmt.where(
                tuple_(AgentRun.created_at, AgentRun.id)
                < tuple_(cursor_ts, cursor_id)
            )
        stmt = stmt.order_by(
            AgentRun.created_at.desc(),
            AgentRun.id.desc(),
        ).limit(limit + 1)
        rows = list((await self.db.execute(stmt)).scalars().all())
        has_more = len(rows) > limit
        return rows[:limit], has_more

    async def get_run_by_id(
        self,
        *,
        owner_user_id: UUID,
        run_id: UUID,
    ) -> AgentRun | None:
        stmt = (
            select(AgentRun)
            .where(
                AgentRun.id == run_id,
                AgentRun.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def list_steps_by_run(
        self,
        *,
        owner_user_id: UUID,
        run_id: UUID,
    ) -> list[AgentStep]:
        run = await self.get_run_by_id(owner_user_id=owner_user_id, run_id=run_id)
        if run is None:
            return []
        stmt = (
            select(AgentStep)
            .where(AgentStep.run_id == run_id)
            .order_by(AgentStep.step_index.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())


__all__ = [
    "AgentRunRepository",
    "quantize_cost",
    "quantize_score",
]
