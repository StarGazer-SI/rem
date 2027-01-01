from datetime import datetime
from uuid import UUID

from fastapi import Depends
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from core.runtime_config import get_runtime_config
from database.db_session import get_async_db
from exceptions.app_exception import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
)
from modules.model_memory.shared.schema import (
    MemoryCategory,
    select_within_token_budget,
)
from modules.model_memory.workspace_chat.model import (
    WorkspaceConversationTopic,
    WorkspaceMemory,
)
from modules.workspace.model import WorkspaceRole
from modules.workspace.repository import WorkspaceRepository
from utils.schema_response import SchemaResponseDetails
from utils.tokenizer import count_tokens

WORKSPACE_MEMORY_TOKEN_BUDGET = 800
MAX_WORKSPACE_MEMORY_ITEMS = 60
MAX_MEMORY_ENTRY_CHARS = 600


def _workspace_memory_token_budget() -> int:
    try:
        return int(get_runtime_config().memory_config.workspace_memory_token_budget)
    except Exception:
        return WORKSPACE_MEMORY_TOKEN_BUDGET


class _CamelModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )


class WorkspaceMemoryEntryItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    category: MemoryCategory = MemoryCategory.FACT
    content: str
    token_count: int = 0
    is_pinned: bool = False
    included_in_prompt: bool = True
    created_by_user_id: UUID | None = None
    source_channel_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceMemoryListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceMemoryEntryItem] = Field(default_factory=list)
    used_tokens: int = 0
    active_tokens: int = 0
    token_budget: int
    response_details: SchemaResponseDetails


class WorkspaceMemoryDetailResponse(_CamelModel):
    item: WorkspaceMemoryEntryItem
    used_tokens: int = 0
    token_budget: int
    response_details: SchemaResponseDetails


class DeleteWorkspaceMemoryResponse(_CamelModel):
    deleted: bool = True
    memory_id: UUID
    response_details: SchemaResponseDetails


class CreateWorkspaceMemoryRequest(_CamelModel):
    category: MemoryCategory = MemoryCategory.FACT
    content: str = Field(min_length=1, max_length=MAX_MEMORY_ENTRY_CHARS)
    is_pinned: bool = False
    source_channel_id: UUID | None = None

    @field_validator("content")
    @classmethod
    def clean_content(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Memory content cannot be blank.")
        return cleaned


class UpdateWorkspaceMemoryRequest(_CamelModel):
    category: MemoryCategory | None = None
    content: str | None = Field(default=None, min_length=1, max_length=MAX_MEMORY_ENTRY_CHARS)
    is_pinned: bool | None = None

    @field_validator("content")
    @classmethod
    def clean_content(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Memory content cannot be blank.")
        return cleaned


class WorkspaceTopicOverviewItem(_CamelModel):
    id: UUID
    stream_id: UUID
    title: str
    turn_count: int = 0
    uncompacted_token_est: int = 0
    last_turn_index: int = 0
    is_active: bool = True
    is_current_focus: bool = False
    has_summary_brief: bool = False
    last_touched_at: datetime


class WorkspaceStreamTopicsResponse(_CamelModel):
    workspace_id: UUID
    stream_id: UUID
    topics: list[WorkspaceTopicOverviewItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


def _normalize_category(raw: str | None, default: MemoryCategory) -> MemoryCategory:
    try:
        return MemoryCategory((raw or "").strip().lower())
    except ValueError:
        return default


async def build_workspace_zone1_memory_prefix(
    db: AsyncSession,
    *,
    workspace_id: UUID,
    channel_instructions: str | None = None,
) -> str | None:
    """Assemble Zone 1 Workspace Shared Memory + Channel Instructions.

    STRICT ISOLATION INVARIANT: Never reads or injects any user's private Tier-2 ``UserMemory``
    or private ``FolderMemory``.
    """
    sections: list[str] = []

    rows = list(
        (
            await db.execute(
                select(WorkspaceMemory)
                .where(WorkspaceMemory.workspace_id == workspace_id)
                .order_by(desc(WorkspaceMemory.is_pinned), desc(WorkspaceMemory.updated_at))
                .limit(MAX_WORKSPACE_MEMORY_ITEMS)
            )
        )
        .scalars()
        .all()
    )
    if rows:
        annotated, _, _ = select_within_token_budget(rows, _workspace_memory_token_budget())
        active = [row for row, included in annotated if included]
        if active:
            lines = [f"- [{row.category}] {row.content}" for row in active]
            sections.append("### Workspace Shared Memory & Team Rules\n" + "\n".join(lines))

    cleaned_inst = (channel_instructions or "").strip()
    if cleaned_inst:
        sections.append(f"### Channel Instructions\n{cleaned_inst}")

    return "\n\n".join(sections) if sections else None


class WorkspaceMemoryControlService:
    """Workspace-scoped CRUD for team-shared Zone 1 memories and channel/thread Topic visibility."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db
        self.ws_repo = WorkspaceRepository(db)

    async def _require_membership(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        require_admin: bool = False,
    ) -> WorkspaceRole:
        member = await self.ws_repo.get_membership(workspace_id, user_id)
        if member is None:
            raise ForbiddenException(
                message="You are not a member of this workspace.",
                error_code="WORKSPACE_ACCESS_DENIED",
            )
        if require_admin and member.role not in (WorkspaceRole.OWNER, WorkspaceRole.ADMIN):
            raise ForbiddenException(
                message="Workspace admin or owner role is required for this action.",
                error_code="WORKSPACE_ADMIN_REQUIRED",
            )
        return member.role

    async def _fetch_rows(self, workspace_id: UUID) -> list[WorkspaceMemory]:
        stmt = (
            select(WorkspaceMemory)
            .where(WorkspaceMemory.workspace_id == workspace_id)
            .order_by(desc(WorkspaceMemory.is_pinned), desc(WorkspaceMemory.updated_at))
            .limit(MAX_WORKSPACE_MEMORY_ITEMS)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_workspace_memories(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
    ) -> WorkspaceMemoryListResponse:
        await self._require_membership(workspace_id=workspace_id, user_id=user_id)
        rows = await self._fetch_rows(workspace_id)
        budget = _workspace_memory_token_budget()
        annotated, used_total, active_tokens = select_within_token_budget(rows, budget)
        items = [
            WorkspaceMemoryEntryItem(
                id=row.id,
                workspace_id=row.workspace_id,
                category=_normalize_category(row.category, MemoryCategory.FACT),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                created_by_user_id=row.created_by_user_id,
                source_channel_id=row.source_channel_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            )
            for row, included in annotated
        ]
        return WorkspaceMemoryListResponse(
            workspace_id=workspace_id,
            items=items,
            used_tokens=used_total,
            active_tokens=active_tokens,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace memories retrieved successfully.",
                count=len(items),
            ),
        )

    async def create_workspace_memory(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateWorkspaceMemoryRequest,
    ) -> WorkspaceMemoryDetailResponse:
        await self._require_membership(workspace_id=workspace_id, user_id=user_id)
        existing = await self._fetch_rows(workspace_id)
        if len(existing) >= MAX_WORKSPACE_MEMORY_ITEMS:
            raise BadRequestException(
                message=f"A workspace can store at most {MAX_WORKSPACE_MEMORY_ITEMS} shared memories.",
                error_code="WORKSPACE_MEMORY_LIMIT_REACHED",
            )
        row = WorkspaceMemory(
            id=generate_uuid(),
            workspace_id=workspace_id,
            created_by_user_id=user_id,
            source_channel_id=payload.source_channel_id,
            category=payload.category.value,
            content=payload.content,
            token_count=max(1, count_tokens(payload.content)),
            is_pinned=payload.is_pinned,
        )
        self.db.add(row)
        await self.db.commit()
        await self.db.refresh(row)

        refreshed = await self._fetch_rows(workspace_id)
        budget = _workspace_memory_token_budget()
        annotated, used_total, _ = select_within_token_budget(refreshed, budget)
        included = next((inc for r, inc in annotated if r.id == row.id), True)
        return WorkspaceMemoryDetailResponse(
            item=WorkspaceMemoryEntryItem(
                id=row.id,
                workspace_id=row.workspace_id,
                category=_normalize_category(row.category, MemoryCategory.FACT),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                created_by_user_id=row.created_by_user_id,
                source_channel_id=row.source_channel_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            ),
            used_tokens=used_total,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace memory saved.",
                count=1,
            ),
        )

    async def update_workspace_memory(
        self,
        *,
        workspace_id: UUID,
        memory_id: UUID,
        user_id: UUID,
        payload: UpdateWorkspaceMemoryRequest,
    ) -> WorkspaceMemoryDetailResponse:
        await self._require_membership(workspace_id=workspace_id, user_id=user_id)
        row = (
            await self.db.execute(
                select(WorkspaceMemory)
                .where(
                    WorkspaceMemory.id == memory_id,
                    WorkspaceMemory.workspace_id == workspace_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundException(
                message="Workspace memory entry not found.",
                error_code="WORKSPACE_MEMORY_NOT_FOUND",
            )
        if payload.category is not None:
            row.category = payload.category.value
        if payload.content is not None:
            row.content = payload.content
            row.token_count = max(1, count_tokens(payload.content))
        if payload.is_pinned is not None:
            row.is_pinned = payload.is_pinned

        await self.db.commit()
        await self.db.refresh(row)

        refreshed = await self._fetch_rows(workspace_id)
        budget = _workspace_memory_token_budget()
        annotated, used_total, _ = select_within_token_budget(refreshed, budget)
        included = next((inc for r, inc in annotated if r.id == row.id), True)
        return WorkspaceMemoryDetailResponse(
            item=WorkspaceMemoryEntryItem(
                id=row.id,
                workspace_id=row.workspace_id,
                category=_normalize_category(row.category, MemoryCategory.FACT),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                created_by_user_id=row.created_by_user_id,
                source_channel_id=row.source_channel_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            ),
            used_tokens=used_total,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace memory updated.",
                count=1,
            ),
        )

    async def delete_workspace_memory(
        self,
        *,
        workspace_id: UUID,
        memory_id: UUID,
        user_id: UUID,
    ) -> DeleteWorkspaceMemoryResponse:
        await self._require_membership(
            workspace_id=workspace_id,
            user_id=user_id,
            require_admin=True,
        )
        row = (
            await self.db.execute(
                select(WorkspaceMemory)
                .where(
                    WorkspaceMemory.id == memory_id,
                    WorkspaceMemory.workspace_id == workspace_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundException(
                message="Workspace memory entry not found.",
                error_code="WORKSPACE_MEMORY_NOT_FOUND",
            )
        await self.db.delete(row)
        await self.db.commit()
        return DeleteWorkspaceMemoryResponse(
            deleted=True,
            memory_id=memory_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace memory deleted.",
                count=1,
            ),
        )

    async def list_stream_topics(
        self,
        *,
        workspace_id: UUID,
        stream_id: UUID,
        user_id: UUID,
    ) -> WorkspaceStreamTopicsResponse:
        await self._require_membership(workspace_id=workspace_id, user_id=user_id)
        rows = list(
            (
                await self.db.execute(
                    select(WorkspaceConversationTopic)
                    .where(
                        WorkspaceConversationTopic.workspace_id == workspace_id,
                        WorkspaceConversationTopic.stream_id == stream_id,
                    )
                    .order_by(
                        desc(WorkspaceConversationTopic.is_current_focus),
                        desc(WorkspaceConversationTopic.is_active),
                        desc(WorkspaceConversationTopic.last_touched_at),
                    )
                    .limit(30)
                )
            )
            .scalars()
            .all()
        )
        topics = [
            WorkspaceTopicOverviewItem(
                id=row.id,
                stream_id=row.stream_id,
                title=row.title,
                turn_count=row.turn_count,
                uncompacted_token_est=row.uncompacted_token_est,
                last_turn_index=row.last_turn_index,
                is_active=row.is_active,
                is_current_focus=row.is_current_focus,
                has_summary_brief=bool((row.summary_brief or "").strip()),
                last_touched_at=row.last_touched_at,
            )
            for row in rows
        ]
        return WorkspaceStreamTopicsResponse(
            workspace_id=workspace_id,
            stream_id=stream_id,
            topics=topics,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace stream topics retrieved.",
                count=len(topics),
            ),
        )


__all__ = [
    "WORKSPACE_MEMORY_TOKEN_BUDGET",
    "MAX_WORKSPACE_MEMORY_ITEMS",
    "WorkspaceMemoryEntryItem",
    "WorkspaceMemoryListResponse",
    "WorkspaceMemoryDetailResponse",
    "DeleteWorkspaceMemoryResponse",
    "CreateWorkspaceMemoryRequest",
    "UpdateWorkspaceMemoryRequest",
    "WorkspaceTopicOverviewItem",
    "WorkspaceStreamTopicsResponse",
    "build_workspace_zone1_memory_prefix",
    "WorkspaceMemoryControlService",
]
