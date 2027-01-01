from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from fastapi import Depends
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel
from sqlalchemy import and_, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.runtime_config import get_runtime_config
from database.db_session import get_async_db
from exceptions.app_exception import BadRequestException, NotFoundException
from modules.model_memory.personal_chat.model import (
    ConversationTopic,
    FolderMemory,
    UserMemory,
)
from modules.personal_chat.chat.model import Conversation, Folder
from modules.system.profile.user_profile_model import UserProfile
from base.postgres_base import generate_uuid
from utils.schema_response import SchemaResponseDetails
from utils.tokenizer import count_tokens

GLOBAL_MEMORY_TOKEN_BUDGET = 450
FOLDER_MEMORY_TOKEN_BUDGET = 600
MAX_GLOBAL_MEMORY_ITEMS = 40
MAX_FOLDER_MEMORY_ITEMS = 50
MAX_MEMORY_ENTRY_CHARS = 600


def _global_memory_token_budget() -> int:
    try:
        return int(get_runtime_config().memory_config.global_memory_token_budget)
    except Exception:
        return GLOBAL_MEMORY_TOKEN_BUDGET


def _folder_memory_token_budget() -> int:
    try:
        return int(get_runtime_config().memory_config.folder_memory_token_budget)
    except Exception:
        return FOLDER_MEMORY_TOKEN_BUDGET


class MemoryCategory(str, Enum):
    PREFERENCE = "preference"
    RULE = "rule"
    FACT = "fact"
    WORKFLOW = "workflow"


class _CamelModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )


class UserIdentityContextResponse(_CamelModel):
    """Tier 1 safe non-PII identity projection shared with the AI assistant."""

    preferred_name: str | None = None
    country: str | None = None
    is_active: bool = False
    response_details: SchemaResponseDetails = Field(
        default_factory=lambda: SchemaResponseDetails(
            status=True,
            description="Identity context loaded successfully.",
            count=1,
        )
    )


class MemoryEntryItem(_CamelModel):
    id: UUID
    scope: Literal["global", "folder"]
    folder_id: UUID | None = None
    category: MemoryCategory = MemoryCategory.PREFERENCE
    content: str
    token_count: int = 0
    is_pinned: bool = False
    included_in_prompt: bool = True
    source_conversation_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class MemoryEntryListResponse(_CamelModel):
    scope: Literal["global", "folder"]
    folder_id: UUID | None = None
    folder_name: str | None = None
    items: list[MemoryEntryItem] = Field(default_factory=list)
    used_tokens: int = 0
    active_tokens: int = 0
    token_budget: int
    response_details: SchemaResponseDetails


class MemoryEntryDetailResponse(_CamelModel):
    item: MemoryEntryItem
    used_tokens: int = 0
    token_budget: int
    response_details: SchemaResponseDetails


class DeleteMemoryResponse(_CamelModel):
    deleted: bool = True
    memory_id: UUID
    response_details: SchemaResponseDetails


class CreateMemoryEntryRequest(_CamelModel):
    category: MemoryCategory = MemoryCategory.PREFERENCE
    content: str = Field(min_length=1, max_length=MAX_MEMORY_ENTRY_CHARS)
    is_pinned: bool = False

    @field_validator("content")
    @classmethod
    def clean_content(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Memory content cannot be blank.")
        return cleaned


class UpdateMemoryEntryRequest(_CamelModel):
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


class ConversationTopicOverviewItem(_CamelModel):
    id: UUID
    title: str
    turn_count: int = 0
    uncompacted_token_est: int = 0
    last_turn_index: int = 0
    is_active: bool = True
    is_current_focus: bool = False
    has_summary_brief: bool = False
    last_touched_at: datetime


class ConversationTopicsResponse(_CamelModel):
    conversation_id: UUID
    topics: list[ConversationTopicOverviewItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


def _normalize_category(raw: str | None, default: MemoryCategory) -> MemoryCategory:
    try:
        return MemoryCategory((raw or "").strip().lower())
    except ValueError:
        return default


def _select_within_budget(
    rows: list[UserMemory] | list[FolderMemory],
    budget: int,
) -> tuple[list[tuple[UserMemory | FolderMemory, bool]], int, int]:
    """Return `[(row, included_in_prompt), ...]`, total tokens, and active prompt tokens.

    Rows are already sorted `(is_pinned DESC, updated_at DESC)` so pinned entries always win
    budget slots first.
    """
    annotated: list[tuple[UserMemory | FolderMemory, bool]] = []
    used_total = 0
    active_tokens = 0
    for row in rows:
        tok = max(1, int(row.token_count or count_tokens(row.content)))
        used_total += tok
        if active_tokens + tok <= budget:
            active_tokens += tok
            annotated.append((row, True))
        else:
            annotated.append((row, False))
    return annotated, used_total, active_tokens


async def build_zone1_memory_prefix(
    db: AsyncSession,
    *,
    owner_user_id: UUID,
    folder_id: UUID | None = None,
) -> str | None:
    """Assemble static-to-dynamic Tier 1 (Identity) + Tier 2 (Global) + Tier 3 (Project) prompt block.

    - Tier 1 strictly projects non-PII identity only (`preferred_name`, `country`).
    - Tier 2 and Tier 3 are private to `owner_user_id`, NEVER RAG-filtered, and strictly
      bounded to `GLOBAL_MEMORY_TOKEN_BUDGET` (450) and `FOLDER_MEMORY_TOKEN_BUDGET` (600).
    """
    sections: list[str] = []

    # Tier 1: Safe non-PII User Identity projection
    profile = (
        await db.execute(
            select(UserProfile).where(UserProfile.user_id == owner_user_id).limit(1)
        )
    ).scalar_one_or_none()
    if profile is not None:
        preferred = (profile.nickname or profile.first_name or "").strip()
        country = (profile.country or "").strip()
        id_lines: list[str] = []
        if preferred:
            id_lines.append(f"- Preferred name: {preferred}")
        if country:
            id_lines.append(f"- Country/Locale: {country}")
        if id_lines:
            sections.append("### User Identity\n" + "\n".join(id_lines))

    # Tier 2: Private Global User Memory (pinned first, capped at 450 tokens)
    global_rows = list(
        (
            await db.execute(
                select(UserMemory)
                .where(UserMemory.owner_user_id == owner_user_id)
                .order_by(desc(UserMemory.is_pinned), desc(UserMemory.updated_at))
                .limit(MAX_GLOBAL_MEMORY_ITEMS)
            )
        )
        .scalars()
        .all()
    )
    if global_rows:
        annotated_global, _, _ = _select_within_budget(
            global_rows, _global_memory_token_budget()
        )
        active_global = [row for row, included in annotated_global if included]
        if active_global:
            lines = [f"- [{row.category}] {row.content}" for row in active_global]
            sections.append("### Standing User Preferences & Rules\n" + "\n".join(lines))

    # Tier 3: Private Project / Folder Memory (pinned first, capped at configured budget)
    if folder_id is not None:
        folder_rows = list(
            (
                await db.execute(
                    select(FolderMemory)
                    .where(
                        FolderMemory.owner_user_id == owner_user_id,
                        FolderMemory.folder_id == folder_id,
                    )
                    .order_by(desc(FolderMemory.is_pinned), desc(FolderMemory.updated_at))
                    .limit(MAX_FOLDER_MEMORY_ITEMS)
                )
            )
            .scalars()
            .all()
        )
        if folder_rows:
            annotated_folder, _, _ = _select_within_budget(
                folder_rows, _folder_memory_token_budget()
            )
            active_folder = [row for row, included in annotated_folder if included]
            if active_folder:
                lines = [f"- [{row.category}] {row.content}" for row in active_folder]
                sections.append("### Project Memory\n" + "\n".join(lines))

    return "\n\n".join(sections) if sections else None


class MemoryControlService:
    """User-facing CRUD & visibility service for Tier 1 Identity, Tier 2 Global, Tier 3 Project, and Topic Buckets."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    async def _require_owned_folder(self, *, owner_user_id: UUID, folder_id: UUID) -> Folder:
        folder = (
            await self.db.execute(
                select(Folder)
                .where(
                    and_(
                        Folder.id == folder_id,
                        Folder.owner_user_id == owner_user_id,
                    )
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if folder is None:
            raise NotFoundException(
                message="Folder not found.",
                error_code="FOLDER_NOT_FOUND",
            )
        return folder

    # ------------------------------------------------------------------
    # Tier 1: Safe Identity Projection (Read-Only Visibility)
    # ------------------------------------------------------------------

    async def get_identity_context(self, *, owner_user_id: UUID) -> UserIdentityContextResponse:
        profile = (
            await self.db.execute(
                select(UserProfile).where(UserProfile.user_id == owner_user_id).limit(1)
            )
        ).scalar_one_or_none()
        preferred = (
            ((profile.nickname or profile.first_name) or "").strip() or None
            if profile is not None
            else None
        )
        country = (profile.country or "").strip() or None if profile is not None else None
        return UserIdentityContextResponse(
            preferred_name=preferred,
            country=country,
            is_active=bool(preferred or country),
        )

    # ------------------------------------------------------------------
    # Tier 2: Global User Memory CRUD
    # ------------------------------------------------------------------

    async def _fetch_global_rows(self, owner_user_id: UUID) -> list[UserMemory]:
        stmt = (
            select(UserMemory)
            .where(UserMemory.owner_user_id == owner_user_id)
            .order_by(desc(UserMemory.is_pinned), desc(UserMemory.updated_at))
            .limit(MAX_GLOBAL_MEMORY_ITEMS)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_global_memories(self, *, owner_user_id: UUID) -> MemoryEntryListResponse:
        rows = await self._fetch_global_rows(owner_user_id)
        budget = _global_memory_token_budget()
        annotated, used_total, active_tokens = _select_within_budget(rows, budget)
        items = [
            MemoryEntryItem(
                id=row.id,
                scope="global",
                folder_id=None,
                category=_normalize_category(row.category, MemoryCategory.PREFERENCE),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                source_conversation_id=row.source_conversation_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            )
            for row, included in annotated
        ]
        return MemoryEntryListResponse(
            scope="global",
            items=items,
            used_tokens=used_total,
            active_tokens=active_tokens,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Global memories retrieved successfully.",
                count=len(items),
            ),
        )

    async def create_global_memory(
        self,
        *,
        owner_user_id: UUID,
        payload: CreateMemoryEntryRequest,
    ) -> MemoryEntryDetailResponse:
        existing = await self._fetch_global_rows(owner_user_id)
        if len(existing) >= MAX_GLOBAL_MEMORY_ITEMS:
            raise BadRequestException(
                message=f"You can store at most {MAX_GLOBAL_MEMORY_ITEMS} global memories.",
                error_code="GLOBAL_MEMORY_LIMIT_REACHED",
            )

        tok = max(1, count_tokens(payload.content))
        row = UserMemory(
            id=generate_uuid(),
            owner_user_id=owner_user_id,
            category=payload.category.value,
            content=payload.content,
            token_count=tok,
            is_pinned=payload.is_pinned,
        )
        self.db.add(row)
        await self.db.commit()
        await self.db.refresh(row)

        refreshed = await self._fetch_global_rows(owner_user_id)
        budget = _global_memory_token_budget()
        annotated, used_total, _ = _select_within_budget(refreshed, budget)
        included = next((inc for r, inc in annotated if r.id == row.id), True)
        return MemoryEntryDetailResponse(
            item=MemoryEntryItem(
                id=row.id,
                scope="global",
                folder_id=None,
                category=_normalize_category(row.category, MemoryCategory.PREFERENCE),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                source_conversation_id=row.source_conversation_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            ),
            used_tokens=used_total,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Global memory saved.",
                count=1,
            ),
        )

    async def update_global_memory(
        self,
        *,
        owner_user_id: UUID,
        memory_id: UUID,
        payload: UpdateMemoryEntryRequest,
    ) -> MemoryEntryDetailResponse:
        row = (
            await self.db.execute(
                select(UserMemory)
                .where(
                    UserMemory.id == memory_id,
                    UserMemory.owner_user_id == owner_user_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundException(
                message="Global memory entry not found.",
                error_code="MEMORY_ENTRY_NOT_FOUND",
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

        refreshed = await self._fetch_global_rows(owner_user_id)
        budget = _global_memory_token_budget()
        annotated, used_total, _ = _select_within_budget(refreshed, budget)
        included = next((inc for r, inc in annotated if r.id == row.id), True)
        return MemoryEntryDetailResponse(
            item=MemoryEntryItem(
                id=row.id,
                scope="global",
                folder_id=None,
                category=_normalize_category(row.category, MemoryCategory.PREFERENCE),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                source_conversation_id=row.source_conversation_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            ),
            used_tokens=used_total,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Global memory updated.",
                count=1,
            ),
        )

    async def delete_global_memory(
        self,
        *,
        owner_user_id: UUID,
        memory_id: UUID,
    ) -> DeleteMemoryResponse:
        row = (
            await self.db.execute(
                select(UserMemory)
                .where(
                    UserMemory.id == memory_id,
                    UserMemory.owner_user_id == owner_user_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundException(
                message="Global memory entry not found.",
                error_code="MEMORY_ENTRY_NOT_FOUND",
            )
        await self.db.delete(row)
        await self.db.commit()
        return DeleteMemoryResponse(
            deleted=True,
            memory_id=memory_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Global memory deleted.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Tier 3: Project / Folder Memory CRUD
    # ------------------------------------------------------------------

    async def _fetch_folder_rows(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> list[FolderMemory]:
        stmt = (
            select(FolderMemory)
            .where(
                FolderMemory.owner_user_id == owner_user_id,
                FolderMemory.folder_id == folder_id,
            )
            .order_by(desc(FolderMemory.is_pinned), desc(FolderMemory.updated_at))
            .limit(MAX_FOLDER_MEMORY_ITEMS)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_folder_memories(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> MemoryEntryListResponse:
        folder = await self._require_owned_folder(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        rows = await self._fetch_folder_rows(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        budget = _folder_memory_token_budget()
        annotated, used_total, active_tokens = _select_within_budget(rows, budget)
        items = [
            MemoryEntryItem(
                id=row.id,
                scope="folder",
                folder_id=folder_id,
                category=_normalize_category(row.category, MemoryCategory.FACT),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                source_conversation_id=row.source_conversation_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            )
            for row, included in annotated
        ]
        return MemoryEntryListResponse(
            scope="folder",
            folder_id=folder_id,
            folder_name=folder.name,
            items=items,
            used_tokens=used_total,
            active_tokens=active_tokens,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Project memories retrieved successfully.",
                count=len(items),
            ),
        )

    async def create_folder_memory(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        payload: CreateMemoryEntryRequest,
    ) -> MemoryEntryDetailResponse:
        await self._require_owned_folder(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        existing = await self._fetch_folder_rows(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        if len(existing) >= MAX_FOLDER_MEMORY_ITEMS:
            raise BadRequestException(
                message=f"You can store at most {MAX_FOLDER_MEMORY_ITEMS} memories per folder.",
                error_code="FOLDER_MEMORY_LIMIT_REACHED",
            )

        tok = max(1, count_tokens(payload.content))
        row = FolderMemory(
            id=generate_uuid(),
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            category=payload.category.value,
            content=payload.content,
            token_count=tok,
            is_pinned=payload.is_pinned,
        )
        self.db.add(row)
        await self.db.commit()
        await self.db.refresh(row)

        refreshed = await self._fetch_folder_rows(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        budget = _folder_memory_token_budget()
        annotated, used_total, _ = _select_within_budget(refreshed, budget)
        included = next((inc for r, inc in annotated if r.id == row.id), True)
        return MemoryEntryDetailResponse(
            item=MemoryEntryItem(
                id=row.id,
                scope="folder",
                folder_id=folder_id,
                category=_normalize_category(row.category, MemoryCategory.FACT),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                source_conversation_id=row.source_conversation_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            ),
            used_tokens=used_total,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Project memory saved.",
                count=1,
            ),
        )

    async def update_folder_memory(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        memory_id: UUID,
        payload: UpdateMemoryEntryRequest,
    ) -> MemoryEntryDetailResponse:
        await self._require_owned_folder(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        row = (
            await self.db.execute(
                select(FolderMemory)
                .where(
                    FolderMemory.id == memory_id,
                    FolderMemory.folder_id == folder_id,
                    FolderMemory.owner_user_id == owner_user_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundException(
                message="Project memory entry not found.",
                error_code="MEMORY_ENTRY_NOT_FOUND",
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

        refreshed = await self._fetch_folder_rows(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        budget = _folder_memory_token_budget()
        annotated, used_total, _ = _select_within_budget(refreshed, budget)
        included = next((inc for r, inc in annotated if r.id == row.id), True)
        return MemoryEntryDetailResponse(
            item=MemoryEntryItem(
                id=row.id,
                scope="folder",
                folder_id=folder_id,
                category=_normalize_category(row.category, MemoryCategory.FACT),
                content=row.content,
                token_count=row.token_count,
                is_pinned=row.is_pinned,
                included_in_prompt=included,
                source_conversation_id=row.source_conversation_id,
                created_at=row.created_at,
                updated_at=row.updated_at,
            ),
            used_tokens=used_total,
            token_budget=budget,
            response_details=SchemaResponseDetails(
                status=True,
                description="Project memory updated.",
                count=1,
            ),
        )

    async def delete_folder_memory(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
        memory_id: UUID,
    ) -> DeleteMemoryResponse:
        await self._require_owned_folder(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
        )
        row = (
            await self.db.execute(
                select(FolderMemory)
                .where(
                    FolderMemory.id == memory_id,
                    FolderMemory.folder_id == folder_id,
                    FolderMemory.owner_user_id == owner_user_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is None:
            raise NotFoundException(
                message="Project memory entry not found.",
                error_code="MEMORY_ENTRY_NOT_FOUND",
            )
        await self.db.delete(row)
        await self.db.commit()
        return DeleteMemoryResponse(
            deleted=True,
            memory_id=memory_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Project memory deleted.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Tier 4 Visibility: Conversation Topic Buckets (Read-Only)
    # ------------------------------------------------------------------

    async def list_conversation_topics(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> ConversationTopicsResponse:
        conv = (
            await self.db.execute(
                select(Conversation.id)
                .where(
                    Conversation.id == conversation_id,
                    Conversation.owner_user_id == owner_user_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        rows = list(
            (
                await self.db.execute(
                    select(ConversationTopic)
                    .where(
                        ConversationTopic.conversation_id == conversation_id,
                        ConversationTopic.owner_user_id == owner_user_id,
                    )
                    .order_by(
                        desc(ConversationTopic.is_current_focus),
                        desc(ConversationTopic.is_active),
                        desc(ConversationTopic.last_touched_at),
                    )
                    .limit(30)
                )
            )
            .scalars()
            .all()
        )
        items = [
            ConversationTopicOverviewItem(
                id=row.id,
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
        return ConversationTopicsResponse(
            conversation_id=conversation_id,
            topics=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation topics retrieved successfully.",
                count=len(items),
            ),
        )
