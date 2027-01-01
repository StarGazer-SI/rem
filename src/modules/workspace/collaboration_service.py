from __future__ import annotations

import hashlib
from uuid import UUID

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from database.db_session import get_async_db
from exceptions.app_exception import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
)
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    WorkspaceDocType,
    WorkspaceDocument,
)
from modules.coworkspace.repository import CoWorkspaceRepository
from modules.model_memory.workspace_chat.model import (
    WorkspaceConversationTopic,
    WorkspaceMemory,
    WorkspaceMemoryTurn,
)
from modules.model_memory.workspace_chat.repository import WorkspaceMemoryRepository
from modules.model_memory.workspace_chat.service import (
    WorkspaceMemoryService,
    get_workspace_memory_service,
)
from modules.workspace.model import (
    WorkspaceMessageSenderType,
    WorkspaceThread,
)
from modules.workspace.realtime import (
    WorkspaceRealtimeHub,
    workspace_realtime_hub,
)
from modules.workspace.repository import WorkspaceRepository
from modules.workspace.schema import (
    CatchMeUpResponse,
    ChannelDocumentDetailResponse,
    ChannelDocumentItem,
    ChannelDocumentListResponse,
    CreateChannelDocumentRequest,
    CreateThreadRequest,
    InsertIntoChannelDocumentRequest,
    PinTopicToWorkspaceMemoryRequest,
    PinTopicToWorkspaceMemoryResponse,
    TopicPulseItem,
    TopicPulseListResponse,
    WorkspaceThreadDetailResponse,
    WorkspaceThreadItem,
)
from utils.schema_response import SchemaResponseDetails
from utils.tokenizer import count_tokens


class WorkspaceCollaborationService:
    """Rem differentiators: Interactive Topic Pulse (Catch-Me-Up, Spin-Off, Pin-to-Memory) and Chat <-> Doc Canvas Bridge."""

    def __init__(
        self,
        db: AsyncSession = Depends(get_async_db),
        *,
        realtime_hub: WorkspaceRealtimeHub | None = None,
        memory_service: WorkspaceMemoryService | None = None,
    ) -> None:
        self.db = db
        self.ws_repo = WorkspaceRepository(db)
        self.mem_repo = WorkspaceMemoryRepository(db)
        self.doc_repo = CoWorkspaceRepository(db=db)
        self._realtime_hub = realtime_hub or workspace_realtime_hub
        self._memory_service = memory_service

    def _get_memory_service(self) -> WorkspaceMemoryService:
        if self._memory_service is None:
            self._memory_service = get_workspace_memory_service()
        return self._memory_service

    async def _require_channel_access(
        self, *, workspace_id: UUID, channel_id: UUID, user_id: UUID
    ):
        allowed = await self.ws_repo.can_user_access_workspace_doc(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )
        if not allowed:
            raise ForbiddenException(
                message="You do not have access to this workspace channel.",
                error_code="WORKSPACE_CHANNEL_FORBIDDEN",
            )
        channel = await self.ws_repo.get_channel(workspace_id, channel_id)
        if channel is None:
            raise NotFoundException(
                message="Workspace channel not found.",
                error_code="WORKSPACE_CHANNEL_NOT_FOUND",
            )
        return channel

    @staticmethod
    def _doc_to_item(doc: WorkspaceDocument) -> ChannelDocumentItem:
        content = (
            doc.current_revision.content_text
            if getattr(doc, "current_revision", None) is not None
            else ""
        )
        return ChannelDocumentItem(
            id=doc.id,
            workspace_id=doc.workspace_id,  # type: ignore[arg-type]
            channel_id=doc.workspace_channel_id,
            thread_id=doc.workspace_thread_id,
            title=doc.title,
            doc_type=doc.doc_type.value,
            status=doc.status.value,
            current_version=doc.current_version,
            content_text=content,
            owner_user_id=doc.owner_user_id,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )

    # ------------------------------------------------------------------
    # Interactive Topic Pulse (Live Topics, Catch Me Up, Spin-Off, Pin)
    # ------------------------------------------------------------------

    async def list_topic_pulse(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        thread_id: UUID | None = None,
    ) -> TopicPulseListResponse:
        await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        stream_id = thread_id or channel_id
        topics = await self.mem_repo.list_topics_for_stream(
            workspace_id=workspace_id, stream_id=stream_id, limit=30
        )

        pulse_items: list[TopicPulseItem] = []
        for topic in topics:
            turns = list(
                (
                    await self.db.execute(
                        select(WorkspaceMemoryTurn.message_id)
                        .where(
                            WorkspaceMemoryTurn.workspace_id == workspace_id,
                            WorkspaceMemoryTurn.topic_id == topic.id,
                            WorkspaceMemoryTurn.message_id.is_not(None),
                        )
                        .order_by(WorkspaceMemoryTurn.turn_index.desc())
                        .limit(5)
                    )
                )
                .scalars()
                .all()
            )
            pulse_items.append(
                TopicPulseItem(
                    id=topic.id,
                    stream_id=topic.stream_id,
                    title=topic.title,
                    summary_brief=topic.summary_brief or "",
                    turn_count=topic.turn_count,
                    uncompacted_token_est=topic.uncompacted_token_est,
                    last_turn_index=topic.last_turn_index,
                    is_active=topic.is_active,
                    is_current_focus=topic.is_current_focus,
                    last_touched_at=topic.last_touched_at,
                    sample_message_ids=[mid for mid in turns if mid is not None],
                )
            )
        return TopicPulseListResponse(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            topics=pulse_items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Topic pulse retrieved.",
                count=len(pulse_items),
            ),
        )

    async def catch_me_up(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        thread_id: UUID | None = None,
    ) -> CatchMeUpResponse:
        """Build an instant Catch-Me-Up digest from unread messages + live Topic Bucket briefs."""
        channel = await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        stream_id = thread_id or channel_id

        read_map = await self.ws_repo.get_channel_read_states_map(
            workspace_id=workspace_id, user_id=user_id
        )
        since_turn = read_map.get(channel_id, 0) if thread_id is None else 0

        missed = await self.ws_repo.list_messages(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            limit=60,
            after_turn_index=since_turn,
        )
        active_missed = [m for m in missed if not m.is_deleted and (m.content or "").strip()]
        pulse = await self.list_topic_pulse(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
            thread_id=thread_id,
        )

        names = await self.ws_repo.resolve_display_names(
            [m.sender_user_id for m in active_missed if m.sender_user_id is not None]
        )
        sections: list[str] = []
        active_topics = [t for t in pulse.topics if t.is_active]
        if active_topics:
            sections.append("### Active Topics & Decisions")
            for t in active_topics[:4]:
                excerpt = t.summary_brief.strip() if t.summary_brief.strip() else "(Ongoing discussion)"
                sections.append(f"**{t.title}**\n{excerpt}")

        if active_missed:
            sections.append(f"### Unread Highlights ({len(active_missed)} messages)")
            for m in active_missed[-12:]:
                speaker = (
                    "Rem"
                    if m.sender_type == WorkspaceMessageSenderType.ASSISTANT
                    else (names.get(m.sender_user_id) if m.sender_user_id else "Teammate")
                )
                snippet = " ".join(m.content.split())[:220]
                sections.append(f"- **{speaker}**: {snippet}")
        elif not sections:
            sections.append("You are all caught up — no unread activity in this channel.")

        latest_idx = (
            max((m.turn_index for m in missed), default=channel.turn_counter)
            if thread_id is None
            else max((m.turn_index for m in missed), default=0)
        )
        return CatchMeUpResponse(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            since_turn_index=since_turn,
            latest_turn_index=latest_idx,
            missed_message_count=len(active_missed),
            summary_markdown="\n\n".join(sections),
            active_topics=active_topics,
            response_details=SchemaResponseDetails(
                status=True, description="Catch-me-up digest generated.", count=1
            ),
        )

    async def spin_off_topic_to_thread(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        topic_id: UUID,
        user_id: UUID,
    ) -> WorkspaceThreadDetailResponse:
        """Promote a noisy channel Topic Bucket into its own focused Discord-style thread."""
        channel = await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        topics = await self.mem_repo.get_topics_by_ids(
            owner_user_id=workspace_id,
            conversation_id=channel_id,
            topic_ids=[topic_id],
        )
        if not topics:
            raise NotFoundException(
                message="Topic bucket not found in this channel.",
                error_code="WORKSPACE_TOPIC_NOT_FOUND",
            )
        topic = topics[0]
        thread = await self.ws_repo.create_thread(
            workspace_id=workspace_id,
            channel_id=channel_id,
            parent_message_id=None,
            title=topic.title[:160],
            created_by_user_id=user_id,
            ai_mode=channel.ai_mode,
        )
        await self.mem_repo.create_topic_bucket(
            owner_user_id=workspace_id,
            conversation_id=thread.id,
            title=topic.title,
            summary_brief=topic.summary_brief or f"Spun off from channel topic '{topic.title}'.",
            initial_turn_index=0,
            uncompacted_token_est=0,
            set_focus=True,
        )
        await self.db.commit()
        await self.db.refresh(thread)

        item = WorkspaceThreadItem.model_validate(thread)
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "thread_created",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(thread.id),
                "payload": item.model_dump(mode="json", by_alias=True),
            },
        )
        return WorkspaceThreadDetailResponse(
            thread=item,
            response_details=SchemaResponseDetails(
                status=True, description="Topic spun off into thread.", count=1
            ),
        )

    async def pin_topic_to_workspace_memory(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        topic_id: UUID,
        user_id: UUID,
        payload: PinTopicToWorkspaceMemoryRequest,
    ) -> PinTopicToWorkspaceMemoryResponse:
        """1-click promote a Topic Bucket's decision/brief into Zone-1 Workspace Shared Memory."""
        await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        topics = await self.mem_repo.get_topics_by_ids(
            owner_user_id=workspace_id,
            conversation_id=channel_id,
            topic_ids=[topic_id],
        )
        if not topics:
            raise NotFoundException(
                message="Topic bucket not found in this channel.",
                error_code="WORKSPACE_TOPIC_NOT_FOUND",
            )
        topic = topics[0]
        content = (
            payload.content.strip()
            if payload.content and payload.content.strip()
            else f"{topic.title}: {(topic.summary_brief or topic.title).strip()}"[:600]
        )
        entry = WorkspaceMemory(
            id=generate_uuid(),
            workspace_id=workspace_id,
            created_by_user_id=user_id,
            source_channel_id=channel_id,
            category=payload.category,
            content=content,
            token_count=max(1, count_tokens(content)),
            is_pinned=payload.is_pinned,
        )
        self.db.add(entry)
        await self.db.commit()
        return PinTopicToWorkspaceMemoryResponse(
            memory_id=entry.id,
            content=entry.content,
            response_details=SchemaResponseDetails(
                status=True,
                description="Topic decision pinned to workspace memory.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Multi-Doc Side-by-Side CoWorkspace Canvas & Bidirectional Chat <-> Doc Bridge
    # ------------------------------------------------------------------

    async def list_channel_documents(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        thread_id: UUID | None = None,
    ) -> ChannelDocumentListResponse:
        await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        docs = await self.doc_repo.list_workspace_channel_documents(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
        )
        items = [self._doc_to_item(d) for d in docs]
        return ChannelDocumentListResponse(
            workspace_id=workspace_id,
            channel_id=channel_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True, description="Channel documents retrieved.", count=len(items)
            ),
        )

    async def create_channel_document(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        payload: CreateChannelDocumentRequest,
    ) -> ChannelDocumentDetailResponse:
        await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        doc = await self.doc_repo.create_workspace_channel_document(
            owner_user_id=user_id,
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=payload.thread_id,
            title=payload.title.strip(),
            doc_type=WorkspaceDocType(payload.doc_type),
            content_format=DocContentFormat.MARKDOWN,
        )
        initial_text = payload.content_text or ""
        content_hash = hashlib.sha256(initial_text.encode("utf-8")).hexdigest()
        rev = await self.doc_repo.create_revision(
            document=doc,
            version_number=1,
            author_type=DocAuthorType.USER,
            author_user_id=user_id,
            source_message_id=None,
            change_summary="Initial workspace channel document",
            content_text=initial_text,
            content_hash=content_hash,
        )
        await self.db.commit()
        doc.current_revision = rev

        item = self._doc_to_item(doc)
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "document_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(payload.thread_id) if payload.thread_id else None,
                "payload": item.model_dump(mode="json", by_alias=True),
            },
        )
        return ChannelDocumentDetailResponse(
            document=item,
            response_details=SchemaResponseDetails(
                status=True, description="Channel document created.", count=1
            ),
        )

    async def insert_into_channel_document(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        document_id: UUID,
        user_id: UUID,
        payload: InsertIntoChannelDocumentRequest,
    ) -> ChannelDocumentDetailResponse:
        """Chat/Topic -> Doc bridge: append a chat message, Topic Bucket brief, or markdown snippet into a channel doc."""
        await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        doc = await self.doc_repo.get_document_by_id(
            owner_user_id=user_id, document_id=document_id, include_current_revision=True
        )
        if doc is None or doc.workspace_id != workspace_id:
            raise NotFoundException(
                message="Workspace channel document not found.",
                error_code="WORKSPACE_DOCUMENT_NOT_FOUND",
            )

        blocks: list[str] = []
        if payload.heading and payload.heading.strip():
            blocks.append(f"## {payload.heading.strip()}")

        if payload.source_topic_id is not None:
            topics = await self.mem_repo.get_topics_by_ids(
                owner_user_id=workspace_id,
                conversation_id=channel_id,
                topic_ids=[payload.source_topic_id],
            )
            if not topics:
                raise NotFoundException(
                    message="Source topic bucket not found.",
                    error_code="WORKSPACE_TOPIC_NOT_FOUND",
                )
            t = topics[0]
            blocks.append(f"### {t.title}\n\n{t.summary_brief or '(No summary yet)'}")

        if payload.source_message_id is not None:
            msg = await self.ws_repo.get_message(workspace_id, payload.source_message_id)
            if msg is None:
                raise NotFoundException(
                    message="Source message not found.",
                    error_code="WORKSPACE_MESSAGE_NOT_FOUND",
                )
            names = (
                await self.ws_repo.resolve_display_names([msg.sender_user_id])
                if msg.sender_user_id
                else {}
            )
            speaker = (
                "Rem"
                if msg.sender_type == WorkspaceMessageSenderType.ASSISTANT
                else (names.get(msg.sender_user_id) if msg.sender_user_id else "Teammate")
            )
            blocks.append(f"> **{speaker}**: {msg.content}")

        if payload.markdown_block and payload.markdown_block.strip():
            blocks.append(payload.markdown_block.strip())

        if not blocks:
            raise BadRequestException(
                message="Provide markdown_block, source_message_id, or source_topic_id to insert.",
                error_code="EMPTY_DOCUMENT_INSERT",
            )

        existing_text = (
            doc.current_revision.content_text if doc.current_revision is not None else ""
        ).rstrip()
        addition = "\n\n".join(blocks)
        new_content = f"{existing_text}\n\n{addition}" if existing_text else addition
        new_hash = hashlib.sha256(new_content.encode("utf-8")).hexdigest()
        rev = await self.doc_repo.create_revision(
            document=doc,
            version_number=doc.current_version + 1,
            author_type=DocAuthorType.USER,
            author_user_id=user_id,
            source_message_id=None,
            change_summary="Inserted content from workspace chat/topic",
            content_text=new_content,
            content_hash=new_hash,
        )
        await self.db.commit()
        doc.current_revision = rev

        item = self._doc_to_item(doc)
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "document_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(doc.workspace_thread_id) if doc.workspace_thread_id else None,
                "payload": item.model_dump(mode="json", by_alias=True),
            },
        )
        return ChannelDocumentDetailResponse(
            document=item,
            response_details=SchemaResponseDetails(
                status=True, description="Content inserted into channel document.", count=1
            ),
        )

    async def discuss_doc_quote_in_thread(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        document_id: UUID,
        user_id: UUID,
        quote: str,
        title: str | None = None,
    ) -> WorkspaceThreadDetailResponse:
        """Doc -> Chat bridge: highlight text in a CoWorkspace doc and open a dedicated channel thread."""
        channel = await self._require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        doc = await self.doc_repo.get_document_by_id(
            owner_user_id=user_id, document_id=document_id, include_current_revision=False
        )
        if doc is None or doc.workspace_id != workspace_id:
            raise NotFoundException(
                message="Workspace channel document not found.",
                error_code="WORKSPACE_DOCUMENT_NOT_FOUND",
            )

        cleaned_quote = quote.strip()[:2000]
        thread_title = (
            title.strip()[:160]
            if title and title.strip()
            else f"Doc discussion: {doc.title[:80]}"
        )
        thread = await self.ws_repo.create_thread(
            workspace_id=workspace_id,
            channel_id=channel_id,
            parent_message_id=None,
            title=thread_title,
            created_by_user_id=user_id,
            ai_mode=channel.ai_mode,
            source_document_id=doc.id,
            source_document_quote=cleaned_quote,
        )
        await self.mem_repo.create_topic_bucket(
            owner_user_id=workspace_id,
            conversation_id=thread.id,
            title=thread_title,
            summary_brief=f"### Document Reference ({doc.title})\n> {cleaned_quote}",
            initial_turn_index=0,
            uncompacted_token_est=0,
            set_focus=True,
        )
        await self.db.commit()
        await self.db.refresh(thread)

        item = WorkspaceThreadItem.model_validate(thread)
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "thread_created",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(thread.id),
                "payload": item.model_dump(mode="json", by_alias=True),
            },
        )
        return WorkspaceThreadDetailResponse(
            thread=item,
            response_details=SchemaResponseDetails(
                status=True, description="Document discussion thread created.", count=1
            ),
        )


def get_workspace_collaboration_service(
    db: AsyncSession = Depends(get_async_db),
) -> WorkspaceCollaborationService:
    return WorkspaceCollaborationService(db=db)


__all__ = ["WorkspaceCollaborationService", "get_workspace_collaboration_service"]
