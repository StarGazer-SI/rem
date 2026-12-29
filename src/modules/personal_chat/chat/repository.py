from datetime import datetime, timezone
from typing import Sequence
from uuid import UUID

from fastapi import Depends
from sqlalchemy import delete, literal, or_, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from base.postgres_base import generate_uuid
from database.db_session import get_async_db
from modules.personal_chat.chat.model import (
    Conversation,
    ConversationDocument,
    ConversationStatus,
    Folder,
    Message,
    MessageCitation,
    MessageRole,
)
from modules.rag.ingestion_pipeline.model import ChunkAsset, Document


class ChatRepository:
    """Async SQLAlchemy 2.0 flush-only repository for personal chat conversations, branching & pins."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Conversation CRUD & Folder Ownership
    # ------------------------------------------------------------------

    async def get_owned_folder(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID,
    ) -> Folder | None:
        stmt = (
            select(Folder)
            .where(
                Folder.id == folder_id,
                Folder.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_conversation_by_id(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation | None:
        stmt = (
            select(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_conversations(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID | None = None,
        status: ConversationStatus | None = None,
        include_empty: bool = False,
        limit: int = 20,
        cursor_ts: datetime | None = None,
        cursor_id: UUID | None = None,
    ) -> tuple[list[Conversation], bool]:
        """Keyset-paginated conversation list backed by `ix_chat_conv_owner_activity_id_desc`."""
        stmt = select(Conversation).where(
            Conversation.owner_user_id == owner_user_id
        )
        if not include_empty:
            stmt = stmt.where(
                or_(
                    Conversation.active_leaf_message_id.is_not(None),
                    Conversation.turn_count > 0,
                )
            )
        if folder_id is not None:
            stmt = stmt.where(Conversation.folder_id == folder_id)
        if status is not None:
            stmt = stmt.where(Conversation.status == status)
        else:
            # Exclude archived conversations by default unless explicitly requested
            stmt = stmt.where(Conversation.status != ConversationStatus.ARCHIVED)

        if cursor_ts is not None and cursor_id is not None:
            stmt = stmt.where(
                tuple_(Conversation.last_message_at, Conversation.id)
                < tuple_(cursor_ts, cursor_id)
            )

        stmt = stmt.order_by(
            Conversation.last_message_at.desc(),
            Conversation.id.desc(),
        ).limit(limit + 1)
        rows = list((await self.db.execute(stmt)).scalars().all())
        has_more = len(rows) > limit
        return rows[:limit], has_more

    async def create_conversation(
        self,
        *,
        owner_user_id: UUID,
        title: str = "New Chat",
        folder_id: UUID | None = None,
        custom_instructions: str | None = None,
        model_override: str | None = None,
    ) -> Conversation:
        now = datetime.now(timezone.utc)
        conversation = Conversation(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            title=title,
            custom_instructions=custom_instructions,
            model_override=model_override,
            last_message_at=now,
        )
        self.db.add(conversation)
        await self.db.flush()
        return conversation

    async def update_conversation(
        self,
        conversation: Conversation,
        updates: dict,
    ) -> Conversation:
        for field_name, value in updates.items():
            if hasattr(conversation, field_name):
                setattr(conversation, field_name, value)
        self.db.add(conversation)
        await self.db.flush()
        return conversation

    async def delete_conversation(self, conversation: Conversation) -> None:
        await self.db.delete(conversation)
        await self.db.flush()

    # ------------------------------------------------------------------
    # Message Tree, Citations & Copy-on-Fork
    # ------------------------------------------------------------------

    async def list_active_branch_messages_page(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        active_leaf_message_id: UUID | None,
        limit: int = 30,
        before_cursor_ts: datetime | None = None,
        before_cursor_id: UUID | None = None,
        around_message_id: UUID | None = None,
    ) -> tuple[list[Message], dict[UUID | None, list[UUID]], bool]:
        """Fetch one keyset-paginated window of the active branch (oldest -> newest) + sibling map.

        Uses:
        - Bounded `WITH RECURSIVE` ancestor walk stopping at `limit + 1` rows when an active leaf
          exists (never scans the entire thread).
        - Composite B-tree `ix_chat_msg_conv_created_id_desc (conversation_id, created_at DESC, id DESC)`
          for chronological keyset seek when no leaf is set or filtering strictly before cursor.
        - Targeted sibling lookup via `ix_chat_msg_conv_parent (conversation_id, parent_message_id)`
          strictly for the `parent_message_id`s present on this page.
        """
        page_ids: list[UUID] = []
        has_more = False

        if around_message_id is not None:
            # Walk the active branch (or chronological thread if no leaf set) and slice
            # a balanced window centered around `around_message_id`.
            if active_leaf_message_id is not None:
                base_q = select(
                    Message.id,
                    Message.parent_message_id,
                    literal(0).label("depth"),
                ).where(
                    Message.id == active_leaf_message_id,
                    Message.conversation_id == conversation_id,
                    Message.owner_user_id == owner_user_id,
                )
                cte = base_q.cte(name="active_branch_around", recursive=True)
                recursive_q = select(
                    Message.id,
                    Message.parent_message_id,
                    (cte.c.depth + 1).label("depth"),
                ).where(
                    Message.id == cte.c.parent_message_id,
                    Message.conversation_id == conversation_id,
                    Message.owner_user_id == owner_user_id,
                    cte.c.depth < 2000,
                )
                cte = cte.union_all(recursive_q)
                walk_rows = list(
                    (
                        await self.db.execute(
                            select(cte.c.id).order_by(cte.c.depth.asc())
                        )
                    ).scalars().all()
                )
                ordered_ids = list(reversed(walk_rows))
            else:
                ordered_ids = list(
                    (
                        await self.db.execute(
                            select(Message.id)
                            .where(
                                Message.owner_user_id == owner_user_id,
                                Message.conversation_id == conversation_id,
                            )
                            .order_by(Message.created_at.asc(), Message.id.asc())
                        )
                    ).scalars().all()
                )

            try:
                target_idx = ordered_ids.index(around_message_id)
            except ValueError:
                return [], {}, False

            half = limit // 2
            start_idx = max(0, target_idx - half)
            end_idx = min(len(ordered_ids), start_idx + limit)
            start_idx = max(0, end_idx - limit)
            page_ids = ordered_ids[start_idx:end_idx]
            has_more = start_idx > 0
        elif active_leaf_message_id is not None:
            # Determine starting node for the upward ancestor walk
            start_id = active_leaf_message_id
            skip_start = False
            if before_cursor_id is not None:
                start_id = before_cursor_id
                skip_start = True

            base_q = select(
                Message.id,
                Message.parent_message_id,
                literal(0).label("depth"),
            ).where(
                Message.id == start_id,
                Message.conversation_id == conversation_id,
                Message.owner_user_id == owner_user_id,
            )
            cte = base_q.cte(name="active_branch_walk", recursive=True)
            max_depth = limit + (2 if skip_start else 1)
            recursive_q = select(
                Message.id,
                Message.parent_message_id,
                (cte.c.depth + 1).label("depth"),
            ).where(
                Message.id == cte.c.parent_message_id,
                Message.conversation_id == conversation_id,
                Message.owner_user_id == owner_user_id,
                cte.c.depth < max_depth,
            )
            cte = cte.union_all(recursive_q)
            walk_stmt = select(cte.c.id, cte.c.depth).order_by(cte.c.depth.asc())
            walk_rows = list((await self.db.execute(walk_stmt)).all())
            if skip_start and walk_rows:
                walk_rows = walk_rows[1:]
            has_more = len(walk_rows) > limit
            # Reverse depth order so returned messages flow chronologically (oldest -> newest)
            page_ids = [row[0] for row in reversed(walk_rows[:limit])]
        else:
            keyset_stmt = select(Message.id).where(
                Message.owner_user_id == owner_user_id,
                Message.conversation_id == conversation_id,
            )
            if before_cursor_ts is not None and before_cursor_id is not None:
                keyset_stmt = keyset_stmt.where(
                    tuple_(Message.created_at, Message.id)
                    < tuple_(before_cursor_ts, before_cursor_id)
                )
            keyset_stmt = keyset_stmt.order_by(
                Message.created_at.desc(),
                Message.id.desc(),
            ).limit(limit + 1)
            raw_ids = list((await self.db.execute(keyset_stmt)).scalars().all())
            has_more = len(raw_ids) > limit
            page_ids = list(reversed(raw_ids[:limit]))

        if not page_ids:
            return [], {}, False

        msg_stmt = (
            select(Message)
            .options(
                selectinload(Message.citations).selectinload(MessageCitation.document),
                selectinload(Message.citations).selectinload(MessageCitation.chunk_asset),
                selectinload(Message.citations).selectinload(MessageCitation.tabular_table),
            )
            .where(Message.id.in_(page_ids))
        )
        msgs_by_id = {
            m.id: m for m in (await self.db.execute(msg_stmt)).scalars().all()
        }
        ordered_msgs = [msgs_by_id[mid] for mid in page_ids if mid in msgs_by_id]

        # Targeted sibling lookup ONLY for parent_message_ids on this page
        parent_ids = {m.parent_message_id for m in ordered_msgs}
        non_null_parents = [pid for pid in parent_ids if pid is not None]
        include_root = None in parent_ids

        sibling_map: dict[UUID | None, list[UUID]] = {}
        if non_null_parents:
            sib_stmt = (
                select(Message.parent_message_id, Message.id)
                .where(
                    Message.conversation_id == conversation_id,
                    Message.parent_message_id.in_(non_null_parents),
                )
                .order_by(Message.created_at.asc(), Message.id.asc())
            )
            for p_id, m_id in (await self.db.execute(sib_stmt)).all():
                sibling_map.setdefault(p_id, []).append(m_id)
        if include_root:
            root_stmt = (
                select(Message.id)
                .where(
                    Message.conversation_id == conversation_id,
                    Message.parent_message_id.is_(None),
                )
                .order_by(Message.created_at.asc(), Message.id.asc())
            )
            sibling_map[None] = list(
                (await self.db.execute(root_stmt)).scalars().all()
            )

        return ordered_msgs, sibling_map, has_more

    async def list_active_branch_user_outline(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        active_leaf_message_id: UUID | None,
        limit: int = 100,
    ) -> list[tuple[UUID, int, str, datetime]]:
        """Return lightweight ``(id, turn_index, content, created_at)`` tuples for active-branch user messages."""
        if active_leaf_message_id is not None:
            base_q = select(
                Message.id,
                Message.parent_message_id,
                Message.role,
                Message.turn_index,
                Message.content,
                Message.created_at,
                literal(0).label("depth"),
            ).where(
                Message.id == active_leaf_message_id,
                Message.conversation_id == conversation_id,
                Message.owner_user_id == owner_user_id,
            )
            cte = base_q.cte(name="active_branch_outline", recursive=True)
            recursive_q = select(
                Message.id,
                Message.parent_message_id,
                Message.role,
                Message.turn_index,
                Message.content,
                Message.created_at,
                (cte.c.depth + 1).label("depth"),
            ).where(
                Message.id == cte.c.parent_message_id,
                Message.conversation_id == conversation_id,
                Message.owner_user_id == owner_user_id,
                cte.c.depth < 2000,
            )
            cte = cte.union_all(recursive_q)
            stmt = (
                select(cte.c.id, cte.c.turn_index, cte.c.content, cte.c.created_at)
                .where(cte.c.role == MessageRole.USER)
                .order_by(cte.c.depth.desc())
            )
            rows = list((await self.db.execute(stmt)).all())
            if len(rows) > limit:
                rows = rows[-limit:]
            return [(r[0], int(r[1]), str(r[2] or ""), r[3]) for r in rows]

        stmt = (
            select(Message.id, Message.turn_index, Message.content, Message.created_at)
            .where(
                Message.owner_user_id == owner_user_id,
                Message.conversation_id == conversation_id,
                Message.role == MessageRole.USER,
            )
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        rows = list((await self.db.execute(stmt)).all())
        if len(rows) > limit:
            rows = rows[-limit:]
        return [(r[0], int(r[1]), str(r[2] or ""), r[3]) for r in rows]

    async def list_conversation_messages_with_citations(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> list[Message]:
        """Fetch all messages in a conversation with eager-loaded citations & asset metadata (zero N+1)."""
        stmt = (
            select(Message)
            .options(
                selectinload(Message.citations).selectinload(MessageCitation.document),
                selectinload(Message.citations).selectinload(MessageCitation.chunk_asset),
                selectinload(Message.citations).selectinload(MessageCitation.tabular_table),
            )
            .where(
                Message.owner_user_id == owner_user_id,
                Message.conversation_id == conversation_id,
            )
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def copy_on_fork(
        self,
        *,
        owner_user_id: UUID,
        source_conversation: Conversation,
        source_message_id: UUID,
        linear_messages: Sequence[Message],
        title: str,
        folder_id: UUID | None,
        copy_pinned_documents: bool = True,
    ) -> tuple[Conversation, dict[UUID, UUID]]:
        """Atomically clone `linear_messages` + citations (+ optional pins) into a new Conversation.

        Flush-only: caller owns `commit()` / `rollback()`.
        Returns `(forked_conversation, copied_message_id_map)`.
        """
        fork_conv_id = generate_uuid()
        forked = Conversation(
            id=fork_conv_id,
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            title=title[:255],
            custom_instructions=source_conversation.custom_instructions,
            model_override=source_conversation.model_override,
            visibility=source_conversation.visibility,
            status=ConversationStatus.ACTIVE,
            forked_from_conversation_id=source_conversation.id,
            forked_from_message_id=source_message_id,
            turn_count=0,
            last_message_at=None,
        )
        self.db.add(forked)
        await self.db.flush()

        copied_msg_id_map: dict[UUID, UUID] = {}
        new_messages: list[Message] = []
        new_citations: list[MessageCitation] = []
        last_created_at: datetime | None = None
        assistant_turns = 0

        for src_msg in linear_messages:
            new_msg_id = generate_uuid()
            copied_msg_id_map[src_msg.id] = new_msg_id
            mapped_parent = (
                copied_msg_id_map.get(src_msg.parent_message_id)
                if src_msg.parent_message_id is not None
                else None
            )
            if src_msg.role == MessageRole.ASSISTANT:
                assistant_turns += 1
            if src_msg.created_at is not None:
                last_created_at = src_msg.created_at

            new_messages.append(
                Message(
                    id=new_msg_id,
                    conversation_id=fork_conv_id,
                    owner_user_id=owner_user_id,
                    parent_message_id=mapped_parent,
                    turn_index=src_msg.turn_index,
                    role=src_msg.role,
                    content=src_msg.content,
                    status=src_msg.status,
                    model_name=src_msg.model_name,
                    token_count=src_msg.token_count,
                    metadata_json=dict(src_msg.metadata_json or {}),
                )
            )
            for cit in src_msg.citations or []:
                new_citations.append(
                    MessageCitation(
                        id=generate_uuid(),
                        message_id=new_msg_id,
                        document_id=cit.document_id,
                        chunk_asset_id=cit.chunk_asset_id,
                        tabular_table_id=cit.tabular_table_id,
                        qdrant_chunk_id=cit.qdrant_chunk_id,
                        citation_index=cit.citation_index,
                        citation_type=cit.citation_type,
                        page_number=cit.page_number,
                        relevance_score=cit.relevance_score,
                        excerpt=cit.excerpt,
                    )
                )

        if new_messages:
            self.db.add_all(new_messages)
            await self.db.flush()
        if new_citations:
            self.db.add_all(new_citations)
            await self.db.flush()

        if copy_pinned_documents:
            src_pins = await self.list_conversation_pins(
                conversation_id=source_conversation.id
            )
            cloned_pins = [
                ConversationDocument(
                    conversation_id=fork_conv_id,
                    document_id=pin.document_id,
                    pinned_by_user_id=owner_user_id,
                )
                for pin in src_pins
            ]
            if cloned_pins:
                self.db.add_all(cloned_pins)
                await self.db.flush()

        forked.active_leaf_message_id = copied_msg_id_map.get(source_message_id)
        forked.turn_count = assistant_turns
        forked.last_message_at = last_created_at
        self.db.add(forked)
        await self.db.flush()

        return forked, copied_msg_id_map

    # ------------------------------------------------------------------
    # Effective Context & Pinned RAG Documents
    # ------------------------------------------------------------------

    async def get_conversation_with_effective_context(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation | None:
        """Eager-load conversation, parent folder, and both pin sets in one round-trip (zero N+1)."""
        stmt = (
            select(Conversation)
            .options(
                selectinload(Conversation.folder).selectinload(Folder.pinned_documents),
                selectinload(Conversation.pinned_documents),
            )
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_owned_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> Document | None:
        """Strictly verify document existence and ownership in `ingestion.documents`."""
        stmt = (
            select(Document)
            .where(
                Document.id == document_id,
                Document.user_id == owner_user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def get_owned_documents_by_ids(
        self,
        *,
        owner_user_id: UUID,
        document_ids: Sequence[UUID],
    ) -> list[Document]:
        """Batch-fetch user-owned Document records by UUID list."""
        unique_ids = list(dict.fromkeys(document_ids))
        if not unique_ids:
            return []
        stmt = select(Document).where(
            Document.id.in_(unique_ids),
            Document.user_id == owner_user_id,
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def get_owned_chunk_assets_by_chunk_ids(
        self,
        *,
        owner_user_id: UUID,
        chunk_ids: Sequence[UUID],
    ) -> list[ChunkAsset]:
        """Batch-fetch user-owned ChunkAsset records matching Qdrant chunk UUIDs."""
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return []
        stmt = (
            select(ChunkAsset)
            .join(Document, ChunkAsset.document_id == Document.id)
            .where(
                ChunkAsset.chunk_id.in_(unique_ids),
                or_(
                    ChunkAsset.user_id == owner_user_id,
                    Document.user_id == owner_user_id,
                ),
            )
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def get_conversation_pin(
        self,
        *,
        conversation_id: UUID,
        document_id: UUID,
    ) -> ConversationDocument | None:
        stmt = (
            select(ConversationDocument)
            .where(
                ConversationDocument.conversation_id == conversation_id,
                ConversationDocument.document_id == document_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_conversation_pins(
        self,
        *,
        conversation_id: UUID,
    ) -> Sequence[ConversationDocument]:
        stmt = (
            select(ConversationDocument)
            .options(selectinload(ConversationDocument.document))
            .where(ConversationDocument.conversation_id == conversation_id)
            .order_by(ConversationDocument.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return result.scalars().all()

    async def pin_document_to_conversation(
        self,
        *,
        conversation_id: UUID,
        document_id: UUID,
        pinned_by_user_id: UUID,
    ) -> ConversationDocument:
        pin = ConversationDocument(
            conversation_id=conversation_id,
            document_id=document_id,
            pinned_by_user_id=pinned_by_user_id,
        )
        self.db.add(pin)
        await self.db.flush()
        return pin

    async def unpin_document_from_conversation(
        self,
        *,
        conversation_id: UUID,
        document_id: UUID,
    ) -> bool:
        stmt = (
            delete(ConversationDocument)
            .where(
                ConversationDocument.conversation_id == conversation_id,
                ConversationDocument.document_id == document_id,
            )
            .returning(ConversationDocument.document_id)
        )
        deleted_id = (await self.db.execute(stmt)).scalar_one_or_none()
        await self.db.flush()
        return deleted_id is not None
