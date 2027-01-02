from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from database.db_session import get_async_db
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    DocumentRevision,
    WorkspaceDocStatus,
    WorkspaceDocType,
    WorkspaceDocument,
)
from modules.personal_chat.chat.model import Conversation, ConversationDocument
from modules.rag.ingestion_pipeline.model import ChunkAsset, Document, IngestionStatus
from modules.rag.ingestion_pipeline.schema import ALLOWED_IMAGE_MIME_TYPES

_MAX_PERSISTED_COAUTHOR_MESSAGES = 60


class CoWorkspaceRepository:
    """Async SQLAlchemy 2.0 flush-only repository for conversation-scoped CoWorkspace documents."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    async def get_owned_conversation(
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
        return (await self.db.execute(stmt)).scalars().first()

    async def create_document(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        title: str,
        doc_type: WorkspaceDocType,
        content_format: DocContentFormat,
    ) -> WorkspaceDocument:
        doc = WorkspaceDocument(
            owner_user_id=owner_user_id,
            folder_id=None,
            conversation_id=conversation_id,
            title=title,
            doc_type=doc_type,
            content_format=content_format,
            status=WorkspaceDocStatus.DRAFT,
            current_version=1,
            coauthor_messages_json=[],
        )
        self.db.add(doc)
        await self.db.flush()
        return doc

    async def create_revision(
        self,
        *,
        document: WorkspaceDocument,
        version_number: int,
        author_type: DocAuthorType,
        author_user_id: UUID | None,
        source_message_id: UUID | None,
        change_summary: str | None,
        content_text: str,
        content_hash: str,
    ) -> DocumentRevision:
        rev = DocumentRevision(
            document_id=document.id,
            version_number=version_number,
            author_type=author_type,
            author_user_id=author_user_id,
            source_message_id=source_message_id,
            change_summary=change_summary,
            content_text=content_text,
            content_hash=content_hash,
        )
        self.db.add(rev)
        await self.db.flush()

        document.current_version = version_number
        document.current_revision_id = rev.id
        self.db.add(document)
        await self.db.flush()
        return rev

    async def lock_document_row(self, *, document_id: UUID) -> None:
        """Acquire a row-level ``FOR UPDATE`` lock on ``WorkspaceDocument`` to serialize concurrent writes."""
        stmt = (
            select(WorkspaceDocument.id)
            .where(WorkspaceDocument.id == document_id)
            .with_for_update()
            .limit(1)
        )
        await self.db.execute(stmt)

    async def get_document_by_id(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        include_current_revision: bool = True,
    ) -> WorkspaceDocument | None:
        stmt = select(WorkspaceDocument).where(WorkspaceDocument.id == document_id)
        if include_current_revision:
            stmt = stmt.options(selectinload(WorkspaceDocument.current_revision))
        stmt = stmt.limit(1)
        doc = (await self.db.execute(stmt)).scalars().first()
        if doc is None:
            return None

        # Personal CoWorkspace doc -> strict single-owner isolation
        if doc.workspace_id is None:
            return doc if doc.owner_user_id == owner_user_id else None

        # Workspace-scoped CoWorkspace doc -> authorize via workspace & channel access
        from modules.workspace.repository import WorkspaceRepository

        ws_repo = WorkspaceRepository(self.db)
        if await ws_repo.can_user_access_workspace_doc(
            workspace_id=doc.workspace_id,
            channel_id=doc.workspace_channel_id,
            user_id=owner_user_id,
        ):
            return doc
        return None

    async def create_workspace_channel_document(
        self,
        *,
        owner_user_id: UUID,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        title: str,
        doc_type: WorkspaceDocType,
        content_format: DocContentFormat,
    ) -> WorkspaceDocument:
        doc = WorkspaceDocument(
            owner_user_id=owner_user_id,
            folder_id=None,
            conversation_id=None,
            workspace_id=workspace_id,
            workspace_channel_id=channel_id,
            workspace_thread_id=thread_id,
            title=title,
            doc_type=doc_type,
            content_format=content_format,
            status=WorkspaceDocStatus.DRAFT,
            current_version=1,
            coauthor_messages_json=[],
        )
        self.db.add(doc)
        await self.db.flush()
        return doc

    async def list_workspace_channel_documents(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None = None,
    ) -> list[WorkspaceDocument]:
        stmt = (
            select(WorkspaceDocument)
            .where(
                WorkspaceDocument.workspace_id == workspace_id,
                WorkspaceDocument.workspace_channel_id == channel_id,
            )
            .options(selectinload(WorkspaceDocument.current_revision))
            .order_by(WorkspaceDocument.updated_at.desc())
        )
        if thread_id is not None:
            stmt = stmt.where(WorkspaceDocument.workspace_thread_id == thread_id)
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_documents(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID | None = None,
        status: WorkspaceDocStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[WorkspaceDocument]:
        stmt = select(WorkspaceDocument).where(
            WorkspaceDocument.owner_user_id == owner_user_id
        )
        if conversation_id is not None:
            stmt = stmt.where(WorkspaceDocument.conversation_id == conversation_id)
        if status is not None:
            stmt = stmt.where(WorkspaceDocument.status == status)
        stmt = (
            stmt.order_by(WorkspaceDocument.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def update_document(
        self,
        document: WorkspaceDocument,
        updates: dict[str, Any],
    ) -> WorkspaceDocument:
        for field_name, value in updates.items():
            if hasattr(document, field_name):
                setattr(document, field_name, value)
        self.db.add(document)
        await self.db.flush()
        return document

    async def delete_document(self, document: WorkspaceDocument) -> None:
        await self.db.delete(document)
        await self.db.flush()

    async def list_revisions(
        self,
        *,
        document_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentRevision]:
        stmt = (
            select(DocumentRevision)
            .where(DocumentRevision.document_id == document_id)
            .order_by(DocumentRevision.version_number.desc())
            .limit(limit)
            .offset(offset)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def get_revision_by_version(
        self,
        *,
        document_id: UUID,
        version_number: int,
    ) -> DocumentRevision | None:
        stmt = (
            select(DocumentRevision)
            .where(
                DocumentRevision.document_id == document_id,
                DocumentRevision.version_number == version_number,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalars().first()

    async def update_revision_in_place(
        self,
        *,
        document: WorkspaceDocument,
        revision: DocumentRevision,
        content_text: str,
        content_hash: str,
        change_summary: str | None = None,
    ) -> DocumentRevision:
        """Coalesce an auto-save draft edit into the active revision without inflating version numbers."""
        revision.content_text = content_text
        revision.content_hash = content_hash
        if change_summary is not None:
            revision.change_summary = change_summary
        document.updated_at = datetime.now(timezone.utc)
        self.db.add(revision)
        self.db.add(document)
        await self.db.flush()
        return revision

    # ------------------------------------------------------------------
    # CoAuthor Side-Panel Persisted History (JSONB)
    # ------------------------------------------------------------------

    async def append_coauthor_messages(
        self,
        *,
        document: WorkspaceDocument,
        new_entries: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        existing = list(getattr(document, "coauthor_messages_json", None) or [])
        merged = (existing + new_entries)[-_MAX_PERSISTED_COAUTHOR_MESSAGES:]
        document.coauthor_messages_json = merged
        self.db.add(document)
        await self.db.flush()
        return merged

    async def clear_coauthor_messages(
        self,
        *,
        document: WorkspaceDocument,
    ) -> None:
        document.coauthor_messages_json = []
        self.db.add(document)
        await self.db.flush()

    # ------------------------------------------------------------------
    # Conversation RAG & Embeddable Image Asset Lookups
    # ------------------------------------------------------------------

    async def list_conversation_pinned_document_ids(
        self,
        *,
        conversation_id: UUID,
    ) -> list[UUID]:
        stmt = select(ConversationDocument.document_id).where(
            ConversationDocument.conversation_id == conversation_id
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def create_image_document(
        self,
        *,
        owner_user_id: UUID,
        source: str,
        filename: str,
        file_type: str,
        mime_type: str,
        file_size_bytes: int,
        storage_key: str,
    ) -> Document:
        """Persist an uploaded or generated CoWorkspace image as a COMPLETED owned Document."""
        doc = Document(
            user_id=owner_user_id,
            source=source,
            filename=filename[:255],
            file_type=file_type[:32],
            mime_type=mime_type[:128],
            file_size_bytes=file_size_bytes,
            storage_key=storage_key[:512],
            status=IngestionStatus.COMPLETED,
        )
        self.db.add(doc)
        await self.db.flush()
        return doc

    async def get_accessible_image_storage_keys(
        self,
        *,
        owner_user_id: UUID,
        asset_ids: list[UUID],
    ) -> dict[UUID, tuple[str, str | None]]:
        """Resolve owned `cowork-asset://<uuid>` IDs to `(storage_key, mime_type)` across Documents & ChunkAssets."""
        unique_ids = list(dict.fromkeys(asset_ids))
        if not unique_ids:
            return {}

        resolved: dict[UUID, tuple[str, str | None]] = {}

        doc_stmt = select(Document.id, Document.storage_key, Document.mime_type).where(
            Document.id.in_(unique_ids),
            Document.user_id == owner_user_id,
            Document.storage_key.is_not(None),
        )
        for did, key, mime in (await self.db.execute(doc_stmt)).all():
            if key:
                resolved[did] = (str(key), mime)

        remaining = [aid for aid in unique_ids if aid not in resolved]
        if remaining:
            asset_stmt = select(
                ChunkAsset.id, ChunkAsset.storage_key, ChunkAsset.mime_type
            ).where(
                ChunkAsset.id.in_(remaining),
                ChunkAsset.user_id == owner_user_id,
                ChunkAsset.storage_key.is_not(None),
            )
            for aid, key, mime in (await self.db.execute(asset_stmt)).all():
                if key:
                    resolved[aid] = (str(key), mime)

        return resolved

    async def list_conversation_embeddable_images(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List extracted PDF/Excel visual assets (ChunkAssets) + recent user images available to embed."""
        pinned_doc_ids = await self.list_conversation_pinned_document_ids(
            conversation_id=conversation_id
        )
        results: list[dict[str, Any]] = []

        if pinned_doc_ids:
            asset_stmt = (
                select(ChunkAsset)
                .where(
                    ChunkAsset.document_id.in_(pinned_doc_ids),
                    ChunkAsset.user_id == owner_user_id,
                )
                .order_by(ChunkAsset.created_at.desc())
                .limit(limit)
            )
            for asset in (await self.db.execute(asset_stmt)).scalars().all():
                results.append(
                    {
                        "asset_id": str(asset.id),
                        "asset_uri": f"cowork-asset://{asset.id}",
                        "source_kind": "extracted_figure",
                        "page": asset.page,
                        "description": (asset.vlm_description or f"{asset.asset_type.value} on page {asset.page}")[:240],
                    }
                )

        # Also include user-uploaded standalone images (recent)
        img_stmt = (
            select(Document)
            .where(
                Document.user_id == owner_user_id,
                Document.mime_type.in_(list(ALLOWED_IMAGE_MIME_TYPES)),
            )
            .order_by(Document.created_at.desc())
            .limit(max(5, limit - len(results)))
        )
        for doc in (await self.db.execute(img_stmt)).scalars().all():
            results.append(
                {
                    "asset_id": str(doc.id),
                    "asset_uri": f"cowork-asset://{doc.id}",
                    "source_kind": "uploaded_image",
                    "filename": doc.filename,
                    "description": doc.filename,
                }
            )
        return results[:limit]


WorkspaceDocumentRepository = CoWorkspaceRepository

__all__ = ["CoWorkspaceRepository", "WorkspaceDocumentRepository"]
