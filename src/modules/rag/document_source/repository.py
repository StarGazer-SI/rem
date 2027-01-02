from uuid import UUID

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from modules.rag.ingestion_pipeline.model import ChunkAsset, Document, TabularTable
from modules.workspace.model import WorkspaceMember, WorkspaceMessageAttachment


class DocumentSourceRepository:
    """Async SQLAlchemy 2.0 read-only repository for Document Source Modal lookups.

    Tenant access checks are centralized in ``get_accessible_document`` so Phase 2
    shared workspace/channel ACLs can be added in one place.
    """

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    async def get_accessible_document(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
    ) -> Document | None:
        """Fetch a Document row if owned by ``user_id`` OR shared inside a Workspace ``user_id`` belongs to."""
        stmt = (
            select(Document)
            .where(
                Document.id == document_id,
                Document.user_id == user_id,
            )
            .limit(1)
        )
        owned = (await self.db.execute(stmt)).scalars().first()
        if owned is not None:
            return owned

        # Phase 2 shared workspace/channel ACL: allow workspace members to inspect cited channel documents
        ws_stmt = (
            select(Document)
            .join(
                WorkspaceMessageAttachment,
                WorkspaceMessageAttachment.ingestion_document_id == Document.id,
            )
            .join(
                WorkspaceMember,
                WorkspaceMember.workspace_id == WorkspaceMessageAttachment.workspace_id,
            )
            .where(
                Document.id == document_id,
                WorkspaceMember.user_id == user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(ws_stmt)).scalars().first()

    async def get_document_workspace_id(self, document_id: UUID) -> UUID | None:
        """Return the owning Workspace UUID if this document is linked to a Workspace channel."""
        stmt = (
            select(WorkspaceMessageAttachment.workspace_id)
            .where(WorkspaceMessageAttachment.ingestion_document_id == document_id)
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_chunk_asset(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        chunk_asset_id: UUID | None = None,
        chunk_id: UUID | None = None,
    ) -> ChunkAsset | None:
        """Fetch an owned ChunkAsset matching ``chunk_asset_id`` or ``(document_id, chunk_id)``."""
        stmt = select(ChunkAsset).where(
            ChunkAsset.document_id == document_id,
            ChunkAsset.user_id == user_id,
        )
        if chunk_asset_id is not None:
            stmt = stmt.where(ChunkAsset.id == chunk_asset_id)
        elif chunk_id is not None:
            stmt = stmt.where(ChunkAsset.chunk_id == chunk_id)
        else:
            return None

        return (await self.db.execute(stmt.limit(1))).scalars().first()

    async def get_tabular_table(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        tabular_table_id: UUID | None = None,
        chunk_id: UUID | None = None,
    ) -> TabularTable | None:
        """Fetch an owned TabularTable matching ID, chunk_id, or the document's primary table."""
        base = select(TabularTable).where(
            TabularTable.document_id == document_id,
            TabularTable.user_id == user_id,
        )
        if tabular_table_id is not None:
            row = (
                await self.db.execute(
                    base.where(TabularTable.id == tabular_table_id).limit(1)
                )
            ).scalars().first()
            if row is not None:
                return row
        if chunk_id is not None:
            row = (
                await self.db.execute(
                    base.where(TabularTable.chunk_id == chunk_id).limit(1)
                )
            ).scalars().first()
            if row is not None:
                return row
        return (
            await self.db.execute(
                base.order_by(TabularTable.created_at.asc()).limit(1)
            )
        ).scalars().first()
