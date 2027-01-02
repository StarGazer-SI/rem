from uuid import UUID

from fastapi import Depends
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from modules.personal_chat.chat.model import (
    Conversation,
    ConversationDocument,
    Folder,
    FolderDocument,
)
from modules.rag.ingestion_pipeline.model import (
    AssetType,
    ChunkAsset,
    Document,
    IngestedDocument,
    IngestionStatus,
    TabularTable,
)
from modules.workspace.model import WorkspaceMessageAttachment


class IngestionRepository:
    def __init__(self, db: AsyncSession = Depends(get_async_db)):
        self.db = db


    async def compare_hash_content(
        self, content_hash: str, collection_name: str
    ) -> UUID | None:
        stmt = (
            select(IngestedDocument.document_id)
            .where(IngestedDocument.content_hash == content_hash)
            .where(IngestedDocument.collection_name == collection_name)
            .where(IngestedDocument.ingested_at.is_not(None))
            .limit(1)
        )

        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()


    async def create_documents(
        self, documents: list[dict], user_id: UUID | None = None
    ) -> list[Document]:
        if not documents:
            return []

        docs_to_create = [
            Document(
                source=document["source"],
                filename=document["filename"],
                file_type=document["file_type"],
                mime_type=document["mime_type"],
                file_size_bytes=document["file_size_bytes"],
                storage_key=document["storage_key"],
                status=document.get("status", IngestionStatus.PENDING),
                user_id=user_id if user_id is not None else document.get("user_id"),
            )
            for document in documents
        ]

        self.db.add_all(docs_to_create)
        await self.db.flush()
        return docs_to_create


    async def create_ingested_document(self, data: dict, user_id: UUID | None = None) -> IngestedDocument:
        ingested = IngestedDocument(
            document_id=data["document_id"],
            user_id=user_id if user_id is not None else data.get("user_id"),
            collection_name=data["collection_name"],
            content_hash=data["content_hash"],
            chunking_strategy=data.get("chunking_strategy"),
            pdf_triage=data.get("pdf_triage"),
            embedding_model=data.get("embedding_model"),
            chunk_count=data.get("chunk_count"),
            error_message=data.get("error_message"),
            ingested_at=data.get("ingested_at"),
        )
        self.db.add(ingested)
        await self.db.flush()
        return ingested


    async def create_chunk_assets(
        self, assets: list[dict], user_id: UUID | None = None
    ) -> list[ChunkAsset]:
        if not assets:
            return []

        rows = [
            ChunkAsset(
                document_id=asset["document_id"],
                user_id=user_id if user_id is not None else asset.get("user_id"),
                chunk_id=asset["chunk_id"],
                asset_id=asset["asset_id"],
                asset_type=asset.get("asset_type", AssetType.IMAGE),
                storage_bucket=asset["storage_bucket"],
                storage_key=asset["storage_key"],
                mime_type=asset.get("mime_type", "image/png"),
                file_size_bytes=asset.get("file_size_bytes"),
                width=asset.get("width"),
                height=asset.get("height"),
                page=asset.get("page"),
                bbox=asset.get("bbox"),
                vlm_description=asset.get("vlm_description"),
                vlm_model=asset.get("vlm_model"),
            )
            for asset in assets
        ]

        self.db.add_all(rows)
        await self.db.flush()
        return rows


    async def create_tabular_tables(
        self, tables: list[dict], user_id: UUID | None = None
    ) -> list[TabularTable]:
        if not tables:
            return []

        rows = [
            TabularTable(
                document_id=table["document_id"],
                user_id=user_id if user_id is not None else table.get("user_id"),
                chunk_id=table.get("chunk_id"),
                sheet_name=table.get("sheet_name"),
                table_title=table.get("table_title"),
                duckdb_table_name=table["duckdb_table_name"],
                row_count=table.get("row_count", 0),
                column_count=table.get("column_count", 0),
                columns_schema=table.get("columns_schema", []),
                relationships_meta=table.get("relationships_meta", {}),
            )
            for table in tables
        ]

        self.db.add_all(rows)
        await self.db.flush()
        return rows


    async def update_document_status(self, id: UUID, new_status: IngestionStatus) -> bool:
        stmt = (
            update(Document)
            .where(Document.id == id)
            .where(Document.status != new_status)
            .values(status=new_status)
        )

        result = await self.db.execute(stmt)
        return (result.rowcount or 0) > 0

    async def verify_conversation_ownership(
        self, conversation_id: UUID, user_id: UUID
    ) -> bool:
        """Return True if ``conversation_id`` exists and belongs to ``user_id``."""
        stmt = (
            select(Conversation.id)
            .where(
                Conversation.id == conversation_id,
                Conversation.owner_user_id == user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def verify_folder_ownership(
        self, folder_id: UUID, user_id: UUID
    ) -> bool:
        """Return True if ``folder_id`` exists and belongs to ``user_id``."""
        stmt = (
            select(Folder.id)
            .where(
                Folder.id == folder_id,
                Folder.owner_user_id == user_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def link_documents_to_conversations(
        self, links: list[tuple[UUID, UUID]], user_id: UUID
    ) -> None:
        """Idempotently link ``(conversation_id, document_id)`` pairs in Postgres."""
        if not links:
            return
        values = [
            {
                "conversation_id": conv_id,
                "document_id": doc_id,
                "pinned_by_user_id": user_id,
            }
            for conv_id, doc_id in dict.fromkeys(links)
        ]
        stmt = pg_insert(ConversationDocument).values(values).on_conflict_do_nothing(
            index_elements=["conversation_id", "document_id"]
        )
        await self.db.execute(stmt)
        await self.db.flush()

    async def link_documents_to_folders(
        self, links: list[tuple[UUID, UUID]], user_id: UUID
    ) -> None:
        """Idempotently link ``(folder_id, document_id)`` pairs in Postgres."""
        if not links:
            return
        values = [
            {
                "folder_id": folder_id,
                "document_id": doc_id,
                "pinned_by_user_id": user_id,
            }
            for folder_id, doc_id in dict.fromkeys(links)
        ]
        stmt = pg_insert(FolderDocument).values(values).on_conflict_do_nothing(
            index_elements=["folder_id", "document_id"]
        )
        await self.db.execute(stmt)
        await self.db.flush()

    async def repoint_duplicate_document_links(
        self,
        *,
        duplicate_doc_id: UUID,
        existing_doc_id: UUID,
        user_id: UUID | None = None,
    ) -> None:
        """Move conversation/folder links from a deduplicated upload onto the indexed ``existing_doc_id``.

        Ensures re-uploading an identical file into a second conversation makes the
        already-indexed Qdrant chunks immediately searchable in the new conversation
        without duplicating vectors.
        """
        if duplicate_doc_id == existing_doc_id:
            return

        conv_rows = (
            await self.db.execute(
                select(
                    ConversationDocument.conversation_id,
                    ConversationDocument.pinned_by_user_id,
                ).where(ConversationDocument.document_id == duplicate_doc_id)
            )
        ).all()
        if conv_rows:
            conv_values = [
                {
                    "conversation_id": conv_id,
                    "document_id": existing_doc_id,
                    "pinned_by_user_id": pinned_by or user_id,
                }
                for conv_id, pinned_by in conv_rows
                if (pinned_by or user_id) is not None
            ]
            if conv_values:
                await self.db.execute(
                    pg_insert(ConversationDocument)
                    .values(conv_values)
                    .on_conflict_do_nothing(
                        index_elements=["conversation_id", "document_id"]
                    )
                )
            await self.db.execute(
                delete(ConversationDocument).where(
                    ConversationDocument.document_id == duplicate_doc_id
                )
            )

        folder_rows = (
            await self.db.execute(
                select(
                    FolderDocument.folder_id,
                    FolderDocument.pinned_by_user_id,
                ).where(FolderDocument.document_id == duplicate_doc_id)
            )
        ).all()
        if folder_rows:
            folder_values = [
                {
                    "folder_id": folder_id,
                    "document_id": existing_doc_id,
                    "pinned_by_user_id": pinned_by or user_id,
                }
                for folder_id, pinned_by in folder_rows
                if (pinned_by or user_id) is not None
            ]
            if folder_values:
                await self.db.execute(
                    pg_insert(FolderDocument)
                    .values(folder_values)
                    .on_conflict_do_nothing(
                        index_elements=["folder_id", "document_id"]
                    )
                )
            await self.db.execute(
                delete(FolderDocument).where(
                    FolderDocument.document_id == duplicate_doc_id
                )
            )

        ws_att_result = await self.db.execute(
            update(WorkspaceMessageAttachment)
            .where(WorkspaceMessageAttachment.ingestion_document_id == duplicate_doc_id)
            .values(ingestion_document_id=existing_doc_id)
        )
        ws_repointed = (ws_att_result.rowcount or 0) > 0

        if conv_rows or folder_rows or ws_repointed:
            await self.db.flush()

    async def get_documents_by_ids(
        self,
        document_ids: list[UUID],
        user_id: UUID,
    ) -> list[Document]:
        """Fetch user-owned Document rows for a batch of UUIDs."""
        if not document_ids:
            return []
        stmt = (
            select(Document)
            .where(Document.id.in_(document_ids))
            .where(Document.user_id == user_id)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
