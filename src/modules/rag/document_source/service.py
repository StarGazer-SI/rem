import asyncio
from typing import Any
from uuid import UUID

from fastapi import Depends
from loguru import logger
from qdrant_client import AsyncQdrantClient

from clients.qdrant_client import qdrant_client
from core.settings import settings
from database.s3_service import S3StorageService
from exceptions.app_exception import NotFoundException
from modules.mcp_server.resources.document_retrieval.repository import (
    DocumentRetrievalRepository,
)
from modules.personal_chat.agent.attachment_loader import (
    _extract_csv_sync,
    _extract_excel_sync,
)
from modules.rag.document_source.repository import DocumentSourceRepository
from modules.rag.document_source.schema import (
    DocumentSourceViewResponse,
    SourceAssetPreview,
    SourceChunkItem,
    SourceTabularPreview,
    build_highlight_snippet,
    locate_text_highlight,
)
from modules.rag.retriever.schema import RetrievedChunk
from utils.schema_response import SchemaResponseDetails

_MAX_INLINE_TEXT_BYTES = 512 * 1024  # 512 KB cap for returning full text directly to modal
_TEXT_EXTENSIONS = frozenset(
    {
        "txt",
        "text",
        "log",
        "md",
        "markdown",
        "py",
        "js",
        "ts",
        "tsx",
        "jsx",
        "java",
        "go",
        "rs",
        "sql",
        "sh",
        "bash",
        "json",
        "yaml",
        "yml",
        "toml",
        "xml",
        "html",
        "css",
    }
)
_TABULAR_EXTENSIONS = frozenset({"csv", "tsv", "xlsx", "xlsm", "xls"})


def get_optional_s3_service() -> S3StorageService | None:
    if not settings.ENABLE_S3:
        return None
    return S3StorageService()


def get_optional_qdrant_client() -> AsyncQdrantClient | None:
    if not settings.ENABLE_QDRANT:
        return None
    return qdrant_client()


def _retrieved_to_source_chunk(chunk: RetrievedChunk) -> SourceChunkItem:
    bbox = (
        list(chunk.asset_metadata.bbox)
        if (chunk.asset_metadata is not None and chunk.asset_metadata.bbox)
        else None
    )
    return SourceChunkItem(
        chunk_id=chunk.chunk_id,
        chunk_type=chunk.chunk_type,
        page_number=chunk.page,
        section_path=chunk.path,
        content=(chunk.content or chunk.embed_text or "").strip(),
        bbox=bbox,
    )


def _is_text_document(file_type: str | None, mime_type: str | None) -> bool:
    ext = (file_type or "").lower().lstrip(".")
    mime = (mime_type or "").lower().strip()
    if ext in _TEXT_EXTENSIONS:
        return True
    if ext in _TABULAR_EXTENSIONS:
        return False
    return mime.startswith("text/") and mime not in {"text/csv", "text/tab-separated-values"}


def _is_tabular_document(file_type: str | None, mime_type: str | None) -> bool:
    ext = (file_type or "").lower().lstrip(".")
    mime = (mime_type or "").lower().strip()
    return (
        ext in _TABULAR_EXTENSIONS
        or mime in {"text/csv", "application/csv", "text/tab-separated-values"}
        or "spreadsheetml" in mime
        or "ms-excel" in mime
    )


class DocumentSourceService:
    """Reusable Document Source Modal service (Phase 1 personal chat & Phase 2+ shared channels).

    Resolves:
    - Tenant-verified presigned S3 URL to render the original document (`documentUrl`).
    - Exact cited Qdrant chunk (`targetChunk`) + adjacent neighbors (`prevChunk`, `nextChunk`).
    - Exact character/line highlight offsets for text/markdown/code files (`documentText` + `textHighlight`).
    - Tabular schema + preview rows for spreadsheets/CSVs (`tabularPreview`).
    - Extracted image/chart asset preview (`assetPreview`) with presigned URL & `bbox`.
    """

    def __init__(
        self,
        repo: DocumentSourceRepository = Depends(),
        s3_service: S3StorageService | None = Depends(get_optional_s3_service),
        qdrant: AsyncQdrantClient | None = Depends(get_optional_qdrant_client),
    ) -> None:
        self.repo = repo
        self.s3_service = s3_service
        self.qdrant = qdrant

    async def _fetch_target_and_neighbors(
        self,
        *,
        user_id: UUID,
        document_id: UUID,
        chunk_id: UUID,
        include_neighbors: bool,
        workspace_id: UUID | None = None,
    ) -> tuple[SourceChunkItem | None, SourceChunkItem | None, SourceChunkItem | None]:
        if self.qdrant is None:
            return None, None, None

        workspace_coll = (
            settings.workspace_collection_name(workspace_id)
            if workspace_id is not None
            else None
        )
        collections_to_try: list[str] = []
        if workspace_coll is not None:
            collections_to_try.append(workspace_coll)
        collections_to_try.append(settings.user_collection_name(user_id))

        targets: list[RetrievedChunk] = []
        collection_name = collections_to_try[0]
        retrieval_repo = DocumentRetrievalRepository(
            qdrant=self.qdrant,
            collection_name=collection_name,
        )
        for cand_coll in collections_to_try:
            collection_name = cand_coll
            retrieval_repo = DocumentRetrievalRepository(
                qdrant=self.qdrant,
                collection_name=collection_name,
            )
            qdrant_uid = None if cand_coll == workspace_coll else user_id
            try:
                targets = await retrieval_repo.get_qdrant_chunks_by_ids(
                    chunk_ids=[chunk_id],
                    user_id=qdrant_uid,
                    collection_name=collection_name,
                )
                if targets:
                    break
            except Exception as exc:
                logger.warning(
                    "Qdrant target chunk lookup failed for doc={} chunk={} coll={} ({}: {}).",
                    document_id,
                    chunk_id,
                    collection_name,
                    type(exc).__name__,
                    exc,
                )

        if not targets:
            return None, None, None
        target = targets[0]
        # Defense-in-depth: ensure the Qdrant chunk truly belongs to the requested document
        if target.document_id is not None and target.document_id != document_id:
            return None, None, None

        target_item = _retrieved_to_source_chunk(target)
        prev_item: SourceChunkItem | None = None
        next_item: SourceChunkItem | None = None

        if include_neighbors:
            neighbor_ids = [nid for nid in (target.prev_id, target.next_id) if nid is not None]
            if neighbor_ids:
                try:
                    neighbors = await retrieval_repo.get_qdrant_chunks_by_ids(
                        chunk_ids=neighbor_ids,
                        user_id=None if collection_name == workspace_coll else user_id,
                        collection_name=collection_name,
                    )
                    by_id = {
                        n.chunk_id: n
                        for n in neighbors
                        if n.document_id is None or n.document_id == document_id
                    }
                    if target.prev_id and target.prev_id in by_id:
                        prev_item = _retrieved_to_source_chunk(by_id[target.prev_id])
                    if target.next_id and target.next_id in by_id:
                        next_item = _retrieved_to_source_chunk(by_id[target.next_id])
                except Exception as exc:
                    logger.warning(
                        "Qdrant neighbor chunk lookup failed for chunk={} ({}: {}).",
                        chunk_id,
                        type(exc).__name__,
                        exc,
                    )

        return target_item, prev_item, next_item

    async def get_source_view(
        self,
        *,
        user_id: UUID,
        document_id: UUID,
        chunk_id: UUID | None = None,
        page: int | None = None,
        chunk_asset_id: UUID | None = None,
        tabular_table_id: UUID | None = None,
        include_neighbors: bool = True,
        include_document_text: bool = True,
    ) -> DocumentSourceViewResponse:
        doc = await self.repo.get_accessible_document(
            document_id=document_id,
            user_id=user_id,
        )
        if doc is None:
            raise NotFoundException(
                message="Document not found.",
                error_code="DOCUMENT_NOT_FOUND",
            )

        effective_owner_id = doc.user_id or user_id
        doc_workspace_id: UUID | None = None
        if hasattr(self.repo, "get_document_workspace_id"):
            try:
                doc_workspace_id = await self.repo.get_document_workspace_id(document_id)
            except Exception:
                doc_workspace_id = None

        # 1. Presigned URL for original file rendering (PDF.js / image / download)
        document_url: str | None = None
        if self.s3_service is not None and doc.storage_key:
            try:
                document_url = await self.s3_service.generate_download_url(
                    object_key=doc.storage_key,
                    expires_in=settings.EXPIRES_IN,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to sign document_url for doc={} ({}: {}).",
                    document_id,
                    type(exc).__name__,
                    exc,
                )

        # 2. Target chunk + prev/next neighbors from Qdrant
        target_chunk: SourceChunkItem | None = None
        prev_chunk: SourceChunkItem | None = None
        next_chunk: SourceChunkItem | None = None
        if chunk_id is not None:
            target_chunk, prev_chunk, next_chunk = await self._fetch_target_and_neighbors(
                user_id=effective_owner_id,
                document_id=document_id,
                chunk_id=chunk_id,
                include_neighbors=include_neighbors,
                workspace_id=doc_workspace_id,
            )

        resolved_page = (
            target_chunk.page_number
            if (target_chunk is not None and target_chunk.page_number is not None)
            else page
        )
        resolved_section = target_chunk.section_path if target_chunk is not None else None
        highlight_text = build_highlight_snippet(
            target_chunk.content if target_chunk is not None else None
        )

        # 3. For text/markdown/code files (<= 512 KB): load actual file text + exact highlight offsets
        document_text: str | None = None
        text_highlight = None
        if (
            include_document_text
            and self.s3_service is not None
            and doc.storage_key
            and _is_text_document(doc.file_type, doc.mime_type)
            and (doc.file_size_bytes is None or doc.file_size_bytes <= _MAX_INLINE_TEXT_BYTES)
        ):
            try:
                raw_bytes, _ = await self.s3_service.download_bytes(doc.storage_key)
                if raw_bytes and len(raw_bytes) <= _MAX_INLINE_TEXT_BYTES:
                    document_text = raw_bytes.decode("utf-8", errors="replace")
                    if target_chunk is not None and target_chunk.content:
                        text_highlight = locate_text_highlight(
                            document_text,
                            target_chunk.content,
                        )
            except Exception as exc:
                logger.warning(
                    "Failed to download text document for source-view doc={} ({}: {}).",
                    document_id,
                    type(exc).__name__,
                    exc,
                )

        # 4. Tabular metadata + fast preview rows (for CSV/Excel sources)
        tabular_preview: SourceTabularPreview | None = None
        is_tabular = (
            tabular_table_id is not None
            or (target_chunk is not None and target_chunk.chunk_type == "table")
            or _is_tabular_document(doc.file_type, doc.mime_type)
        )
        if is_tabular:
            tbl = await self.repo.get_tabular_table(
                document_id=document_id,
                user_id=effective_owner_id,
                tabular_table_id=tabular_table_id,
                chunk_id=chunk_id,
            )
            if tbl is not None:
                preview_md: str | None = None
                if (
                    self.s3_service is not None
                    and doc.storage_key
                    and _is_tabular_document(doc.file_type, doc.mime_type)
                    and (doc.file_size_bytes is None or doc.file_size_bytes <= 5 * 1024 * 1024)
                ):
                    try:
                        raw_bytes, _ = await self.s3_service.download_bytes(doc.storage_key)
                        if raw_bytes:
                            ext = (doc.file_type or "").lower().lstrip(".")
                            if ext in {"csv", "tsv"}:
                                parsed = await asyncio.to_thread(
                                    _extract_csv_sync,
                                    raw_bytes,
                                    "\t" if ext == "tsv" else ",",
                                    2500,
                                )
                            else:
                                parsed = await asyncio.to_thread(
                                    _extract_excel_sync,
                                    raw_bytes,
                                    2500,
                                )
                            preview_md = str(parsed.get("content_text") or "").strip() or None
                    except Exception as exc:
                        logger.warning(
                            "Failed to build tabular source preview for doc={} ({}: {}).",
                            document_id,
                            type(exc).__name__,
                            exc,
                        )
                tabular_preview = SourceTabularPreview(
                    tabular_table_id=tbl.id,
                    sheet_name=tbl.sheet_name,
                    table_title=tbl.table_title,
                    duckdb_table_name=tbl.duckdb_table_name,
                    row_count=tbl.row_count,
                    column_count=tbl.column_count,
                    columns_schema=list(tbl.columns_schema or []),
                    preview_markdown=preview_md,
                )

        # 5. Extracted visual asset preview (image/chart/scanned table)
        asset_preview: SourceAssetPreview | None = None
        if (
            chunk_asset_id is not None
            or (target_chunk is not None and target_chunk.chunk_type == "image")
            or chunk_id is not None
        ):
            asset = await self.repo.get_chunk_asset(
                document_id=document_id,
                user_id=effective_owner_id,
                chunk_asset_id=chunk_asset_id,
                chunk_id=chunk_id,
            )
            if asset is not None:
                asset_url: str | None = None
                if self.s3_service is not None and asset.storage_key:
                    try:
                        asset_url = await self.s3_service.generate_download_url(
                            object_key=asset.storage_key,
                            expires_in=settings.EXPIRES_IN,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Failed to sign asset preview URL for asset={} ({}: {}).",
                            asset.id,
                            type(exc).__name__,
                            exc,
                        )
                if resolved_page is None and asset.page is not None:
                    resolved_page = asset.page
                asset_preview = SourceAssetPreview(
                    chunk_asset_id=asset.id,
                    asset_type=asset.asset_type,
                    mime_type=asset.mime_type,
                    page_number=asset.page,
                    width=asset.width,
                    height=asset.height,
                    bbox=list(asset.bbox) if asset.bbox else None,
                    vlm_description=asset.vlm_description,
                    image_url=asset_url,
                )

        return DocumentSourceViewResponse(
            document_id=doc.id,
            filename=doc.filename,
            file_type=doc.file_type,
            mime_type=doc.mime_type,
            file_size_bytes=doc.file_size_bytes,
            status=doc.status,
            created_at=doc.created_at,
            document_url=document_url,
            page_number=resolved_page,
            section_path=resolved_section,
            highlight_text=highlight_text,
            target_chunk=target_chunk,
            prev_chunk=prev_chunk,
            next_chunk=next_chunk,
            document_text=document_text,
            text_highlight=text_highlight,
            tabular_preview=tabular_preview,
            asset_preview=asset_preview,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document source view retrieved successfully.",
                count=1,
            ),
        )
