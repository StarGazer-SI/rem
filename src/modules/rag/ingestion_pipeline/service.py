import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
from loguru import logger
from pathlib import Path
import re
import tempfile
from typing import AsyncIterator, Literal
import unicodedata
from uuid import UUID, uuid4

from fastapi import Depends, HTTPException
from PIL import Image
from sqlalchemy.exc import IntegrityError

from core.runtime_config import get_runtime_config
from core.settings import settings
from database.s3_service import S3StorageService
from modules.rag.chunkings.factory_chunker import FactoryChunker
from modules.rag.chunkings.schema import AssetMetadata, DocumentChunk, PDFTriage
from modules.rag.embeddings.dedup import DedupResult, Deduplication
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.embeddings.document_vector_store import DocumentVectorStore
from modules.rag.ingestion_pipeline.model import AssetType, IngestionStatus
from modules.rag.ingestion_pipeline.repository import IngestionRepository
from modules.rag.ingestion_pipeline.schema import (
    ChunkBreakdown,
    ConfirmUploadRequest,
    DocumentResponse,
    IngestedDocumentResponse,
    IngestionDocumentResult,
    IngestionResponse,
    UploadUrlRequest,
    UploadUrlResponse,
    is_image_mime_type,
)
from utils.maintain_cache_key import MaintainCacheKeyUtils
from modules.rag.ingestions.loader import FileLoader, LoadedFile

MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

_SAFE_S3_KEY_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_COLLAPSE_UNDERSCORES_RE = re.compile(r"_+")


def _sanitize_storage_filename(filename: str) -> str:
    """Produce a Supabase/S3-safe ASCII filename segment while preserving extension."""
    raw_name = Path(filename.replace("\\", "/")).name
    parsed = Path(raw_name)
    raw_suffix = parsed.suffix
    raw_stem = parsed.stem if raw_suffix else raw_name

    ascii_stem = (
        unicodedata.normalize("NFKD", raw_stem)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    clean_stem = _SAFE_S3_KEY_CHAR_RE.sub("_", ascii_stem)
    clean_stem = _COLLAPSE_UNDERSCORES_RE.sub("_", clean_stem).strip("._-")
    if not clean_stem:
        clean_stem = "file"

    ascii_suffix = (
        unicodedata.normalize("NFKD", raw_suffix.lstrip("."))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    clean_suffix = re.sub(r"[^A-Za-z0-9]+", "", ascii_suffix)
    clean_stem = clean_stem[:200].rstrip("._-") or "file"
    return f"{clean_stem}.{clean_suffix}" if clean_suffix else clean_stem

_chunker_singleton: FactoryChunker | None = None
_chunker_config_fingerprint: tuple[object, ...] | None = None


def _get_factory_chunker() -> FactoryChunker:
    """Lazily initialize FactoryChunker once, resetting only when rag.chunking config changes."""
    global _chunker_singleton, _chunker_config_fingerprint
    c_cfg = get_runtime_config().rag_chunking
    fingerprint = (
        c_cfg.pdf_max_tokens,
        c_cfg.pdf_merge_peers,
        c_cfg.pdf_image_scale,
        c_cfg.code_chunk_lines,
        c_cfg.code_chunk_lines_overlap,
        c_cfg.code_max_chars,
        c_cfg.tabular_max_tokens,
        c_cfg.tabular_small_table_row_limit,
    )
    if _chunker_singleton is None or _chunker_config_fingerprint != fingerprint:
        _chunker_singleton = FactoryChunker()
        _chunker_config_fingerprint = fingerprint
    return _chunker_singleton


class IngestionPipelineService:
    def __init__(
        self,
        ingestion_repo: IngestionRepository = Depends(),
    ):
        self.ingestion_repo = ingestion_repo
        self.db = ingestion_repo.db
        self.s3 = S3StorageService()
        self.dedup = Deduplication()
        self.loader = FileLoader()
        self._chunker: FactoryChunker | None = None
        self.embedder = DocumentEmbedder()


    @property
    def chunker(self) -> FactoryChunker:
        if self._chunker is None:
            self._chunker = _get_factory_chunker()
        return self._chunker

    def vector_store_for(self, collection_name: str) -> DocumentVectorStore:
        """Create a DocumentVectorStore bound to a specific (per-user) collection."""
        return DocumentVectorStore(vector_name="dense", collection_name=collection_name)


    # =============================================================================
    # BULK GENERATE UPLOAD SIGNED URLs
    # =============================================================================
    async def bulk_generate_upload_urls(
        self, uploads: list[UploadUrlRequest]
    ) -> list[UploadUrlResponse]:
        """
        Generate presigned upload URLs using S3 service.
        Skips database persistence until uploads are confirmed.
        """
        invalid_files: list[UploadUrlRequest] = []
        valid_files: list[UploadUrlRequest] = []

        for file in uploads:
            try:
                file.validate_content_type()
                file.content_type = file.content_type.lower().strip()
                valid_files.append(file)
            except ValueError:
                logger.warning("Invalid file content type found: {}", file.content_type)
                invalid_files.append(file)

        if not valid_files:
            raise HTTPException(
                status_code=422,
                detail="File types are invalid.",
            )

        results: list[UploadUrlResponse] = []

        for file in valid_files:
            logger.info("Generating signed upload URL for {}.", file.filename)
            time_series = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
            obj_key = self._generate_obj_key(filename=file.filename, time_series=time_series)
            file_type = Path(file.filename).suffix.lower().lstrip(".") or "unknown"
            source = f"s3://{settings.S3_BUCKET_NAME}/{obj_key}"
            upload_url = await self.s3.generate_upload_url(
                object_key=obj_key,
                content_type=file.content_type,
                expires_in=settings.EXPIRES_IN,
            )

            results.append(
                UploadUrlResponse(
                    source=source,
                    filename=file.filename,
                    file_type=file_type,
                    mime_type=file.content_type,
                    time_series=time_series,
                    storage_bucket=settings.S3_BUCKET_NAME,
                    storage_key=obj_key,
                    upload_url=upload_url,
                    expires_in=settings.EXPIRES_IN,
                )
            )

        return results


    # =============================================================================
    # BULK CONFIRM UPLOADED DOCUMENTS
    # =============================================================================
    async def bulk_confirm_uploads(
        self,
        uploads: list[ConfirmUploadRequest],
        user_id: UUID | None = None,
        conversation_id: UUID | None = None,
        folder_id: UUID | None = None,
    ) -> list[DocumentResponse]:
        """
        Confirm uploaded files in S3 and persist Document records in Postgres.
        1. Validate object existence and byte size via S3 HEAD.
        2. Verify ownership of any target ``conversation_id`` / ``folder_id``.
        3. Insert Document rows and auto-link them to the target conversation/folder
           atomically in one transaction (rollback on failure).
        """
        uploaded_files: list[dict] = []
        target_scopes: list[tuple[UUID | None, UUID | None]] = []
        for file in uploads:
            byte_size = await self.s3.get_file_byte_size(
                object_key=file.storage_key
            )

            max_bytes = get_runtime_config().features_toggles.max_file_size_bytes
            if byte_size is not None and 0 < byte_size <= max_bytes:
                logger.info("File confirmed in S3: {} ({} bytes)", file.storage_key, byte_size)
                is_image = is_image_mime_type(file.mime_type)
                doc_entry: dict = {
                    "source": file.source,
                    "filename": file.filename,
                    "file_type": file.file_type,
                    "mime_type": file.mime_type,
                    "file_size_bytes": byte_size,
                    "storage_key": file.storage_key,
                }
                if is_image:
                    doc_entry["status"] = IngestionStatus.COMPLETED
                uploaded_files.append(doc_entry)
                # Standalone chat images are sent directly to multimodal vision models
                # (no RAG chunking/indexing) and must not pollute RAG pinned_document_ids.
                target_scopes.append(
                    (None, None)
                    if is_image
                    else (
                        file.conversation_id or conversation_id,
                        file.folder_id or folder_id,
                    )
                )
            else:
                logger.info("Skipping file not found or invalid size: {}", file.storage_key)

        if not uploaded_files:
            raise HTTPException(
                status_code=422,
                detail="No valid uploaded files found in storage.",
            )

        distinct_conv_ids = list(
            dict.fromkeys(cid for cid, _ in target_scopes if cid is not None)
        )
        distinct_folder_ids = list(
            dict.fromkeys(fid for _, fid in target_scopes if fid is not None)
        )
        if (distinct_conv_ids or distinct_folder_ids) and user_id is None:
            raise HTTPException(
                status_code=401,
                detail="Authenticated user_id is required to scope uploads to a conversation or folder.",
            )

        if user_id is not None:
            for cid in distinct_conv_ids:
                if not await self.ingestion_repo.verify_conversation_ownership(
                    conversation_id=cid, user_id=user_id
                ):
                    raise HTTPException(
                        status_code=404,
                        detail=f"Conversation {cid} not found.",
                    )
            for fid in distinct_folder_ids:
                if not await self.ingestion_repo.verify_folder_ownership(
                    folder_id=fid, user_id=user_id
                ):
                    raise HTTPException(
                        status_code=404,
                        detail=f"Folder {fid} not found.",
                    )

        try:
            created_docs = await self.ingestion_repo.create_documents(
                uploaded_files, user_id=user_id
            )
            if user_id is not None:
                conv_links = [
                    (cid, doc.id)
                    for doc, (cid, _) in zip(created_docs, target_scopes)
                    if cid is not None
                ]
                folder_links = [
                    (fid, doc.id)
                    for doc, (_, fid) in zip(created_docs, target_scopes)
                    if fid is not None
                ]
                if conv_links:
                    await self.ingestion_repo.link_documents_to_conversations(
                        conv_links, user_id=user_id
                    )
                if folder_links:
                    await self.ingestion_repo.link_documents_to_folders(
                        folder_links, user_id=user_id
                    )
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            logger.warning("Duplicate storage_key during bulk confirm: {}", exc)
            raise HTTPException(
                status_code=409,
                detail="One or more uploaded files have already been confirmed.",
            ) from exc
        except Exception:
            await self.db.rollback()
            logger.exception("Failed to persist confirmed uploads.")
            raise

        return [DocumentResponse.model_validate(doc) for doc in created_docs]

    async def get_documents_status(
        self,
        *,
        document_ids: list[UUID],
        user_id: UUID,
    ) -> list[DocumentResponse]:
        """Return current ingestion status for a batch of user-owned documents."""
        deduped_ids = list(dict.fromkeys(document_ids))
        if not deduped_ids:
            return []
        docs = await self.ingestion_repo.get_documents_by_ids(
            document_ids=deduped_ids,
            user_id=user_id,
        )
        by_id = {doc.id: doc for doc in docs}
        return [
            DocumentResponse.model_validate(by_id[doc_id])
            for doc_id in deduped_ids
            if doc_id in by_id
        ]

    # =============================================================================
    # INGESTION WORKER (as background task)
    # =============================================================================
    async def run_ingestion_pipeline(
        self,
        documents: list[DocumentResponse],
        user_id: UUID | None = None,
        workspace_id: UUID | None = None,
    ) -> IngestionResponse:
        """
        Run ingestion pipeline as background tasks.
        Call Factory chunker to route the document to its correct chunker.
        Hash file content and call Deduplication pipeline to check file duplication against ingested documents.
        Call Embedding service to store chunks in vector store.
        Save changes in the Postgres.
        """
        collection_name = (
            settings.workspace_collection_name(workspace_id)
            if workspace_id is not None
            else settings.user_collection_name(user_id)
        )
        for doc in documents:
            if doc.user_id is not None and doc.user_id != user_id:
                raise ValueError(
                    f"Document {doc.id} belongs to user {doc.user_id}, "
                    f"cannot ingest into user {user_id}'s collection."
                )

        vector_store: DocumentVectorStore | None = None
        results: list[IngestionDocumentResult] = []
        succeeded = 0
        skipped_duplicates = 0
        failed = 0

        for doc in documents:
            content_hash = ""
            pdf_triage: PDFTriage | None = None
            chunking_strategy: str | None = None

            try:
                async with self._load_document(doc) as loaded_files:
                    for file in loaded_files:
                        file.source = doc.source
                        content_hash = file.content_hash
                        
                        # Compare content hash early against successfully ingested docs
                        existing_doc_id = await self.ingestion_repo.compare_hash_content(
                            content_hash=content_hash,
                            collection_name=collection_name,
                        )

                        if existing_doc_id is not None:
                            res = await self.duplicated(
                                doc=doc,
                                collection_name=collection_name,
                                content_hash=content_hash,
                                existing_document_id=str(existing_doc_id),
                                score=100.0,
                                match_type="exact",
                                user_id=user_id,
                            )
                            skipped_duplicates += 1
                            results.append(res)
                            continue
                        
                        # update document status early
                        logger.info("Document status update to CHUNKING")
                        await self._update_document_status(
                            id=doc.id,
                            status=IngestionStatus.CHUNKING,
                        )

                        if doc.file_type == "pdf":
                            pdf_triage = self.chunker.pdf_triage(file.local_path)
                        chunking_strategy = self._resolve_chunking_strategy(
                            doc.file_type, pdf_triage
                        )

                        # Call factory chunker to route the document to its correct chunker.
                        chunk_result = await asyncio.to_thread(
                            self.chunker.factory_chunker,
                            document_id=doc.id,
                            loaded=file,
                        )
                        chunks = chunk_result.chunks
                        chunks_with_image = chunk_result.image_assets
                        tabular_tables_meta = chunk_result.tabular_tables

                        # Tag every chunk with the owning user_id for vector-level scoping.
                        for chunk in chunks:
                            chunk.metadata.user_id = user_id

                        logger.info("Document status update to EMBEDDING")
                        await self._update_document_status(
                            id=doc.id,
                            status=IngestionStatus.EMBEDDING,
                        )

                        # Embed the document chunks
                        embedded_chunks = await self.embedder(chunks)

                        # Compare check near-duplicates within the user's own Qdrant collection
                        run_deduplication = await self.dedup.deduplicate(
                            source=file.source,
                            content_hash=file.content_hash,
                            embedded_chunks=embedded_chunks,
                            collection_name=collection_name,
                        )

                        if run_deduplication.is_duplicate:
                            res = await self.duplicated(
                                doc=doc,
                                existing_document_id=run_deduplication.existing_document_id,
                                score=run_deduplication.score,
                                match_type=run_deduplication.match_type,
                                is_duplicate=run_deduplication.is_duplicate,
                                collection_name=collection_name,
                                content_hash=content_hash,
                                chunking_strategy=chunking_strategy,
                                pdf_triage=pdf_triage,
                                user_id=user_id,
                            )
                            skipped_duplicates += 1
                            results.append(res)
                            continue

                        # Upload extracted image assets to S3 after dedup passes so duplicates
                        # never leave orphan assets, and inject asset_key before vector upsert.
                        chunk_assets: list[dict] = []
                        if chunks_with_image:
                            asset_keys_by_chunk_id, chunk_assets = (
                                await self._upload_image_assets(
                                    document_id=doc.id,
                                    image_pairs=chunks_with_image,
                                )
                            )
                            for emb in embedded_chunks:
                                asset_uri = asset_keys_by_chunk_id.get(emb.chunk.id)
                                if asset_uri is not None:
                                    if emb.chunk.asset_metadata is None:
                                        emb.chunk.asset_metadata = AssetMetadata(
                                            asset_id=str(emb.chunk.id),
                                            asset_key=asset_uri,
                                        )
                                    else:
                                        emb.chunk.asset_metadata.asset_key = asset_uri

                        tabular_table_records = [
                            {
                                "document_id": doc.id,
                                **meta.model_dump(),
                            }
                            for meta in tabular_tables_meta
                        ]

                        # save in vector storage (per-user collection)
                        logger.info("Document status update to INDEXING")
                        await self._update_document_status(
                            id=doc.id,
                            status=IngestionStatus.INDEXING,
                        )
                        if vector_store is None:
                            vector_store = self.vector_store_for(collection_name)
                        await vector_store.upsert(embedded_chunks)

                        # save in postgres
                        ingested = await self._save_ingested_document(
                            doc_id=doc.id,
                            user_id=user_id,
                            status=IngestionStatus.COMPLETED,
                            collection_name=collection_name,
                            content_hash=content_hash,
                            chunking_strategy=chunking_strategy,
                            pdf_triage=pdf_triage,
                            chunk_count=len(embedded_chunks),
                            ingested_at=datetime.now(timezone.utc),
                            chunk_assets=chunk_assets,
                            tabular_tables=tabular_table_records,
                        )

                        breakdown = ChunkBreakdown(
                            total=len(chunks),
                            text=sum(1 for c in chunks if c.type == "text"),
                            table=sum(1 for c in chunks if c.type == "table"),
                            image=sum(1 for c in chunks if c.type == "image"),
                            code=sum(1 for c in chunks if c.type == "code"),
                            embedded=len(embedded_chunks),
                        )
                        succeeded += 1
                        await MaintainCacheKeyUtils().invalidate_attachment_preview_cache(doc.id)
                        await MaintainCacheKeyUtils().invalidate_document_manifest_cache(doc.id)
                        results.append(
                            IngestionDocumentResult(
                                document=doc.model_copy(
                                    update={"status": IngestionStatus.COMPLETED}
                                ),
                                ingested_document=IngestedDocumentResponse.model_validate(
                                    ingested
                                ),
                                dedup=run_deduplication,
                                chunks=breakdown,
                            )
                        )

            except Exception as exc:
                logger.exception("Ingestion failed for document {} ({})", doc.id, doc.filename)
                failed += 1
                ingested_resp: IngestedDocumentResponse | None = None
                try:
                    if content_hash:
                        ingested = await self._save_ingested_document(
                            doc_id=doc.id,
                            user_id=user_id,
                            status=IngestionStatus.FAILED,
                            collection_name=collection_name,
                            content_hash=content_hash,
                            chunking_strategy=chunking_strategy,
                            pdf_triage=pdf_triage,
                            error_message=str(exc),
                        )
                        ingested_resp = IngestedDocumentResponse.model_validate(ingested)
                    else:
                        await self._update_document_status(
                            id=doc.id,
                            status=IngestionStatus.FAILED,
                        )
                except Exception:
                    logger.exception("Failed to record FAILED status for document {}", doc.id)

                results.append(
                    IngestionDocumentResult(
                        document=doc.model_copy(update={"status": IngestionStatus.FAILED}),
                        ingested_document=ingested_resp,
                        dedup=DedupResult(is_duplicate=False, content_hash=content_hash or None),
                    )
                )
                await MaintainCacheKeyUtils().invalidate_attachment_preview_cache(doc.id)
                await MaintainCacheKeyUtils().invalidate_document_manifest_cache(doc.id)

        return IngestionResponse(
            collection_name=collection_name,
            total_files=len(documents),
            succeeded=succeeded,
            skipped_duplicates=skipped_duplicates,
            failed=failed,
            results=results,
        )


    # =============================================================================
    # HELPER METHODS
    # =============================================================================
    async def duplicated(
        self,
        doc: DocumentResponse,
        collection_name: str,
        content_hash: str,
        existing_document_id: str | None = None,
        score: float = 0.0,
        match_type: Literal["none", "exact", "near"] = "near",
        is_duplicate: bool = True,
        chunking_strategy: str | None = None,
        pdf_triage: PDFTriage | None = None,
        user_id: UUID | None = None,
    ) -> IngestionDocumentResult:
        logger.warning(
            "Duplicate found. Skipping the vector upsert for: {}",
            doc.filename,
        )
        reason = (
            f"Duplicate ({match_type}, "
            f"{score}%) of {existing_document_id}"
        )
        parsed_existing_id: UUID | None = None
        if existing_document_id:
            try:
                parsed_existing_id = UUID(str(existing_document_id))
            except (ValueError, AttributeError):
                parsed_existing_id = None

        ingested = await self._save_ingested_document(
            doc_id=doc.id,
            user_id=user_id,
            status=IngestionStatus.FAILED,
            collection_name=collection_name,
            content_hash=content_hash,
            chunking_strategy=chunking_strategy,
            pdf_triage=pdf_triage,
            chunk_count=0,
            error_message=reason,
            repoint_to_existing_doc_id=parsed_existing_id,
        )
        await MaintainCacheKeyUtils().invalidate_attachment_preview_cache(doc.id)
        await MaintainCacheKeyUtils().invalidate_document_manifest_cache(doc.id)

        dedup = DedupResult(
            is_duplicate=is_duplicate,
            match_type=match_type,
            score=score,
            content_hash=content_hash,
            existing_document_id=existing_document_id,
        )

        return IngestionDocumentResult(
            document=doc.model_copy(
                update={"status": IngestionStatus.FAILED}
            ),
            ingested_document=IngestedDocumentResponse.model_validate(
                ingested
            ),
            dedup=dedup,
        )
    
    
    def _resolve_doc_suffix(self, doc: DocumentResponse) -> str:
        for candidate in (doc.filename, doc.storage_key):
            if candidate:
                suffix = Path(candidate).suffix
                if suffix:
                    return suffix
        if doc.file_type and doc.file_type.lower() != "unknown":
            return f".{doc.file_type.lstrip('.')}"
        return self.loader._resolve_suffix(doc.source, doc.mime_type)

    @asynccontextmanager
    async def _load_document(
        self, doc: DocumentResponse
    ) -> AsyncIterator[list[LoadedFile]]:
        """Stream stored S3 objects directly to a temp file, or delegate non-S3 sources to FileLoader."""
        if doc.storage_key:
            suffix = self._resolve_doc_suffix(doc)
            temp_dir = self.loader.temp_dir
            if temp_dir is not None:
                temp_dir.mkdir(parents=True, exist_ok=True)
            temp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix,
                    dir=temp_dir,
                ) as tmp:
                    temp_path = Path(tmp.name)

                content_hash, _ = await self.s3.download_to_file(
                    object_key=doc.storage_key,
                    destination=temp_path,
                )
                yield [
                    LoadedFile(
                        local_path=temp_path,
                        source=doc.source,
                        content_hash=content_hash,
                        is_temp=True,
                    )
                ]
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            return

        with self.loader.load(doc.source) as loaded_files:
            yield loaded_files

    def _generate_obj_key(self, filename: str, time_series: str) -> str:
        safe_name = _sanitize_storage_filename(filename)
        return f"rag/document/{time_series}/{safe_name}"


    def _generate_asset_obj_key(self, document_id: UUID, asset_id: str) -> str:
        return f"rag/assets/{document_id}/{asset_id}.png"


    def _encode_image_png(self, img: Image.Image) -> bytes:
        buf = BytesIO()
        to_save = img.convert("RGB") if img.mode == "CMYK" else img
        to_save.save(buf, format="PNG")
        return buf.getvalue()


    async def _upload_image_assets(
        self,
        document_id: UUID,
        image_pairs: list[tuple[DocumentChunk, Image.Image]],
        max_concurrency: int = 5,
    ) -> tuple[dict[UUID, str], list[dict]]:
        """Upload extracted chunk images to S3, update chunk asset_key, and build ChunkAsset rows."""
        sem = asyncio.Semaphore(max_concurrency)

        async def _upload_one(
            img_chunk: DocumentChunk, pil_img: Image.Image
        ) -> tuple[UUID, str, dict]:
            asset_id = (
                img_chunk.asset_metadata.asset_id
                if img_chunk.asset_metadata is not None
                else str(img_chunk.id)
            )
            storage_key = self._generate_asset_obj_key(
                document_id=document_id,
                asset_id=asset_id,
            )
            png_bytes = await asyncio.to_thread(self._encode_image_png, pil_img)

            async with sem:
                asset_uri = await self.s3.upload_bytes(
                    object_key=storage_key,
                    data=png_bytes,
                    content_type="image/png",
                )

            if img_chunk.asset_metadata is None:
                img_chunk.asset_metadata = AssetMetadata(
                    asset_id=asset_id,
                    asset_key=asset_uri,
                )
            else:
                img_chunk.asset_metadata.asset_key = asset_uri

            width, height = pil_img.size
            asset_record = {
                "document_id": document_id,
                "chunk_id": img_chunk.id,
                "asset_id": asset_id,
                "asset_type": AssetType.IMAGE,
                "storage_bucket": settings.S3_BUCKET_NAME,
                "storage_key": storage_key,
                "mime_type": "image/png",
                "file_size_bytes": len(png_bytes),
                "width": width,
                "height": height,
                "page": img_chunk.metadata.page,
                "bbox": img_chunk.asset_metadata.bbox,
                "vlm_description": img_chunk.content,
                "vlm_model": get_runtime_config().models_active.main_llm_model,
            }
            return img_chunk.id, asset_uri, asset_record

        uploaded = await asyncio.gather(
            *(_upload_one(chunk, img) for chunk, img in image_pairs)
        )
        asset_keys_by_chunk_id = {chunk_id: uri for chunk_id, uri, _ in uploaded}
        asset_records = [record for _, _, record in uploaded]
        return asset_keys_by_chunk_id, asset_records


    def _resolve_chunking_strategy(
        self, file_type: str, pdf_triage: PDFTriage | None
    ) -> str:
        if file_type == "pdf" and pdf_triage is not None:
            return pdf_triage.value
        return file_type


    async def _update_document_status(self, id: UUID, status: IngestionStatus) -> None:
        try:
            updated = await self.ingestion_repo.update_document_status(
                id=id,
                new_status=status,
            )
            await self.db.commit()
            if not updated:
                logger.warning("Document status unchanged or record not found: {}", id)
        except Exception:
            await self.db.rollback()
            logger.exception("Failed to update document status for {}.", id)
            raise


    async def _save_ingested_document(
        self,
        *,
        doc_id: UUID,
        user_id: UUID | None = None,
        status: IngestionStatus,
        collection_name: str,
        content_hash: str,
        chunking_strategy: str | None = None,
        pdf_triage: PDFTriage | None = None,
        chunk_count: int | None = None,
        error_message: str | None = None,
        ingested_at: datetime | None = None,
        chunk_assets: list[dict] | None = None,
        tabular_tables: list[dict] | None = None,
        repoint_to_existing_doc_id: UUID | None = None,
    ):
        try:
            ingested = await self.ingestion_repo.create_ingested_document(
                {
                    "document_id": doc_id,
                    "collection_name": collection_name,
                    "content_hash": content_hash,
                    "chunking_strategy": chunking_strategy,
                    "pdf_triage": pdf_triage,
                    "embedding_model": self.embedder.model_name,
                    "chunk_count": chunk_count,
                    "error_message": error_message,
                    "ingested_at": ingested_at,
                },
                user_id=user_id,
            )
            if chunk_assets:
                await self.ingestion_repo.create_chunk_assets(
                    chunk_assets, user_id=user_id
                )
            if tabular_tables:
                await self.ingestion_repo.create_tabular_tables(
                    tabular_tables, user_id=user_id
                )
            if repoint_to_existing_doc_id is not None:
                await self.ingestion_repo.repoint_duplicate_document_links(
                    duplicate_doc_id=doc_id,
                    existing_doc_id=repoint_to_existing_doc_id,
                    user_id=user_id,
                )
            await self.ingestion_repo.update_document_status(id=doc_id, new_status=status)
            await self.db.commit()
            return ingested
        except Exception:
            await self.db.rollback()
            logger.exception("Failed to persist ingested document record for {}.", doc_id)
            raise
