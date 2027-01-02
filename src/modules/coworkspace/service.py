import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
import difflib
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from fastapi import Depends
from fastapi.params import Depends as DependsParam
from loguru import logger
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError, NoInspectionAvailable

from core.settings import settings
from database.s3_service import S3StorageService
from exceptions.app_exception import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from modules.coworkspace.assets import (
    COWORK_ASSET_SCHEME,
    download_content_asset_bytes,
    hydrate_content_assets,
)
from modules.coworkspace.coauthor_agent import CoAuthorAgent, CoAuthorRunInput
from modules.coworkspace.exporter import (
    ExportFormat,
    WorkspaceDocumentExporter,
    build_export_filename,
)
from modules.coworkspace.importer import import_office_file_to_markdown
from modules.coworkspace.latex import normalize_latex_markdown
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    DocumentRevision,
    WorkspaceDocStatus,
    WorkspaceDocType,
    WorkspaceDocument,
)
from modules.coworkspace.realtime import cowork_realtime_hub
from modules.coworkspace.repository import CoWorkspaceRepository
from modules.coworkspace.schema import (
    AutoSaveDraftRequest,
    AutoSaveDraftResponse,
    ClearCoAuthorHistoryResponse,
    CoAuthorHistoryResponse,
    CoAuthorMessageItem,
    CoAuthorRequest,
    CoAuthorTurnResponse,
    CreateDocumentRevisionRequest,
    CreateWorkspaceDocumentRequest,
    DeleteWorkspaceDocumentResponse,
    DocumentDiffResponse,
    DocumentRevisionDetailResponse,
    DocumentRevisionListResponse,
    DocumentRevisionResponse,
    PublishToRAGResponse,
    RollbackDocumentRequest,
    UpdateWorkspaceDocumentRequest,
    UploadCoWorkspaceImageResponse,
    WorkspaceDocumentDetailResponse,
    WorkspaceDocumentListResponse,
    WorkspaceDocumentSummaryResponse,
)
from modules.rag.ingestion_pipeline.model import IngestionStatus
from modules.rag.ingestion_pipeline.schema import (
    ALLOWED_IMAGE_MIME_TYPES,
    ConfirmUploadRequest,
)
from utils.schema_response import SchemaResponseDetails

MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _safe_rel(obj: Any, attr: str, default: Any = None) -> Any:
    try:
        state = sa_inspect(obj)
        if attr in state.unloaded:
            return default
    except NoInspectionAvailable:
        pass
    return getattr(obj, attr, default)


def _compute_line_diff_counts(old_text: str, new_text: str) -> tuple[int, int]:
    diff_lines = list(
        difflib.unified_diff(
            (old_text or "").splitlines(keepends=True),
            (new_text or "").splitlines(keepends=True),
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    return added, removed


def _revision_to_response(
    rev: DocumentRevision,
    *,
    hydrated_content_text: str | None = None,
    resolved_assets: dict[str, str] | None = None,
) -> DocumentRevisionResponse:
    return DocumentRevisionResponse(
        id=rev.id,
        document_id=rev.document_id,
        version_number=rev.version_number,
        author_type=rev.author_type,
        author_user_id=rev.author_user_id,
        source_message_id=rev.source_message_id,
        change_summary=rev.change_summary,
        content_text=rev.content_text,
        hydrated_content_text=(
            hydrated_content_text
            if hydrated_content_text is not None
            else rev.content_text
        ),
        resolved_assets=dict(resolved_assets or {}),
        content_hash=rev.content_hash,
        created_at=rev.created_at,
    )


def _doc_to_summary(doc: WorkspaceDocument) -> WorkspaceDocumentSummaryResponse:
    return WorkspaceDocumentSummaryResponse(
        id=doc.id,
        owner_user_id=doc.owner_user_id,
        conversation_id=doc.conversation_id,
        published_ingestion_document_id=doc.published_ingestion_document_id,
        title=doc.title,
        doc_type=doc.doc_type,
        content_format=doc.content_format,
        status=doc.status,
        visibility=doc.visibility,
        current_version=doc.current_version,
        current_revision_id=doc.current_revision_id,
        is_locked=doc.locked_by_run_id is not None,
        locked_by_run_id=doc.locked_by_run_id,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def get_workspace_document_exporter() -> WorkspaceDocumentExporter:
    return WorkspaceDocumentExporter()


def get_s3_storage_service() -> S3StorageService | None:
    if not settings.ENABLE_S3:
        return None
    return S3StorageService()


def get_coauthor_agent() -> CoAuthorAgent:
    return CoAuthorAgent()


def _optional_coauthor_agent() -> CoAuthorAgent | None:
    return None


class CoWorkspaceService:
    """Unified standalone CoWorkspace service: strict conversation scoping, WYSIWYG hydration,
    image uploads, chart generation, DOCX/PDF import/export, RAG publish & CoAuthor collaboration.
    """

    def __init__(
        self,
        repo: CoWorkspaceRepository = Depends(),
        exporter: WorkspaceDocumentExporter = Depends(get_workspace_document_exporter),
        s3_service: S3StorageService | None = Depends(get_s3_storage_service),
        coauthor_agent: CoAuthorAgent | None = Depends(_optional_coauthor_agent),
    ) -> None:
        self.repo = repo
        self.exporter = (
            WorkspaceDocumentExporter()
            if isinstance(exporter, DependsParam)
            else exporter
        )
        self.s3_service = (
            get_s3_storage_service()
            if isinstance(s3_service, DependsParam)
            else s3_service
        )
        self._coauthor_agent = (
            None if isinstance(coauthor_agent, DependsParam) else coauthor_agent
        )

    def _get_coauthor_agent(self) -> CoAuthorAgent:
        if self._coauthor_agent is None:
            self._coauthor_agent = CoAuthorAgent()
        return self._coauthor_agent

    @staticmethod
    def _assert_not_locked(doc: WorkspaceDocument) -> None:
        if doc.locked_by_run_id is not None:
            raise ConflictException(
                message="Document is currently locked by an active AI agent run. Please wait until the edit completes.",
                error_code="DOCUMENT_LOCKED_BY_AGENT",
            )

    async def _require_owned_doc(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        include_current_revision: bool = True,
    ) -> WorkspaceDocument:
        doc = await self.repo.get_document_by_id(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=include_current_revision,
        )
        if doc is None:
            raise NotFoundException(
                message="Workspace document not found.",
                error_code="WORKSPACE_DOCUMENT_NOT_FOUND",
            )
        return doc

    async def _require_owned_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> Any:
        conv = await self.repo.get_owned_conversation(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Referenced conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )
        return conv

    async def _hydrate_revision(
        self,
        *,
        owner_user_id: UUID,
        rev: DocumentRevision,
    ) -> DocumentRevisionResponse:
        hydrated_text, resolved_assets = await hydrate_content_assets(
            content_text=rev.content_text,
            owner_user_id=owner_user_id,
            repo=self.repo,
            s3_service=self.s3_service,
        )
        return _revision_to_response(
            rev,
            hydrated_content_text=hydrated_text,
            resolved_assets=resolved_assets,
        )

    # ------------------------------------------------------------------
    # Conversation-Scoped Document CRUD
    # ------------------------------------------------------------------

    async def create_document(
        self,
        *,
        owner_user_id: UUID,
        payload: CreateWorkspaceDocumentRequest,
        author_type: DocAuthorType = DocAuthorType.USER,
    ) -> WorkspaceDocumentDetailResponse:
        await self._require_owned_conversation(
            owner_user_id=owner_user_id,
            conversation_id=payload.conversation_id,
        )

        initial_text = normalize_latex_markdown(payload.initial_content or "")
        content_hash = _sha256_text(initial_text)
        try:
            doc = await self.repo.create_document(
                owner_user_id=owner_user_id,
                conversation_id=payload.conversation_id,
                title=payload.title,
                doc_type=payload.doc_type,
                content_format=payload.content_format,
            )
            rev = await self.repo.create_revision(
                document=doc,
                version_number=1,
                author_type=author_type,
                author_user_id=(
                    owner_user_id if author_type == DocAuthorType.USER else None
                ),
                source_message_id=None,
                change_summary=payload.change_summary or "Initial version",
                content_text=initial_text,
                content_hash=content_hash,
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        hydrated_rev = await self._hydrate_revision(owner_user_id=owner_user_id, rev=rev)
        return WorkspaceDocumentDetailResponse(
            document=_doc_to_summary(doc),
            current_revision=hydrated_rev,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document created successfully.",
                count=1,
            ),
        )

    async def list_documents(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID | None = None,
        status: WorkspaceDocStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> WorkspaceDocumentListResponse:
        rows = await self.repo.list_documents(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            status=status,
            limit=limit,
            offset=offset,
        )
        items = [_doc_to_summary(r) for r in rows]
        return WorkspaceDocumentListResponse(
            documents=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace documents retrieved successfully.",
                count=len(items),
            ),
        )

    async def _sync_pending_live_draft(
        self,
        *,
        owner_user_id: UUID,
        doc: WorkspaceDocument,
        curr_rev: DocumentRevision | None,
    ) -> tuple[WorkspaceDocument, DocumentRevision | None]:
        """Flush any dirty real-time live draft to Postgres for read-your-own-writes."""
        live = await cowork_realtime_hub.get_live_draft(
            doc.id,
            owner_user_id=owner_user_id,
        )
        if live is None or not live.dirty:
            return doc, curr_rev

        snapshot_ms = live.updated_at_ms
        try:
            saved = await self.autosave_draft(
                owner_user_id=owner_user_id,
                document_id=doc.id,
                payload=AutoSaveDraftRequest(
                    content_text=live.content_text,
                    title=live.title,
                    base_version=live.base_version,
                    client_seq=live.client_seq,
                ),
                exclude_ws_client_id=live.client_id,
                from_live_flush=True,
            )
            await cowork_realtime_hub.clear_live_draft(
                doc.id,
                expected_max_updated_at_ms=snapshot_ms,
            )
            refreshed = await self.repo.get_document_by_id(
                owner_user_id=owner_user_id,
                document_id=doc.id,
                include_current_revision=True,
            )
            if refreshed is not None:
                doc = refreshed
                curr_rev = _safe_rel(doc, "current_revision")
                if curr_rev is None and doc.current_version >= 1:
                    curr_rev = await self.repo.get_revision_by_version(
                        document_id=doc.id,
                        version_number=doc.current_version,
                    )
            if curr_rev is not None and saved.content_hash != curr_rev.content_hash:
                curr_rev.content_text = normalize_latex_markdown(live.content_text)
                curr_rev.content_hash = saved.content_hash
        except ConflictException:
            await cowork_realtime_hub.clear_live_draft(
                doc.id,
                expected_max_updated_at_ms=snapshot_ms,
            )
        except Exception as exc:
            logger.warning(
                "Live draft read-through flush failed for doc={} ({}: {}); serving live overlay.",
                doc.id,
                type(exc).__name__,
                exc,
            )
            if curr_rev is not None:
                normalized = normalize_latex_markdown(live.content_text)
                curr_rev.content_text = normalized
                curr_rev.content_hash = _sha256_text(normalized)
            if live.title and live.title.strip():
                doc.title = live.title.strip()
        return doc, curr_rev

    async def get_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> WorkspaceDocumentDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        curr_rev = _safe_rel(doc, "current_revision")
        if curr_rev is None and doc.current_version >= 1:
            curr_rev = await self.repo.get_revision_by_version(
                document_id=doc.id,
                version_number=doc.current_version,
            )
        doc, curr_rev = await self._sync_pending_live_draft(
            owner_user_id=owner_user_id,
            doc=doc,
            curr_rev=curr_rev,
        )
        hydrated_rev = (
            await self._hydrate_revision(owner_user_id=owner_user_id, rev=curr_rev)
            if curr_rev is not None
            else None
        )
        return WorkspaceDocumentDetailResponse(
            document=_doc_to_summary(doc),
            current_revision=hydrated_rev,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document retrieved successfully.",
                count=1,
            ),
        )

    async def update_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: UpdateWorkspaceDocumentRequest,
    ) -> WorkspaceDocumentDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)

        updates = payload.model_dump(exclude_unset=True)
        if updates:
            try:
                doc = await self.repo.update_document(doc, updates)
                await self.repo.db.commit()
            except Exception:
                await self.repo.db.rollback()
                raise

        curr_rev = _safe_rel(doc, "current_revision")
        hydrated_rev = (
            await self._hydrate_revision(owner_user_id=owner_user_id, rev=curr_rev)
            if curr_rev is not None
            else None
        )
        return WorkspaceDocumentDetailResponse(
            document=_doc_to_summary(doc),
            current_revision=hydrated_rev,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document updated successfully.",
                count=1,
            ),
        )

    async def delete_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> DeleteWorkspaceDocumentResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        self._assert_not_locked(doc)

        try:
            await self.repo.delete_document(doc)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise
        await cowork_realtime_hub.clear_live_draft(document_id)

        return DeleteWorkspaceDocumentResponse(
            deleted=True,
            document_id=document_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document deleted successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Office Import (.docx / .pdf / .txt) & Image Upload
    # ------------------------------------------------------------------

    async def _store_cowork_image_bytes(
        self,
        *,
        owner_user_id: UUID,
        raw_bytes: bytes,
        filename: str,
        mime_type: str,
    ) -> tuple[UUID, str, str | None]:
        """Upload image bytes to S3 and persist an owned COMPLETED Document (no RAG pinning)."""
        if self.s3_service is None:
            raise BadRequestException(
                message="Object storage (S3) must be enabled to store embedded CoWorkspace images.",
                error_code="STORAGE_DISABLED",
            )
        ext = Path(filename).suffix.lower().lstrip(".") or "png"
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        storage_key = f"coworkspace_assets/{owner_user_id}/{ts}_{uuid4().hex[:8]}.{ext}"
        source_uri = await self.s3_service.upload_bytes(
            object_key=storage_key,
            data=raw_bytes,
            content_type=mime_type,
        )
        img_doc = await self.repo.create_image_document(
            owner_user_id=owner_user_id,
            source=source_uri,
            filename=filename,
            file_type=ext,
            mime_type=mime_type,
            file_size_bytes=len(raw_bytes),
            storage_key=storage_key,
        )
        preview_url: str | None = None
        try:
            preview_url = await self.s3_service.generate_download_url(
                object_key=storage_key,
                expires_in=settings.EXPIRES_IN,
            )
        except Exception:
            pass
        return img_doc.id, f"{COWORK_ASSET_SCHEME}{img_doc.id}", preview_url

    async def upload_document_image(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        filename: str,
        mime_type: str,
        raw_bytes: bytes,
        caption: str | None = None,
    ) -> UploadCoWorkspaceImageResponse:
        """Upload an author image for embedding inside a CoWorkspace document."""
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        normalized_mime = (mime_type or "").lower().strip()
        if normalized_mime not in ALLOWED_IMAGE_MIME_TYPES:
            raise BadRequestException(
                message=f"Unsupported image type '{mime_type}'. Allowed: png, jpeg, webp, gif.",
                error_code="UNSUPPORTED_IMAGE_TYPE",
            )
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise BadRequestException(
                message=f"Image size must be between 1 byte and {MAX_IMAGE_UPLOAD_BYTES} bytes.",
                error_code="INVALID_IMAGE_SIZE",
            )

        try:
            asset_id, asset_uri, preview_url = await self._store_cowork_image_bytes(
                owner_user_id=owner_user_id,
                raw_bytes=raw_bytes,
                filename=filename or "image.png",
                mime_type=normalized_mime,
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        resolved_caption = (caption or Path(filename or "Image").stem).strip()[:160] or "Image"
        return UploadCoWorkspaceImageResponse(
            asset_id=asset_id,
            asset_uri=asset_uri,
            filename=filename or "image.png",
            mime_type=normalized_mime,
            file_size_bytes=len(raw_bytes),
            preview_url=preview_url,
            markdown=f"![{resolved_caption}]({asset_uri})",
            response_details=SchemaResponseDetails(
                status=True,
                description="Image uploaded for CoWorkspace embedding.",
                count=1,
            ),
        )

    async def import_office_document(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        filename: str,
        raw_bytes: bytes,
        title: str | None = None,
    ) -> WorkspaceDocumentDetailResponse:
        """Import an existing .docx, .pdf, or .txt file into a conversation-scoped CoWorkspace doc."""
        await self._require_owned_conversation(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        markdown_text, extracted_images = await import_office_file_to_markdown(
            filename=filename,
            raw_bytes=raw_bytes,
        )

        # Upload any embedded .docx pictures to S3 and append clean durable image blocks
        if extracted_images and self.s3_service is not None:
            embedded_blocks: list[str] = []
            try:
                for img_bytes, img_name, img_mime in extracted_images[:10]:
                    if img_mime.lower() not in ALLOWED_IMAGE_MIME_TYPES:
                        continue
                    _, asset_uri, _ = await self._store_cowork_image_bytes(
                        owner_user_id=owner_user_id,
                        raw_bytes=img_bytes,
                        filename=img_name,
                        mime_type=img_mime.lower(),
                    )
                    embedded_blocks.append(f"![{Path(img_name).stem}]({asset_uri})")
                if embedded_blocks:
                    markdown_text = (
                        f"{markdown_text}\n\n" + "\n\n".join(embedded_blocks)
                        if markdown_text
                        else "\n\n".join(embedded_blocks)
                    )
            except Exception as exc:
                logger.warning("Embedded DOCX image extraction partially skipped (%s).", exc)

        resolved_title = (title or Path(filename).stem or "Imported Document").strip()[:255]
        return await self.create_document(
            owner_user_id=owner_user_id,
            payload=CreateWorkspaceDocumentRequest(
                conversation_id=conversation_id,
                title=resolved_title,
                doc_type=WorkspaceDocType.DOCUMENT,
                content_format=DocContentFormat.MARKDOWN,
                initial_content=markdown_text,
                change_summary=f"Imported from {filename}",
            ),
            author_type=DocAuthorType.USER,
        )

    # ------------------------------------------------------------------
    # Immutable Revisions, Diff & Rollback
    # ------------------------------------------------------------------

    async def create_revision(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: CreateDocumentRevisionRequest,
        author_type: DocAuthorType = DocAuthorType.USER,
        agent_run_id: UUID | None = None,
    ) -> DocumentRevisionDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        if author_type == DocAuthorType.USER:
            self._assert_not_locked(doc)
        elif (
            doc.locked_by_run_id is not None
            and agent_run_id is not None
            and doc.locked_by_run_id != agent_run_id
        ):
            raise ConflictException(
                message="Document is locked by a different active agent run.",
                error_code="DOCUMENT_LOCKED_BY_AGENT",
            )

        curr_rev = _safe_rel(doc, "current_revision")
        if curr_rev is None and doc.current_version >= 1:
            curr_rev = await self.repo.get_revision_by_version(
                document_id=doc.id,
                version_number=doc.current_version,
            )

        normalized_content = normalize_latex_markdown(payload.content_text or "")
        new_hash = _sha256_text(normalized_content)
        if curr_rev is not None and curr_rev.content_hash == new_hash:
            hydrated_rev = await self._hydrate_revision(
                owner_user_id=owner_user_id,
                rev=curr_rev,
            )
            return DocumentRevisionDetailResponse(
                revision=hydrated_rev,
                deduplicated=True,
                response_details=SchemaResponseDetails(
                    status=True,
                    description="No content changes detected; kept current revision.",
                    count=1,
                ),
            )

        next_version = (curr_rev.version_number if curr_rev is not None else 0) + 1
        lock_acquired = False
        try:
            if author_type == DocAuthorType.AGENT and agent_run_id is not None:
                await self.repo.update_document(doc, {"locked_by_run_id": agent_run_id})
                lock_acquired = True
                await cowork_realtime_hub.broadcast_json(
                    document_id=doc.id,
                    payload={
                        "type": "ai_lock_changed",
                        "documentId": str(doc.id),
                        "isLocked": True,
                        "lockedByRunId": str(agent_run_id),
                    },
                )

            rev = await self.repo.create_revision(
                document=doc,
                version_number=next_version,
                author_type=author_type,
                author_user_id=(
                    owner_user_id if author_type == DocAuthorType.USER else None
                ),
                source_message_id=payload.source_message_id,
                change_summary=payload.change_summary,
                content_text=normalized_content,
                content_hash=new_hash,
            )
            if lock_acquired:
                await self.repo.update_document(doc, {"locked_by_run_id": None})
                lock_acquired = False
                await cowork_realtime_hub.broadcast_json(
                    document_id=doc.id,
                    payload={
                        "type": "ai_lock_changed",
                        "documentId": str(doc.id),
                        "isLocked": False,
                        "lockedByRunId": None,
                    },
                )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise
        finally:
            if lock_acquired:
                try:
                    await self.repo.update_document(doc, {"locked_by_run_id": None})
                    await self.repo.db.commit()
                except Exception:
                    await self.repo.db.rollback()

        hydrated_rev = await self._hydrate_revision(owner_user_id=owner_user_id, rev=rev)
        await cowork_realtime_hub.clear_live_draft(doc.id)
        if author_type == DocAuthorType.AGENT:
            cowork_realtime_hub.clear_yjs_buffer(doc.id)
            await cowork_realtime_hub.broadcast_json(
                document_id=doc.id,
                payload={
                    "type": "ai_document_updated",
                    "documentId": str(doc.id),
                    "title": doc.title,
                    "versionNumber": rev.version_number,
                    "contentHash": rev.content_hash,
                    "contentText": hydrated_rev.content_text,
                    "hydratedContentText": hydrated_rev.hydrated_content_text,
                    "resolvedAssets": hydrated_rev.resolved_assets,
                    "changeSummary": rev.change_summary,
                    "authorType": "agent",
                },
            )
        return DocumentRevisionDetailResponse(
            revision=hydrated_rev,
            deduplicated=False,
            response_details=SchemaResponseDetails(
                status=True,
                description=f"Created revision v{rev.version_number} successfully.",
                count=1,
            ),
        )

    async def autosave_draft(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: AutoSaveDraftRequest,
        exclude_ws_client_id: str | None = None,
        from_live_flush: bool = False,
    ) -> AutoSaveDraftResponse:
        """Lightweight Google Docs-style auto-save coalescing same-author edits within the window.

        - Acquires a row-level ``FOR UPDATE`` lock on the document before deciding whether to
          coalesce in place or insert revision ``v(N+1)``, eliminating concurrent ``PUT /draft``,
          ``POST /draft`` (keepalive/beacon), and WebSocket ``draft_save`` unique-constraint races.
        - Retries once cleanly on ``IntegrityError`` if a concurrent transaction still collides.
        - Updates the latest revision IN PLACE when authored by the same user within
          `COWORK_AUTOSAVE_COALESCE_SEC` (zero version history spam).
        - Creates a new immutable revision snapshot ONLY on author switch (User <-> AI or
          User A <-> User B), idle window expiry, or `force_checkpoint=True`.
        """
        normalized_content = normalize_latex_markdown(payload.content_text or "")
        new_hash = _sha256_text(normalized_content)

        for attempt in range(2):
            lock_fn = getattr(self.repo, "lock_document_row", None)
            if callable(lock_fn):
                lock_res = lock_fn(document_id=document_id)
                if inspect.isawaitable(lock_res):
                    await lock_res

            doc = await self._require_owned_doc(
                owner_user_id=owner_user_id,
                document_id=document_id,
                include_current_revision=True,
            )
            self._assert_not_locked(doc)

            curr_rev = _safe_rel(doc, "current_revision")
            if curr_rev is None and doc.current_version >= 1:
                curr_rev = await self.repo.get_revision_by_version(
                    document_id=doc.id,
                    version_number=doc.current_version,
                )

            if (
                payload.base_hash
                and curr_rev is not None
                and curr_rev.content_hash != payload.base_hash
            ):
                raise ConflictException(
                    message="Document has been updated elsewhere. Refresh before saving.",
                    error_code="DRAFT_CONFLICT",
                )

            if (
                payload.base_version is not None
                and curr_rev is not None
                and curr_rev.version_number > payload.base_version
                and curr_rev.author_type == DocAuthorType.AGENT
            ):
                raise ConflictException(
                    message="Document was updated by AI since your last sync. Refresh before saving.",
                    error_code="DRAFT_CONFLICT",
                )

            title_changed = bool(
                payload.title is not None
                and payload.title.strip()
                and payload.title.strip() != doc.title
            )
            now = datetime.now(timezone.utc)

            if curr_rev is not None and curr_rev.content_hash == new_hash and not title_changed:
                if not from_live_flush:
                    await cowork_realtime_hub.clear_live_draft(doc.id)
                return AutoSaveDraftResponse(
                    document_id=doc.id,
                    version_number=curr_rev.version_number,
                    content_hash=curr_rev.content_hash,
                    coalesced=True,
                    deduplicated=True,
                    saved_at=getattr(doc, "updated_at", None) or now,
                    response_details=SchemaResponseDetails(
                        status=True,
                        description="Draft unchanged.",
                        count=1,
                    ),
                )

            coalesce_sec = max(0, int(getattr(settings, "COWORK_AUTOSAVE_COALESCE_SEC", 600)))
            last_activity = getattr(doc, "updated_at", None) or getattr(curr_rev, "created_at", None)
            if last_activity is not None and last_activity.tzinfo is None:
                last_activity = last_activity.replace(tzinfo=timezone.utc)
            within_window = (
                last_activity is not None
                and (now - last_activity).total_seconds() <= coalesce_sec
            )
            can_coalesce = (
                not payload.force_checkpoint
                and curr_rev is not None
                and curr_rev.author_type == DocAuthorType.USER
                and curr_rev.author_user_id == owner_user_id
                and within_window
            )

            try:
                if title_changed and payload.title:
                    await self.repo.update_document(doc, {"title": payload.title.strip()})

                if can_coalesce and curr_rev is not None:
                    rev = await self.repo.update_revision_in_place(
                        document=doc,
                        revision=curr_rev,
                        content_text=normalized_content,
                        content_hash=new_hash,
                        change_summary=payload.change_summary,
                    )
                    coalesced = True
                else:
                    next_version = (curr_rev.version_number if curr_rev is not None else 0) + 1
                    rev = await self.repo.create_revision(
                        document=doc,
                        version_number=next_version,
                        author_type=DocAuthorType.USER,
                        author_user_id=owner_user_id,
                        source_message_id=None,
                        change_summary=payload.change_summary or "Auto-saved draft",
                        content_text=normalized_content,
                        content_hash=new_hash,
                    )
                    coalesced = False
                await self.repo.db.commit()
                break
            except IntegrityError:
                await self.repo.db.rollback()
                if attempt == 0:
                    logger.info(
                        "Concurrent draft revision collision for doc={}; retrying once.",
                        document_id,
                    )
                    continue
                raise ConflictException(
                    message="Document was updated concurrently. Please retry saving.",
                    error_code="DRAFT_CONFLICT",
                )
            except Exception:
                await self.repo.db.rollback()
                raise

        if not from_live_flush:
            await cowork_realtime_hub.clear_live_draft(doc.id)

        await cowork_realtime_hub.broadcast_json(
            document_id=doc.id,
            payload={
                "type": "draft_saved",
                "documentId": str(doc.id),
                "versionNumber": rev.version_number,
                "contentHash": new_hash,
                "coalesced": coalesced,
                "savedAt": now.isoformat(),
                "authorUserId": str(owner_user_id),
            },
            exclude_client_id=exclude_ws_client_id,
        )

        return AutoSaveDraftResponse(
            document_id=doc.id,
            version_number=rev.version_number,
            content_hash=new_hash,
            coalesced=coalesced,
            deduplicated=False,
            saved_at=now,
            response_details=SchemaResponseDetails(
                status=True,
                description=(
                    f"Auto-saved in place (v{rev.version_number})."
                    if coalesced
                    else f"Saved new version checkpoint v{rev.version_number}."
                ),
                count=1,
            ),
        )

    async def list_revisions(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        limit: int = 50,
        offset: int = 0,
    ) -> DocumentRevisionListResponse:
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        rows = await self.repo.list_revisions(
            document_id=document_id,
            limit=limit,
            offset=offset,
        )
        items = [_revision_to_response(r) for r in rows]
        return DocumentRevisionListResponse(
            document_id=document_id,
            revisions=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document revisions retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_revision(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        version_number: int,
    ) -> DocumentRevisionDetailResponse:
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=version_number,
        )
        if rev is None:
            raise NotFoundException(
                message=f"Revision v{version_number} not found for this document.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )
        hydrated_rev = await self._hydrate_revision(owner_user_id=owner_user_id, rev=rev)
        return DocumentRevisionDetailResponse(
            revision=hydrated_rev,
            deduplicated=False,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document revision retrieved successfully.",
                count=1,
            ),
        )

    async def get_diff(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        from_version: int,
        to_version: int,
    ) -> DocumentDiffResponse:
        await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        from_rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=from_version,
        )
        if from_rev is None:
            raise NotFoundException(
                message=f"Source revision v{from_version} not found.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )
        to_rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=to_version,
        )
        if to_rev is None:
            raise NotFoundException(
                message=f"Target revision v{to_version} not found.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )

        diff_lines = list(
            difflib.unified_diff(
                (from_rev.content_text or "").splitlines(keepends=True),
                (to_rev.content_text or "").splitlines(keepends=True),
                fromfile=f"v{from_version}",
                tofile=f"v{to_version}",
            )
        )
        added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        unified = "".join(diff_lines)
        return DocumentDiffResponse(
            document_id=document_id,
            from_version=from_version,
            to_version=to_version,
            unified_diff=unified,
            added_lines=added,
            removed_lines=removed,
            changed=bool(unified),
            response_details=SchemaResponseDetails(
                status=True,
                description="Document revision diff computed successfully.",
                count=1,
            ),
        )

    async def rollback_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: RollbackDocumentRequest,
    ) -> DocumentRevisionDetailResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)

        target_rev = await self.repo.get_revision_by_version(
            document_id=document_id,
            version_number=payload.target_version,
        )
        if target_rev is None:
            raise NotFoundException(
                message=f"Target revision v{payload.target_version} not found.",
                error_code="DOCUMENT_REVISION_NOT_FOUND",
            )

        summary = payload.change_summary or f"Rolled back to v{payload.target_version}"
        return await self.create_revision(
            owner_user_id=owner_user_id,
            document_id=document_id,
            payload=CreateDocumentRevisionRequest(
                content_text=target_rev.content_text,
                change_summary=summary,
            ),
            author_type=DocAuthorType.USER,
        )

    # ------------------------------------------------------------------
    # CoAuthor Side-Panel History & Live RAG-Powered Collaboration
    # ------------------------------------------------------------------

    async def get_coauthor_history(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> CoAuthorHistoryResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        raw_items = list(getattr(doc, "coauthor_messages_json", None) or [])
        messages: list[CoAuthorMessageItem] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            try:
                messages.append(CoAuthorMessageItem.model_validate(entry))
            except Exception:
                continue
        return CoAuthorHistoryResponse(
            document_id=document_id,
            messages=messages,
            response_details=SchemaResponseDetails(
                status=True,
                description="CoAuthor chat history retrieved successfully.",
                count=len(messages),
            ),
        )

    async def clear_coauthor_history(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
    ) -> ClearCoAuthorHistoryResponse:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=False,
        )
        try:
            await self.repo.clear_coauthor_messages(document=doc)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise
        return ClearCoAuthorHistoryResponse(
            document_id=document_id,
            cleared=True,
            response_details=SchemaResponseDetails(
                status=True,
                description="CoAuthor chat history cleared.",
                count=1,
            ),
        )

    async def stream_coauthor_turn(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: CoAuthorRequest,
    ) -> AsyncIterator[str]:
        """Stream live SSE frames (`coauthor_started`, `step_*`, `token`, `document_updated`, `done`)."""
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)
        if doc.conversation_id is None:
            raise BadRequestException(
                message="Workspace document is not linked to a conversation.",
                error_code="WORKSPACE_DOCUMENT_NO_CONVERSATION",
            )

        curr_rev = _safe_rel(doc, "current_revision")
        if curr_rev is None and doc.current_version >= 1:
            curr_rev = await self.repo.get_revision_by_version(
                document_id=doc.id,
                version_number=doc.current_version,
            )
        doc, curr_rev = await self._sync_pending_live_draft(
            owner_user_id=owner_user_id,
            doc=doc,
            curr_rev=curr_rev,
        )
        original_content = curr_rev.content_text if curr_rev is not None else ""
        pinned_ids = await self.repo.list_conversation_pinned_document_ids(
            conversation_id=doc.conversation_id
        )
        embeddable_imgs = await self.repo.list_conversation_embeddable_images(
            owner_user_id=owner_user_id,
            conversation_id=doc.conversation_id,
        )
        prior_msgs = list(getattr(doc, "coauthor_messages_json", None) or [])

        def _sse(event_name: str, data: dict[str, Any]) -> str:
            envelope = {"event": event_name, "data": data}
            return f"event: {event_name}\ndata: {json.dumps(envelope, default=str)}\n\n"

        yield _sse(
            "coauthor_started",
            {
                "documentId": str(doc.id),
                "conversationId": str(doc.conversation_id),
                "versionNumber": doc.current_version,
            },
        )

        async def _save_generated_chart(*, png_bytes: bytes, title: str) -> tuple[UUID, str]:
            slug = build_export_filename(title, "md").removesuffix(".md") + ".png"
            aid, uri, _ = await self._store_cowork_image_bytes(
                owner_user_id=owner_user_id,
                raw_bytes=png_bytes,
                filename=slug,
                mime_type="image/png",
            )
            await self.repo.db.commit()
            return aid, uri

        run_input = CoAuthorRunInput(
            user_id=owner_user_id,
            conversation_id=doc.conversation_id,
            document_id=doc.id,
            document_title=doc.title,
            current_version=doc.current_version,
            current_content=original_content,
            instruction=payload.instruction,
            selected_text=payload.selected_text,
            mode=payload.mode,
            pinned_document_ids=pinned_ids,
            embeddable_images=embeddable_imgs,
            prior_messages=prior_msgs,
        )

        finished_data: dict[str, Any] = {}
        try:
            async for ev in self._get_coauthor_agent().stream(
                run_input,
                chart_saver=_save_generated_chart,
            ):
                if ev.event == "agent_finished":
                    finished_data = ev.data
                else:
                    yield _sse(ev.event, ev.data)
        except Exception as exc:
            logger.exception("CoAuthor turn failed for doc={}.", document_id)
            yield _sse("error", {"message": f"CoAuthor error: {type(exc).__name__}"})
            return

        reply = str(finished_data.get("reply") or "").strip()
        edited = bool(finished_data.get("document_edited", False))
        new_content = str(finished_data.get("working_content") or original_content)
        change_summary = finished_data.get("change_summary") or "Revised by CoAuthor"

        final_version = doc.current_version
        added_lines = 0
        removed_lines = 0
        hydrated_text: str | None = None
        resolved_assets: dict[str, str] = {}
        actually_updated = False

        if edited and _sha256_text(new_content) != _sha256_text(original_content):
            rev_detail = await self.create_revision(
                owner_user_id=owner_user_id,
                document_id=doc.id,
                payload=CreateDocumentRevisionRequest(
                    content_text=new_content,
                    change_summary=str(change_summary)[:500],
                ),
                author_type=DocAuthorType.AGENT,
            )
            final_version = rev_detail.revision.version_number
            hydrated_text = rev_detail.revision.hydrated_content_text
            resolved_assets = dict(rev_detail.revision.resolved_assets)
            added_lines, removed_lines = _compute_line_diff_counts(
                original_content,
                new_content,
            )
            actually_updated = not rev_detail.deduplicated
            if actually_updated:
                yield _sse(
                    "document_updated",
                    {
                        "documentId": str(doc.id),
                        "title": doc.title,
                        "versionNumber": final_version,
                        "changeSummary": rev_detail.revision.change_summary,
                        "contentText": rev_detail.revision.content_text,
                        "hydratedContentText": hydrated_text,
                        "resolvedAssets": resolved_assets,
                        "addedLines": added_lines,
                        "removedLines": removed_lines,
                    },
                )

        # Persist durable CoAuthor chat turns on the WorkspaceDocument
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            refreshed_doc = await self._require_owned_doc(
                owner_user_id=owner_user_id,
                document_id=doc.id,
                include_current_revision=False,
            )
            await self.repo.append_coauthor_messages(
                document=refreshed_doc,
                new_entries=[
                    {
                        "id": str(uuid4()),
                        "role": "user",
                        "author_user_id": str(owner_user_id),
                        "content": payload.instruction,
                        "selected_text": payload.selected_text,
                        "version_after": None,
                        "document_updated": False,
                        "created_at": now_iso,
                    },
                    {
                        "id": str(uuid4()),
                        "role": "assistant",
                        "author_user_id": None,
                        "content": reply,
                        "selected_text": None,
                        "version_after": final_version,
                        "document_updated": actually_updated,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    },
                ],
            )
            await self.repo.db.commit()
        except Exception as exc:
            await self.repo.db.rollback()
            logger.warning("Failed to persist CoAuthor history for doc={} ({}).", doc.id, exc)

        yield _sse(
            "done",
            {
                "documentId": str(doc.id),
                "reply": reply,
                "documentUpdated": actually_updated,
                "versionNumber": final_version,
                "changeSummary": change_summary if actually_updated else None,
                "addedLines": added_lines,
                "removedLines": removed_lines,
            },
        )

    async def run_coauthor_turn(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        payload: CoAuthorRequest,
    ) -> CoAuthorTurnResponse:
        """Synchronous JSON wrapper consuming `stream_coauthor_turn()`."""
        done_data: dict[str, Any] = {}
        doc_upd: dict[str, Any] = {}
        async for frame in self.stream_coauthor_turn(
            owner_user_id=owner_user_id,
            document_id=document_id,
            payload=payload,
        ):
            for line in frame.splitlines():
                if line.startswith("data: "):
                    parsed = json.loads(line[6:])
                    if parsed.get("event") == "document_updated":
                        doc_upd = parsed.get("data") or {}
                    elif parsed.get("event") == "done":
                        done_data = parsed.get("data") or {}

        return CoAuthorTurnResponse(
            document_id=document_id,
            reply=str(done_data.get("reply") or ""),
            document_updated=bool(done_data.get("documentUpdated", False)),
            version_number=int(done_data.get("versionNumber") or 1),
            change_summary=done_data.get("changeSummary"),
            content_text=doc_upd.get("contentText"),
            hydrated_content_text=doc_upd.get("hydratedContentText"),
            resolved_assets=dict(doc_upd.get("resolvedAssets") or {}),
            added_lines=int(done_data.get("addedLines") or 0),
            removed_lines=int(done_data.get("removedLines") or 0),
            response_details=SchemaResponseDetails(
                status=True,
                description="CoAuthor collaboration turn completed.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Stateless On-Demand Export (.docx, .pdf, .md) With Real Embedded Images
    # ------------------------------------------------------------------

    async def export_document(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        fmt: ExportFormat,
        version: int | None = None,
    ) -> tuple[bytes, str, str]:
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        if version is not None:
            rev = await self.repo.get_revision_by_version(
                document_id=document_id,
                version_number=version,
            )
            if rev is None:
                raise NotFoundException(
                    message=f"Revision v{version} not found for export.",
                    error_code="DOCUMENT_REVISION_NOT_FOUND",
                )
        else:
            rev = _safe_rel(doc, "current_revision")
            if rev is None:
                rev = await self.repo.get_revision_by_version(
                    document_id=document_id,
                    version_number=doc.current_version,
                )
            doc, rev = await self._sync_pending_live_draft(
                owner_user_id=owner_user_id,
                doc=doc,
                curr_rev=rev,
            )

        content_text = rev.content_text if rev is not None else ""
        ver_num = rev.version_number if rev is not None else doc.current_version
        asset_bytes = (
            await download_content_asset_bytes(
                content_text=content_text,
                owner_user_id=owner_user_id,
                repo=self.repo,
                s3_service=self.s3_service,
            )
            if fmt in ("docx", "pdf")
            else {}
        )
        return await self.exporter.export(
            title=doc.title,
            content_text=content_text,
            fmt=fmt,
            version=ver_num,
            asset_bytes=asset_bytes,
        )

    # ------------------------------------------------------------------
    # Publish Finalized Document to RAG (Strictly Conversation-Pinned!)
    # ------------------------------------------------------------------

    async def publish_to_rag(
        self,
        *,
        owner_user_id: UUID,
        document_id: UUID,
        ingestion_service: Any,
    ) -> tuple[PublishToRAGResponse, list[Any]]:
        """Finalize document, upload to S3, and confirm strictly scoped to `doc.conversation_id`."""
        doc = await self._require_owned_doc(
            owner_user_id=owner_user_id,
            document_id=document_id,
            include_current_revision=True,
        )
        self._assert_not_locked(doc)

        rev = _safe_rel(doc, "current_revision")
        if rev is None:
            rev = await self.repo.get_revision_by_version(
                document_id=document_id,
                version_number=doc.current_version,
            )
        doc, rev = await self._sync_pending_live_draft(
            owner_user_id=owner_user_id,
            doc=doc,
            curr_rev=rev,
        )
        content_text = (rev.content_text if rev is not None else "").strip()
        if not content_text:
            raise BadRequestException(
                message="Cannot publish an empty workspace document to RAG.",
                error_code="WORKSPACE_DOCUMENT_EMPTY",
            )
        if self.s3_service is None:
            raise BadRequestException(
                message="S3 storage must be enabled to publish to RAG.",
                error_code="STORAGE_DISABLED",
            )

        ver_num = rev.version_number if rev is not None else doc.current_version
        filename = build_export_filename(doc.title, "md", version=ver_num)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        storage_key = (
            f"workspace_published/{owner_user_id}/{doc.id}_v{ver_num}_{ts}_{uuid4().hex[:8]}.md"
        )
        source_uri = await self.s3_service.upload_bytes(
            object_key=storage_key,
            data=content_text.encode("utf-8"),
            content_type="text/markdown",
        )

        # Strictly conversation-scoped auto-pinning (folder_id=None to prevent sibling leakage!)
        confirmed = await ingestion_service.bulk_confirm_uploads(
            uploads=[
                ConfirmUploadRequest(
                    source=source_uri,
                    filename=filename,
                    file_type="md",
                    mime_type="text/markdown",
                    storage_key=storage_key,
                    conversation_id=doc.conversation_id,
                    folder_id=None,
                )
            ],
            user_id=owner_user_id,
            conversation_id=doc.conversation_id,
            folder_id=None,
        )
        if not confirmed:
            raise BadRequestException(
                message="Failed to register published document in RAG ingestion pipeline.",
                error_code="RAG_PUBLISH_CONFIRM_FAILED",
            )

        ingested_doc = confirmed[0]
        raw_status = getattr(ingested_doc, "status", None) or getattr(
            ingested_doc, "ingestion_status", IngestionStatus.PENDING
        )
        status_str = (
            raw_status.value
            if isinstance(raw_status, IngestionStatus)
            else str(raw_status)
        )

        try:
            doc = await self.repo.update_document(
                doc,
                {
                    "status": WorkspaceDocStatus.FINALIZED,
                    "published_ingestion_document_id": ingested_doc.id,
                },
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        response = PublishToRAGResponse(
            document=_doc_to_summary(doc),
            ingestion_document_id=ingested_doc.id,
            ingestion_status=status_str,
            storage_key=storage_key,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace document finalized and queued for conversation-scoped RAG ingestion.",
                count=1,
            ),
        )
        return response, list(confirmed)


WorkspaceDocumentService = CoWorkspaceService

__all__ = [
    "CoWorkspaceService",
    "WorkspaceDocumentService",
    "get_coauthor_agent",
    "get_s3_storage_service",
    "get_workspace_document_exporter",
]
