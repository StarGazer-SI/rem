import asyncio
from collections.abc import Callable
from typing import Any
from uuid import UUID

from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import or_, select

from clients.postgres_client import postgres_session
from clients.qdrant_client import qdrant_client
from core.settings import settings
from modules.coworkspace.model import WorkspaceDocStatus, WorkspaceDocument
from modules.rag.corrective_retrieval.schema import (
    CoWorkDraftSummary,
    DocumentManifestEntry,
    SourceManifest,
    SourceTableSummary,
)
from modules.rag.ingestion_pipeline.model import Document, IngestionStatus, TabularTable
from modules.workspace.model import WorkspaceMessageAttachment
from utils.maintain_cache_key import MaintainCacheKeyUtils

_MAX_QDRANT_SCAN_POINTS = 60
_MAX_HEADINGS_PER_DOC = 10


class SourceManifestBuilder:
    """Builds compact, Redis-cached SourceManifests for scoped document_ids (Manifest-CAG).

    Reusable across Phase 1 personal chat and Phase 2+ workspace channels.
    Never holds a long-lived DB session open; opens one short-lived Postgres read
    only on Redis cache misses.
    """

    def __init__(
        self,
        *,
        session_factory_provider: Callable[[], Any] = postgres_session,
        qdrant_provider: Callable[[], AsyncQdrantClient | None] = qdrant_client,
        cache_utils: MaintainCacheKeyUtils | None = None,
    ) -> None:
        self._session_factory_provider = session_factory_provider
        self._qdrant_provider = qdrant_provider
        self._cache_utils = cache_utils

    def _get_cache(self) -> MaintainCacheKeyUtils | None:
        if self._cache_utils is not None:
            return self._cache_utils
        if not settings.ENABLE_REDIS:
            return None
        self._cache_utils = MaintainCacheKeyUtils()
        return self._cache_utils

    async def _sample_qdrant_headings(
        self,
        *,
        collection_name: str,
        document_id: UUID,
    ) -> tuple[list[str], int | None]:
        """Sample unique section paths / chart titles and max page number from Qdrant."""
        if not settings.ENABLE_QDRANT:
            return [], None
        qdrant = self._qdrant_provider()
        if qdrant is None:
            return [], None

        try:
            if not await qdrant.collection_exists(collection_name):
                return [], None
            points, _ = await qdrant.scroll(
                collection_name=collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=str(document_id)),
                        )
                    ]
                ),
                limit=_MAX_QDRANT_SCAN_POINTS,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            logger.warning(
                "Manifest Qdrant heading scan skipped for doc={} ({}: {}).",
                document_id,
                type(exc).__name__,
                exc,
            )
            return [], None

        headings: list[str] = []
        seen: set[str] = set()
        max_page: int | None = None

        for pt in points:
            payload = pt.payload or {}
            page_val = payload.get("page")
            if isinstance(page_val, int) and (max_page is None or page_val > max_page):
                max_page = page_val
            raw_path = payload.get("path")
            if isinstance(raw_path, str):
                cleaned = raw_path.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    headings.append(cleaned[:120])
                    if len(headings) >= _MAX_HEADINGS_PER_DOC:
                        break

        return headings, max_page

    async def _load_cowork_drafts(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID | None,
    ) -> list[CoWorkDraftSummary]:
        """Load active CoWorkspace drafts scoped strictly to ``conversation_id``."""
        if conversation_id is None:
            return []
        factory = self._session_factory_provider()
        if factory is None:
            return []
        try:
            async with factory() as db:
                stmt = (
                    select(WorkspaceDocument)
                    .where(
                        WorkspaceDocument.owner_user_id == user_id,
                        WorkspaceDocument.conversation_id == conversation_id,
                        WorkspaceDocument.status != WorkspaceDocStatus.ARCHIVED,
                    )
                    .order_by(WorkspaceDocument.updated_at.desc())
                    .limit(10)
                )
                docs = list((await db.execute(stmt)).scalars().all())
            return [
                CoWorkDraftSummary(
                    document_id=d.id,
                    title=d.title,
                    status=(
                        d.status.value
                        if isinstance(d.status, WorkspaceDocStatus)
                        else str(d.status)
                    ),
                    current_version=int(d.current_version or 1),
                )
                for d in docs
            ]
        except Exception as exc:
            logger.warning(
                "Manifest CoWorkspace draft lookup skipped for conv={} ({}: {}).",
                conversation_id,
                type(exc).__name__,
                exc,
            )
            return []

    async def build(
        self,
        *,
        user_id: UUID | None,
        document_ids: list[UUID] | None,
        collection_name: str | None = None,
        conversation_id: UUID | None = None,
        workspace_id: UUID | None = None,
    ) -> SourceManifest:
        """Build a ``SourceManifest`` for scoped ``document_ids`` and optional conversation CoWorkspace drafts."""
        unique_ids = list(dict.fromkeys(document_ids or []))
        if (user_id is None and workspace_id is None) or (
            not unique_ids and conversation_id is None
        ):
            return SourceManifest()

        cowork_drafts = (
            await self._load_cowork_drafts(
                user_id=user_id,
                conversation_id=conversation_id,
            )
            if (user_id is not None and workspace_id is None)
            else []
        )
        if not unique_ids:
            return SourceManifest(documents=[], cowork_drafts=cowork_drafts)

        if collection_name:
            resolved_coll = collection_name
        elif workspace_id is not None:
            resolved_coll = settings.workspace_collection_name(workspace_id)
        else:
            assert user_id is not None
            resolved_coll = settings.user_collection_name(user_id)
        cache = self._get_cache()

        entries_by_id: dict[UUID, DocumentManifestEntry] = {}
        missing_ids: list[UUID] = []

        if cache is not None:
            cached_results = await asyncio.gather(
                *(cache.get_document_manifest_cache(did) for did in unique_ids)
            )
            for did, cached in zip(unique_ids, cached_results):
                if isinstance(cached, dict):
                    try:
                        entry = DocumentManifestEntry.model_validate(cached)
                        # Guard against stale empty-heading cache entries built against the wrong collection
                        if (
                            workspace_id is not None
                            and entry.status == IngestionStatus.COMPLETED.value
                            and not entry.headings
                            and not entry.tables
                        ):
                            missing_ids.append(did)
                            continue
                        entries_by_id[did] = entry
                        continue
                    except Exception:
                        pass
                missing_ids.append(did)
        else:
            missing_ids = list(unique_ids)

        if missing_ids:
            factory = self._session_factory_provider()
            docs_by_id: dict[UUID, Document] = {}
            tables_by_doc: dict[UUID, list[TabularTable]] = {}

            if factory is not None:
                try:
                    async with factory() as db:
                        if workspace_id is not None:
                            ws_linked_subq = select(
                                WorkspaceMessageAttachment.ingestion_document_id
                            ).where(
                                WorkspaceMessageAttachment.workspace_id == workspace_id,
                                WorkspaceMessageAttachment.ingestion_document_id.is_not(
                                    None
                                ),
                            )
                            acl_clauses = [Document.id.in_(ws_linked_subq)]
                            if user_id is not None:
                                acl_clauses.append(Document.user_id == user_id)
                            doc_stmt = select(Document).where(
                                Document.id.in_(missing_ids),
                                or_(*acl_clauses),
                            )
                        else:
                            doc_stmt = select(Document).where(
                                Document.id.in_(missing_ids),
                                Document.user_id == user_id,
                            )
                        docs = list((await db.execute(doc_stmt)).scalars().all())
                        docs_by_id = {d.id: d for d in docs}

                        allowed_doc_ids = list(docs_by_id.keys())
                        if allowed_doc_ids:
                            tbl_stmt = select(TabularTable).where(
                                TabularTable.document_id.in_(allowed_doc_ids)
                            )
                            if workspace_id is None and user_id is not None:
                                tbl_stmt = tbl_stmt.where(
                                    TabularTable.user_id == user_id
                                )
                            for tbl in (await db.execute(tbl_stmt)).scalars().all():
                                tables_by_doc.setdefault(tbl.document_id, []).append(tbl)
                except Exception as exc:
                    logger.warning(
                        "Manifest Postgres read skipped for user={} ({}: {}).",
                        user_id,
                        type(exc).__name__,
                        exc,
                    )

            async def _build_one(did: UUID) -> DocumentManifestEntry | None:
                doc = docs_by_id.get(did)
                if doc is None:
                    return None
                status_str = (
                    doc.status.value
                    if isinstance(doc.status, IngestionStatus)
                    else str(doc.status)
                )
                headings, max_page = (
                    await self._sample_qdrant_headings(
                        collection_name=resolved_coll,
                        document_id=did,
                    )
                    if status_str == IngestionStatus.COMPLETED.value
                    else ([], None)
                )
                tbl_summaries = [
                    SourceTableSummary(
                        sheet_name=t.sheet_name,
                        table_title=t.table_title,
                        duckdb_table_name=t.duckdb_table_name,
                        row_count=t.row_count,
                        columns=[
                            str(c.get("name") or c.get("sql_name") or "")
                            for c in (t.columns_schema or [])
                            if isinstance(c, dict) and (c.get("name") or c.get("sql_name"))
                        ][:15],
                    )
                    for t in tables_by_doc.get(did, [])
                ]
                entry = DocumentManifestEntry(
                    document_id=doc.id,
                    filename=doc.filename,
                    file_type=doc.file_type,
                    status=status_str,
                    page_count=max_page,
                    headings=headings,
                    tables=tbl_summaries,
                )
                if cache is not None and status_str == IngestionStatus.COMPLETED.value:
                    await cache.set_document_manifest_cache(
                        doc.id, entry.model_dump(mode="json")
                    )
                return entry

            built = await asyncio.gather(*(_build_one(did) for did in missing_ids))
            for item in built:
                if item is not None:
                    entries_by_id[item.document_id] = item

        ordered = [entries_by_id[did] for did in unique_ids if did in entries_by_id]
        return SourceManifest(documents=ordered, cowork_drafts=cowork_drafts)
