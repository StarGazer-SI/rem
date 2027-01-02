from typing import TYPE_CHECKING
from uuid import UUID

from fastmcp.dependencies import Depends, Shared
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from core.settings import settings
from database.s3_service import S3StorageService
from modules.mcp_server.dependencies import (
    get_document_reranker,
    get_document_retriever,
    get_optional_db_session,
    get_qdrant_client,
    get_retrieval_guardrail,
    get_s3_service,
    get_tool_request_scope,
)
from modules.mcp_server.resources.document_retrieval.guardrail import RetrievalGuardrail
from modules.mcp_server.resources.document_retrieval.repository import DocumentRetrievalRepository
from modules.mcp_server.resources.document_retrieval.schema import (
    DocumentOutlineResponse,
    ExpandContextResponse,
    OutlineSectionItem,
    ReadDocumentSectionResponse,
    SearchChunksResponse,
)
from utils.tokenizer import count_tokens
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope

if TYPE_CHECKING:
    from modules.rag.retriever.document_reranker import DocumentReranker
    from modules.rag.retriever.document_retriever import DocumentRetriever


class DocumentRetrievalService:
    """Business logic and guardrail enforcement layer for document chunk retrieval tools."""

    def __init__(
        self,
        repo: DocumentRetrievalRepository,
        retrieval_guardrail: RetrievalGuardrail | None = None,
        scope: ToolRequestScope | None = None,
    ):
        self._repo = repo
        self._retrieval_guardrail = retrieval_guardrail
        self._scope = scope

    def _collection_name_for_scope(self) -> str:
        """Resolve the Qdrant collection name for the active request scope.

        Prioritizes the shared workspace collection ``{prefix}_ws_{workspace_id}``
        when ``scope.workspace_id`` is present, otherwise uses the user's
        physically isolated collection ``{prefix}_user_{user_id}``. Falls back to
        an explicitly configured repository collection only when neither scope ID
        is set; otherwise fails closed with ``GuardrailError``.
        """
        if self._scope and self._scope.workspace_id is not None:
            return settings.workspace_collection_name(self._scope.workspace_id)
        if self._scope and self._scope.user_id is not None:
            return settings.user_collection_name(self._scope.user_id)
        if self._repo.collection_name:
            return self._repo.collection_name
        raise GuardrailError(
            "No active user_id or workspace_id in request scope to resolve an isolated Qdrant collection."
        )

    def _qdrant_owner_filter_user_id(self) -> UUID | None:
        """Enforce per-user payload filter in personal chats; allow shared team docs in workspaces."""
        if self._scope is None:
            return None
        if self._scope.workspace_id is not None:
            return None
        return self._scope.user_id

    async def expand_chunk_context(
        self,
        chunk_id: UUID | str,
        include_prev: bool = True,
        include_next: bool = True,
        include_parent: bool = False,
    ) -> ExpandContextResponse:
        """Fetch and hydrate neighboring/parent chunks around an anchor chunk ID."""
        guardrail = self._retrieval_guardrail or RetrievalGuardrail()
        params = guardrail.validate_neighbor_expansion(
            chunk_id=chunk_id,
            include_prev=include_prev,
            include_next=include_next,
            include_parent=include_parent,
            scope=self._scope,
        )

        coll = self._collection_name_for_scope()
        # Fail-closed conversation scoping: unpinned chats cannot expand arbitrary chunks.
        if not params.document_ids:
            raise GuardrailError(
                "No documents are pinned to this conversation; chunk context expansion is not permitted."
            )

        owner_filter_uid = self._qdrant_owner_filter_user_id()
        anchors = await self._repo.get_qdrant_chunks_by_ids(
            [params.chunk_id],
            user_id=owner_filter_uid,
            collection_name=coll,
        )
        if not anchors:
            return ExpandContextResponse(
                anchor_chunk_id=params.chunk_id,
                chunks=[],
                count=0,
            )

        anchor = anchors[0]
        allowed_docs = set(params.document_ids)
        if anchor.document_id not in allowed_docs:
            raise GuardrailError(
                "Requested chunk_id is outside the allowed document scope."
            )

        neighbor_ids: list[UUID] = []
        candidates = [
            anchor.parent_id if params.include_parent else None,
            anchor.prev_id if params.include_prev else None,
            anchor.next_id if params.include_next else None,
        ]
        for nid in candidates:
            if nid is not None and nid != params.chunk_id and nid not in neighbor_ids:
                neighbor_ids.append(nid)

        if not neighbor_ids:
            return ExpandContextResponse(
                anchor_chunk_id=params.chunk_id,
                chunks=[],
                count=0,
            )

        neighbors = await self._repo.get_qdrant_chunks_by_ids(
            neighbor_ids,
            user_id=owner_filter_uid,
            collection_name=coll,
        )
        neighbors = [c for c in neighbors if c.document_id in allowed_docs]

        hydrated = await self._repo.hydrate_chunks(neighbors)
        if self._scope is not None:
            self._scope.register_chunks(hydrated)

        return ExpandContextResponse(
            anchor_chunk_id=params.chunk_id,
            chunks=hydrated,
            count=len(hydrated),
        )

    async def search_document_chunks(
        self,
        rewritten_query: str,
        chunk_types: list[str] | None = None,
        top_k: int = 5,
    ) -> SearchChunksResponse:
        """Run a fresh hybrid search + rerank + hydration pass, deduplicating seen chunks."""
        guardrail = self._retrieval_guardrail or RetrievalGuardrail()
        params = guardrail.validate_search(
            rewritten_query=rewritten_query,
            chunk_types=chunk_types,
            top_k=top_k,
            scope=self._scope,
        )

        coll = self._collection_name_for_scope()
        # Fail-closed conversation scoping: unpinned chats must not search other chats' documents.
        if not params.document_ids:
            return SearchChunksResponse(query=params.query, chunks=[], count=0)

        candidates = await self._repo.hybrid_search_chunks(
            query=params.query,
            top_k=params.top_k,
            document_ids=params.document_ids,
            chunk_types=params.chunk_types,
            collection_name=coll,
        )

        fresh = [c for c in candidates if c.chunk_id not in params.exclude_chunk_ids]
        if not fresh:
            return SearchChunksResponse(query=params.query, chunks=[], count=0)

        reranked = await self._repo.rerank_chunks(
            query=params.query,
            chunks=fresh,
            max_k=params.top_k,
        )
        hydrated = await self._repo.hydrate_chunks(reranked)
        if self._scope is not None:
            self._scope.register_chunks(hydrated)

        return SearchChunksResponse(
            query=params.query,
            chunks=hydrated,
            count=len(hydrated),
        )

    async def browse_document_outline(
        self,
        document_id: UUID | str,
    ) -> DocumentOutlineResponse:
        """Return a structured outline (headings, sheets, charts, pages) for a scoped document."""
        guardrail = self._retrieval_guardrail or RetrievalGuardrail()
        params = guardrail.validate_outline(document_id=document_id, scope=self._scope)
        coll = self._collection_name_for_scope()

        chunks = await self._repo.scroll_document_chunks(
            document_id=params.document_id,
            user_id=self._qdrant_owner_filter_user_id(),
            collection_name=coll,
            limit=200,
        )

        sections_by_key: dict[tuple[str, int | None], OutlineSectionItem] = {}
        max_page: int | None = None

        for ch in chunks:
            if ch.page is not None and (max_page is None or ch.page > max_page):
                max_page = ch.page
            sec_label = (ch.path or f"Page {ch.page}" if ch.page else "Document Body").strip()
            key = (sec_label, ch.page)
            existing = sections_by_key.get(key)
            if existing is None:
                sections_by_key[key] = OutlineSectionItem(
                    section_path=sec_label[:160],
                    page_number=ch.page,
                    chunk_count=1,
                    chunk_types=[ch.chunk_type],
                    sample_chunk_id=ch.chunk_id,
                )
            else:
                existing.chunk_count += 1
                if ch.chunk_type not in existing.chunk_types:
                    existing.chunk_types.append(ch.chunk_type)

        ordered_sections = sorted(
            sections_by_key.values(),
            key=lambda s: (s.page_number if s.page_number is not None else 0, s.section_path.lower()),
        )[:60]

        return DocumentOutlineResponse(
            document_id=params.document_id,
            total_chunks_scanned=len(chunks),
            page_count=max_page,
            sections=ordered_sections,
        )

    async def read_document_section(
        self,
        document_id: UUID | str,
        *,
        page_start: int | None = None,
        page_end: int | None = None,
        section_path: str | None = None,
    ) -> ReadDocumentSectionResponse:
        """Read ordered verbatim chunks from a specific page range or section of a scoped document."""
        guardrail = self._retrieval_guardrail or RetrievalGuardrail()
        params = guardrail.validate_read_section(
            document_id=document_id,
            page_start=page_start,
            page_end=page_end,
            section_path=section_path,
            scope=self._scope,
        )
        coll = self._collection_name_for_scope()

        chunks = await self._repo.scroll_document_chunks(
            document_id=params.document_id,
            user_id=self._qdrant_owner_filter_user_id(),
            collection_name=coll,
            page_start=params.page_start if params.section_path is None else None,
            page_end=params.page_end if params.section_path is None else None,
            limit=200,
        )

        if params.section_path:
            needle = params.section_path.lower()
            matched = [
                ch
                for ch in chunks
                if ch.path and needle in ch.path.lower()
            ]
            if params.page_start is not None and params.page_end is not None:
                matched = [
                    ch
                    for ch in matched
                    if ch.page is None or (params.page_start <= ch.page <= params.page_end)
                ]
            chunks = matched

        selected: list = []
        used_tokens = 0
        truncated = False
        for ch in chunks:
            toks = count_tokens(ch.content or ch.embed_text or "")
            if used_tokens + toks > params.max_tokens and selected:
                truncated = True
                break
            selected.append(ch)
            used_tokens += toks

        hydrated = await self._repo.hydrate_chunks(selected) if selected else []
        if self._scope is not None and hydrated:
            self._scope.register_chunks(hydrated)

        return ReadDocumentSectionResponse(
            document_id=params.document_id,
            page_start=params.page_start,
            page_end=params.page_end,
            section_path=params.section_path,
            chunks=hydrated,
            count=len(hydrated),
            truncated=truncated,
        )


def get_expand_context_service(
    qdrant: AsyncQdrantClient = Depends(get_qdrant_client),
    db_session: AsyncSession | None = Depends(get_optional_db_session),
    s3_service: S3StorageService = Shared(get_s3_service),
    retrieval_guardrail: RetrievalGuardrail = Shared(get_retrieval_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> DocumentRetrievalService:
    """DI provider wiring DocumentRetrievalService for Qdrant neighbor chunk expansion."""
    repo = DocumentRetrievalRepository(
        qdrant=qdrant,
        db_session=db_session,
        s3_service=s3_service,
    )
    return DocumentRetrievalService(
        repo=repo,
        retrieval_guardrail=retrieval_guardrail,
        scope=scope,
    )


def get_search_chunks_service(
    retriever: "DocumentRetriever" = Shared(get_document_retriever),
    reranker: "DocumentReranker" = Shared(get_document_reranker),
    db_session: AsyncSession | None = Depends(get_optional_db_session),
    s3_service: S3StorageService = Shared(get_s3_service),
    retrieval_guardrail: RetrievalGuardrail = Shared(get_retrieval_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> DocumentRetrievalService:
    """DI provider wiring DocumentRetrievalService for hybrid semantic chunk re-retrieval."""
    repo = DocumentRetrievalRepository(
        db_session=db_session,
        retriever=retriever,
        reranker=reranker,
        s3_service=s3_service,
    )
    return DocumentRetrievalService(
        repo=repo,
        retrieval_guardrail=retrieval_guardrail,
        scope=scope,
    )
