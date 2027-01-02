from collections.abc import Iterable
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from modules.rag.retriever.schema import RetrievedChunk


class ToolRequestScope(BaseModel):
    """Per-request security, offline circuit-breaker, and deduplication scope shared with MCP tool services."""

    scope_type: Literal["personal", "workspace"] = Field(
        default="personal",
        description="Tenant isolation mode: personal user chat or shared workspace channel.",
    )
    user_id: UUID | None = Field(
        default=None,
        description="Acting/owning user ID used to scope document retrieval and tool execution.",
    )
    workspace_id: UUID | None = Field(
        default=None,
        description="Owning workspace UUID when executing inside a Workspace Chat channel/thread.",
    )
    channel_id: UUID | None = Field(
        default=None,
        description="Owning workspace channel UUID when executing inside a Workspace Chat channel/thread.",
    )
    thread_id: str | None = Field(
        default=None,
        description="Active conversation/channel/thread ID used to isolate turn memory lookups.",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description="Optional document ID allowlist enforced during retrieval expansion.",
    )
    allowed_asset_keys: set[str] = Field(
        default_factory=set,
        description="S3 asset keys present in active chunks that vision inspection may access.",
    )
    seen_chunk_ids: set[UUID] = Field(
        default_factory=set,
        description="Chunk IDs already shown to the model so re-retrieval avoids duplicates.",
    )
    registered_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Ordered deduplicated chunks discovered across initial retrieval and MCP tool calls.",
    )
    web_tools_disabled: bool = Field(
        default=False,
        description=(
            "Flipped to True immediately when offline/no-internet is detected during this run, "
            "instructing active router/agent loops to strip web tools from subsequent model calls."
        ),
    )
    web_citations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Deduplicated external web sources gathered via web_search / scrape_webpage.",
    )

    def register_chunks(self, chunks: Iterable[RetrievedChunk]) -> None:
        """Record newly surfaced chunks and any S3 image asset keys they reference."""
        existing_ids = {c.chunk_id for c in self.registered_chunks}
        for chunk in chunks:
            self.seen_chunk_ids.add(chunk.chunk_id)
            if chunk.chunk_id not in existing_ids:
                self.registered_chunks.append(chunk)
                existing_ids.add(chunk.chunk_id)
            if (
                chunk.asset_metadata is not None
                and chunk.asset_metadata.asset_key
                and chunk.asset_metadata.asset_key.startswith("s3://")
            ):
                self.allowed_asset_keys.add(chunk.asset_metadata.asset_key)

    def register_web_citation(
        self,
        *,
        url: str,
        title: str,
        excerpt: str | None = None,
    ) -> None:
        """Record a deduplicated external web source for downstream `external_url` citation emission."""
        cleaned_url = (url or "").strip()
        if not cleaned_url:
            return
        normalized = cleaned_url.rstrip("/").lower()
        for existing in self.web_citations:
            if str(existing.get("external_url") or "").rstrip("/").lower() == normalized:
                if excerpt and not existing.get("excerpt"):
                    existing["excerpt"] = excerpt.strip()[:800]
                return
        self.web_citations.append(
            {
                "citation_type": "external_url",
                "external_url": cleaned_url,
                "source_title": (title or cleaned_url).strip()[:240],
                "excerpt": (excerpt or "").strip()[:800] or None,
            }
        )
