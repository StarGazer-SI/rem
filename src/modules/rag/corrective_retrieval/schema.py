from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from modules.rag.retriever.schema import RetrievedChunk


class SourceTableSummary(BaseModel):
    """Compact schema descriptor for an ingested spreadsheet/CSV DuckDB table."""

    sheet_name: str | None = None
    table_title: str | None = None
    duckdb_table_name: str
    row_count: int = 0
    columns: list[str] = Field(default_factory=list)


class DocumentManifestEntry(BaseModel):
    """Lightweight document catalog item injected into prompts (Manifest-CAG) & CRAG rewrites."""

    document_id: UUID
    filename: str
    file_type: str = "unknown"
    status: str = "completed"
    page_count: int | None = None
    headings: list[str] = Field(
        default_factory=list,
        description="Top unique section paths / chart titles sampled from indexed chunks.",
    )
    tables: list[SourceTableSummary] = Field(
        default_factory=list,
        description="Ingested DuckDB tables belonging to this document.",
    )


class CoWorkDraftSummary(BaseModel):
    """Compact descriptor for an active conversation-scoped CoWorkspace draft."""

    document_id: UUID
    title: str
    status: str = "draft"
    current_version: int = 1


class SourceManifest(BaseModel):
    """Compact inventory of all documents and CoWorkspace drafts scoped to the current conversation."""

    documents: list[DocumentManifestEntry] = Field(default_factory=list)
    cowork_drafts: list[CoWorkDraftSummary] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.documents and not self.cowork_drafts

    def to_prompt_block(
        self,
        *,
        max_docs: int = 12,
        include_internal_ids: bool = True,
    ) -> str:
        """Render a compact, high-signal prompt section (~40-200 tokens) for LLM/CRAG awareness.

        Pass ``include_internal_ids=False`` for tool-less final synthesis prompts so raw
        ``document_id`` UUIDs and internal DuckDB table names are never even exposed to the model.
        """
        sections: list[str] = []

        if self.documents:
            lines: list[str] = ["### Available Sources in Scope"]
            for entry in self.documents[:max_docs]:
                bits: list[str] = []
                if include_internal_ids:
                    bits.append(f"document_id={entry.document_id}")
                bits.append(f"type={entry.file_type}")
                if entry.page_count:
                    bits.append(f"pages={entry.page_count}")
                if entry.status != "completed":
                    bits.append(f"status={entry.status}")
                line = f"- **{entry.filename}** ({', '.join(bits)})"
                if entry.headings:
                    joined_h = "; ".join(entry.headings[:8])
                    line += f"\n  Sections/Charts: {joined_h}"
                if entry.tables:
                    tbl_descs = []
                    for tbl in entry.tables[:4]:
                        cols = ", ".join(tbl.columns[:10])
                        label = tbl.sheet_name or tbl.table_title or (
                            tbl.duckdb_table_name if include_internal_ids else "Table"
                        )
                        if include_internal_ids:
                            tbl_descs.append(
                                f"{label} -> `{tbl.duckdb_table_name}` ({tbl.row_count} rows; cols: {cols})"
                            )
                        else:
                            tbl_descs.append(
                                f"{label} ({tbl.row_count} rows; cols: {cols})"
                            )
                    line += "\n  Tables: " + " | ".join(tbl_descs)
                lines.append(line)
            if len(self.documents) > max_docs:
                lines.append(f"- (+{len(self.documents) - max_docs} more document(s))")
            sections.append("\n".join(lines))

        if self.cowork_drafts:
            draft_lines: list[str] = ["### Active CoWorkspace Drafts (This Conversation)"]
            for draft in self.cowork_drafts[:8]:
                if include_internal_ids:
                    draft_lines.append(
                        f"- **{draft.title}** (document_id={draft.document_id}, "
                        f"version=v{draft.current_version}, status={draft.status})"
                    )
                else:
                    draft_lines.append(
                        f"- **{draft.title}** (version=v{draft.current_version}, status={draft.status})"
                    )
            if len(self.cowork_drafts) > 8:
                draft_lines.append(
                    f"- (+{len(self.cowork_drafts) - 8} more draft(s))"
                )
            sections.append("\n".join(draft_lines))

        return "\n\n".join(sections)


class CRAGRewriteDecision(BaseModel):
    """Structured output from the fast CRAG query-correction classifier/rewriter."""

    source_match_likely: bool = Field(
        default=True,
        description=(
            "True when at least one document/section/table in Available Sources plausibly "
            "contains information relevant to the user's question; False if completely off-topic."
        ),
    )
    rewritten_queries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 sharpened, domain-grounded hybrid search queries using real source terms.",
    )
    reason: str = Field(
        default="",
        description="Brief internal rationale explaining the rewrite or off-topic verdict.",
    )


class CorrectiveRetrievalResult(BaseModel):
    """Outcome of a bounded CRAG retrieval & correction pass."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    grade: Literal["high", "corrected", "ambiguous", "empty", "off_topic"] = "empty"
    rewrites_used: int = Field(default=0, ge=0)
    rewritten_queries: list[str] = Field(default_factory=list)
    source_match_likely: bool = True
    manifest: SourceManifest = Field(default_factory=SourceManifest)
