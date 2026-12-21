from pydantic import BaseModel, Field


class AgentWorkspaceDocSummary(BaseModel):
    """Compact summary entry for a conversation-scoped CoWorkspace draft."""

    document_id: str = Field(description="UUID of the CoWorkspace document.")
    title: str = Field(description="Document title.")
    doc_type: str = Field(description="Document type (document, report, spreadsheet_spec, code).")
    status: str = Field(description="Document lifecycle status (draft, finalized, archived).")
    current_version: int = Field(description="Latest immutable revision number.")
    updated_at: str = Field(description="ISO-8601 UTC timestamp of the last edit.")


class AgentWorkspaceDocListResult(BaseModel):
    """Compact list of CoWorkspace documents scoped to the current conversation."""

    conversation_id: str = Field(description="UUID of the active conversation.")
    documents: list[AgentWorkspaceDocSummary] = Field(
        default_factory=list,
        description="CoWorkspace drafts belonging strictly to this conversation.",
    )
    total: int = Field(default=0, description="Total number of drafts in this conversation.")


class AgentWorkspaceDocResult(BaseModel):
    """Compact LLM-safe payload returned by MCP workspace document tools."""

    document_id: str = Field(description="UUID of the workspace document.")
    title: str = Field(description="Document title.")
    version_number: int = Field(description="Active or requested revision number.")
    status: str = Field(description="Document lifecycle status (draft, finalized, etc.).")
    deduplicated: bool = Field(
        default=False,
        description="True when update content matched the latest revision hash.",
    )
    content_markdown: str = Field(
        default="",
        description="Markdown content of the document (populated on read, truncated if oversized).",
    )
    notice: str | None = Field(
        default=None,
        description="Optional status or truncation note.",
    )


__all__ = [
    "AgentWorkspaceDocListResult",
    "AgentWorkspaceDocResult",
    "AgentWorkspaceDocSummary",
]
