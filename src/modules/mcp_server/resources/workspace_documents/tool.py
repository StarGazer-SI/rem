from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.resources.workspace_documents.schema import (
    AgentWorkspaceDocListResult,
    AgentWorkspaceDocResult,
)
from modules.mcp_server.resources.workspace_documents.service import (
    AgentWorkspaceDocumentService,
    get_agent_workspace_doc_service,
)

workspace_documents_mcp = FastMCP("workspace-documents-tools")


@workspace_documents_mcp.tool(
    version="0.2",
    title="List CoWorkspace Documents",
    name="list_workspace_documents",
    description=(
        "List all active CoWorkspace office documents (drafts, memos, reports, SOPs) "
        "belonging strictly to the current conversation so you can discover document IDs, "
        "titles, and latest revision numbers before reading or updating them."
    ),
    output_schema=AgentWorkspaceDocListResult.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def list_workspace_documents_tool(
    limit: Annotated[
        int,
        Field(
            default=20,
            ge=1,
            le=50,
            description="Maximum number of conversation drafts to return (1-50).",
        ),
    ] = 20,
    service: AgentWorkspaceDocumentService = Depends(get_agent_workspace_doc_service),
) -> AgentWorkspaceDocListResult:
    return await service.list_workspace_documents(limit=limit)


@workspace_documents_mcp.tool(
    version="0.2",
    title="Create Workspace Document",
    name="create_workspace_document",
    description=(
        "Create a new co-authored office workspace document (memo, report, guide, SOP, or "
        "specification) stored as versioned Markdown in the current conversation's CoWorkspace "
        "when drafting a deliverable meant for collaborative editing or downloadable .docx/.pdf/.md export."
    ),
    output_schema=AgentWorkspaceDocResult.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def create_workspace_document_tool(
    title: Annotated[
        str,
        Field(description="Clear document title (1-255 characters)."),
    ],
    content_markdown: Annotated[
        str,
        Field(description="Full initial Markdown content for revision v1."),
    ],
    change_summary: Annotated[
        str | None,
        Field(description="Optional short summary describing the initial draft."),
    ] = None,
    service: AgentWorkspaceDocumentService = Depends(get_agent_workspace_doc_service),
) -> AgentWorkspaceDocResult:
    return await service.create_workspace_document(
        title=title,
        content_markdown=content_markdown,
        change_summary=change_summary,
    )


@workspace_documents_mcp.tool(
    version="0.2",
    title="Read Workspace Document",
    name="read_workspace_document",
    description=(
        "Read the current or historical version of an existing co-authored CoWorkspace "
        "document in the current conversation by document_id when reviewing, editing, "
        "comparing, or building upon a previously drafted office document."
    ),
    output_schema=AgentWorkspaceDocResult.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def read_workspace_document_tool(
    document_id: Annotated[
        str,
        Field(description="UUID of the workspace document to read."),
    ],
    version: Annotated[
        int | None,
        Field(description="Optional specific revision number to inspect (defaults to latest)."),
    ] = None,
    service: AgentWorkspaceDocumentService = Depends(get_agent_workspace_doc_service),
) -> AgentWorkspaceDocResult:
    return await service.read_workspace_document(
        document_id=document_id,
        version=version,
    )


@workspace_documents_mcp.tool(
    version="0.2",
    title="Update Workspace Document",
    name="update_workspace_document",
    description=(
        "Append a new immutable Markdown revision v(N+1) to an existing co-authored "
        "CoWorkspace document in the current conversation when revising sections, "
        "incorporating feedback, or refining an active draft without overwriting earlier versions."
    ),
    output_schema=AgentWorkspaceDocResult.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def update_workspace_document_tool(
    document_id: Annotated[
        str,
        Field(description="UUID of the workspace document to revise."),
    ],
    content_markdown: Annotated[
        str,
        Field(description="Complete updated Markdown content for the new revision."),
    ],
    change_summary: Annotated[
        str | None,
        Field(description="Optional short summary describing what changed in this revision."),
    ] = None,
    service: AgentWorkspaceDocumentService = Depends(get_agent_workspace_doc_service),
) -> AgentWorkspaceDocResult:
    return await service.update_workspace_document(
        document_id=document_id,
        content_markdown=content_markdown,
        change_summary=change_summary,
    )


__all__ = ["workspace_documents_mcp"]
