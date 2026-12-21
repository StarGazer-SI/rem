from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.resources.document_retrieval.schema import (
    DocumentOutlineResponse,
    ExpandContextResponse,
    ReadDocumentSectionResponse,
    SearchChunksResponse,
)
from modules.mcp_server.resources.document_retrieval.service import (
    DocumentRetrievalService,
    get_expand_context_service,
    get_search_chunks_service,
)

document_retrieval_mcp = FastMCP("document-retrieval-tools")


@document_retrieval_mcp.tool(
    version="0.1",
    title="Expand Chunk Context",
    name="expand_chunk_context",
    description=(
        "Fetch immediately adjacent (previous or next) sibling chunks or the parent section "
        "around a retrieved chunk_id when a passage, table, numbered list, or clause cuts off "
        "mid-section and needs surrounding document context."
    ),
    output_schema=ExpandContextResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def expand_chunk_context_tool(
    chunk_id: Annotated[
        str,
        Field(description="UUID of the chunk to expand surrounding context around."),
    ],
    include_prev: Annotated[
        bool,
        Field(description="Include the immediately preceding sibling chunk."),
    ] = True,
    include_next: Annotated[
        bool,
        Field(description="Include the immediately following sibling chunk."),
    ] = True,
    include_parent: Annotated[
        bool,
        Field(description="Include the parent section chunk if linked."),
    ] = False,
    service: DocumentRetrievalService = Depends(get_expand_context_service),
) -> ExpandContextResponse:
    return await service.expand_chunk_context(
        chunk_id=chunk_id,
        include_prev=include_prev,
        include_next=include_next,
        include_parent=include_parent,
    )


@document_retrieval_mcp.tool(
    version="0.1",
    title="Search Document Chunks",
    name="search_document_chunks",
    description=(
        "Run a targeted hybrid semantic and keyword search across the user's uploaded documents "
        "with a sharper or rephrased query to retrieve additional text, table, image, or code "
        "chunks not already in context when policies, clauses, or specific facts are missing."
    ),
    output_schema=SearchChunksResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def search_document_chunks_tool(
    rewritten_query: Annotated[
        str,
        Field(description="Focused or rephrased search query targeting missing details."),
    ],
    chunk_types: Annotated[
        list[str] | None,
        Field(description="Optional filter among: text, table, image, code."),
    ] = None,
    top_k: Annotated[
        int,
        Field(description="Maximum number of new chunks to return (capped at 6)."),
    ] = 5,
    service: DocumentRetrievalService = Depends(get_search_chunks_service),
) -> SearchChunksResponse:
    return await service.search_document_chunks(
        rewritten_query=rewritten_query,
        chunk_types=chunk_types,
        top_k=top_k,
    )


@document_retrieval_mcp.tool(
    version="0.1",
    title="Browse Document Outline",
    name="browse_document_outline",
    description=(
        "Inspect the table of contents, section headings, sheet names, chart titles, and page "
        "numbers of a specific document_id from Available Sources when semantic search returned "
        "weak or incomplete chunks and you need to locate the exact section to read."
    ),
    output_schema=DocumentOutlineResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def browse_document_outline_tool(
    document_id: Annotated[
        str,
        Field(description="UUID of a document listed in Available Sources."),
    ],
    service: DocumentRetrievalService = Depends(get_expand_context_service),
) -> DocumentOutlineResponse:
    return await service.browse_document_outline(document_id=document_id)


@document_retrieval_mcp.tool(
    version="0.1",
    title="Read Document Section",
    name="read_document_section",
    description=(
        "Read verbatim ordered chunks directly from a specific page range or section heading of "
        "a scoped document_id when vector retrieval missed details or you want to inspect the "
        "actual source section/chart directly."
    ),
    output_schema=ReadDocumentSectionResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def read_document_section_tool(
    document_id: Annotated[
        str,
        Field(description="UUID of a document listed in Available Sources."),
    ],
    page_start: Annotated[
        int | None,
        Field(description="Optional 1-based starting page or sheet number."),
    ] = None,
    page_end: Annotated[
        int | None,
        Field(description="Optional 1-based ending page or sheet number (max 10 pages per call)."),
    ] = None,
    section_path: Annotated[
        str | None,
        Field(description="Optional section heading or chart title substring to read (from outline)."),
    ] = None,
    service: DocumentRetrievalService = Depends(get_expand_context_service),
) -> ReadDocumentSectionResponse:
    return await service.read_document_section(
        document_id=document_id,
        page_start=page_start,
        page_end=page_end,
        section_path=section_path,
    )
