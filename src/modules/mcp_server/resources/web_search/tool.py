from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.resources.web_search.schema import (
    WebScrapeResponse,
    WebSearchResponse,
)
from modules.mcp_server.resources.web_search.service import (
    WebSearchToolService,
    get_web_search_tool_service,
)

web_search_mcp = FastMCP("web-search-tools")


@web_search_mcp.tool(
    version="0.1",
    title="Native Web Search",
    name="web_search",
    description=(
        "Search the live public web or recent news via DuckDuckGo for up-to-date external facts, "
        "current events, public documentation, or market updates when the user's current prompt, "
        "ingested internal documents, and conversation memory do not already answer the question. "
        "Lowest source priority—never overrides internal documents or user-stated truths."
    ),
    output_schema=WebSearchResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def web_search_tool(
    query: Annotated[
        str,
        Field(description="Concise web search query (e.g., 'Python 3.13 release date')."),
    ],
    max_results: Annotated[
        int,
        Field(
            default=5,
            ge=1,
            le=10,
            description="Number of web results to return (1-10, default 5).",
        ),
    ] = 5,
    topic: Annotated[
        Literal["general", "news"],
        Field(
            default="general",
            description="Use 'news' for breaking/recent news coverage or 'general' for standard web search.",
        ),
    ] = "general",
    time_range: Annotated[
        Literal["d", "w", "m", "y"] | None,
        Field(
            default=None,
            description="Optional recency filter: 'd' (past day), 'w' (past week), 'm' (past month), 'y' (past year).",
        ),
    ] = None,
    service: WebSearchToolService = Depends(get_web_search_tool_service),
) -> WebSearchResponse:
    return await service.web_search(
        query=query,
        max_results=max_results,
        topic=topic,
        time_range=time_range,
    )


@web_search_mcp.tool(
    version="0.1",
    title="Scrape Webpage",
    name="scrape_webpage",
    description=(
        "Fetch and extract clean readable Markdown text from a specific public HTTP/HTTPS webpage "
        "or public PDF URL—either a URL pasted directly by the user or a promising link returned "
        "by `web_search`—when full page details are needed beyond search snippets."
    ),
    output_schema=WebScrapeResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def scrape_webpage_tool(
    url: Annotated[
        str,
        Field(description="Full public http:// or https:// URL to fetch and read."),
    ],
    max_chars: Annotated[
        int,
        Field(
            default=12_000,
            ge=500,
            le=12_000,
            description="Maximum extracted characters to return (500-12000).",
        ),
    ] = 12_000,
    service: WebSearchToolService = Depends(get_web_search_tool_service),
) -> WebScrapeResponse:
    return await service.scrape_webpage(
        url=url,
        max_chars=max_chars,
    )


__all__ = ["web_search_mcp"]
