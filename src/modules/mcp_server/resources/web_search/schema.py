from typing import Literal

from pydantic import BaseModel, Field


class WebSearchResultItem(BaseModel):
    """Compact LLM-safe web search result entry."""

    title: str = Field(description="Page or article title.")
    url: str = Field(description="Direct public HTTP/HTTPS URL.")
    source_domain: str = Field(default="", description="Publisher hostname.")
    snippet: str = Field(default="", description="Short search excerpt.")
    published_at: str | None = Field(
        default=None,
        description="Optional publication date/timestamp (primarily populated for news).",
    )


class WebSearchResponse(BaseModel):
    """Structured non-raising response returned by `web_search`."""

    status: Literal["ok", "offline", "rate_limited", "error"] = Field(
        description="Outcome status ('offline' means no internet; do not call web tools again)."
    )
    query: str = Field(description="Executed search query.")
    results: list[WebSearchResultItem] = Field(
        default_factory=list,
        description="Matched public web results (lowest priority vs. prompt, RAG docs, and memory).",
    )
    web_disabled: bool = Field(
        default=False,
        description="True when internet is unavailable and web tools have been disabled.",
    )
    notice: str | None = Field(
        default=None,
        description="Operational or untrusted-content framing notice.",
    )


class WebScrapeResponse(BaseModel):
    """Structured non-raising response returned by `scrape_webpage`."""

    status: Literal["ok", "offline", "blocked", "fetch_failed"] = Field(
        description="Outcome status ('offline' means no internet; 'blocked' means SSRF-blocked)."
    )
    url: str = Field(description="Requested URL.")
    final_url: str = Field(default="", description="Final resolved URL after safe redirects.")
    title: str = Field(default="", description="Extracted document or webpage title.")
    content_markdown: str = Field(
        default="",
        description="Untrusted extracted Markdown/text content wrapped with anti-injection fencing.",
    )
    truncated: bool = Field(
        default=False,
        description="True when the webpage exceeded the character budget and was truncated.",
    )
    web_disabled: bool = Field(
        default=False,
        description="True when internet is unavailable and web tools have been disabled.",
    )
    notice: str | None = Field(
        default=None,
        description="Operational or error explanation.",
    )


__all__ = [
    "WebScrapeResponse",
    "WebSearchResponse",
    "WebSearchResultItem",
]
