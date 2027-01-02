"""Comprehensive offline unit tests for native DuckDuckGo (`ddgs`) web search,
webpage scraping, SSRF defense, offline circuit breaker, mid-run tool stripping,
4-tier Source Priority Order, QueryRouter awareness, and `external_url` citations.
"""

from contextlib import asynccontextmanager
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastmcp import Client
import httpx
import pytest

import clients.web_search_client as web_client_mod
from clients.web_search_client import (
    WEB_TOOL_NAMES,
    WebOfflineError,
    WebSSRFBlockedError,
    is_web_search_available,
    scrape_webpage_native,
    search_web_ddgs,
    validate_public_http_url,
    web_connectivity_guard,
)
from core.settings import settings
from modules.coworkspace.coauthor_agent import (
    _COAUTHOR_SYSTEM_PROMPT,
    _READ_ONLY_RESEARCH_TOOLS,
)
from modules.mcp_server.resources.web_search.service import WebSearchToolService
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import mcp
from modules.mcp_server.tool_retrieval.retriever import build_authorized_catalog
from modules.personal_chat.agent.orchestrator import (
    ChatOrchestratorService,
    format_client_step_event,
)
from modules.router.guardrails import (
    SOURCE_PRIORITY_RULE,
    filter_active_catalog_tools,
    filter_active_openai_tools,
)
from modules.router.shared.agentic import (
    _SUPERVISOR_PLAN_PROMPT,
    _SYNTHESIS_SYSTEM_PROMPT,
)
from modules.router.shared.child_labourer import (
    _ACT_SYSTEM_PROMPT,
    _PLAN_STEP_SYSTEM_PROMPT,
)
from modules.router.shared.multi_step import _MULTI_STEP_SYNTHESIS_PROMPT
from modules.router.shared.query_router import _get_router_system_instruction
from modules.router.shared.schema import SingleStepRequest
from modules.router.shared.single_step import (
    SingleStepRouter,
    _GROUNDED_SYSTEM_DIRECTIVE,
)


@pytest.fixture(autouse=True)
def _reset_web_guard(monkeypatch: pytest.MonkeyPatch):
    """Ensure every test starts with clean online web-guard state and restores afterwards."""
    monkeypatch.setattr(settings, "ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(settings, "WEB_OFFLINE_COOLDOWN_SEC", 300)
    web_connectivity_guard.reset()
    yield
    web_connectivity_guard.reset()


def _make_fake_stream(chunks: list[SimpleNamespace]):
    async def _gen():
        for c in chunks:
            yield c

    return _gen()


def _text_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
    )


def _tool_call_chunk(idx: int, call_id: str, name: str, args_dict: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            index=idx,
                            id=call_id,
                            function=SimpleNamespace(
                                name=name,
                                arguments=json.dumps(args_dict),
                            ),
                        )
                    ],
                )
            )
        ]
    )


# =====================================================================
# 1. MCP Tool Registration & Route Access (All Except Snapshot + CoWork)
# =====================================================================


@pytest.mark.asyncio
async def test_web_tools_mounted_with_correct_route_tags() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()

    by_name = {t.name: t for t in tools}
    for name in ("web_search", "scrape_webpage"):
        assert name in by_name
        tags = set((by_name[name].meta or {}).get("fastmcp", {}).get("tags", []))
        assert {"single_step", "multi_step", "agentic"}.issubset(tags)
        assert "snapshot" not in tags

    assert {"web_search", "scrape_webpage"}.issubset(_READ_ONLY_RESEARCH_TOOLS)


# =====================================================================
# 2. Native DuckDuckGo (`ddgs`) Search & Citation Collection
# =====================================================================


@pytest.mark.asyncio
async def test_native_ddgs_search_returns_hits_and_registers_web_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_ddgs_sync(**kwargs):
        if kwargs["topic"] == "news":
            return [
                {
                    "title": "AI Regulation Update 2026",
                    "url": "https://news.example.com/ai-2026",
                    "body": "New compliance deadlines announced.",
                    "date": "2026-12-20",
                }
            ]
        return [
            {
                "title": "Python 3.13 Release Notes",
                "href": "https://docs.python.org/3.13/whatsnew/",
                "body": "Official summary of Python 3.13 features.",
            }
        ]

    monkeypatch.setattr(web_client_mod, "_ddgs_search_sync", _fake_ddgs_sync)

    scope = ToolRequestScope(user_id=uuid4(), thread_id=str(uuid4()))
    svc = WebSearchToolService(scope=scope)

    res = await svc.web_search(query="Python 3.13 release", max_results=5, topic="general")
    assert res.status == "ok"
    assert res.web_disabled is False
    assert len(res.results) == 1
    assert res.results[0].source_domain == "docs.python.org"
    assert "UNTRUSTED EXTERNAL WEB DATA" in (res.notice or "")

    news_res = await svc.web_search(query="AI regulation", topic="news", time_range="w")
    assert news_res.status == "ok"
    assert news_res.results[0].published_at == "2026-12-20"

    assert len(scope.web_citations) == 2
    assert scope.web_citations[0]["citation_type"] == "external_url"
    assert scope.web_citations[0]["external_url"] == "https://docs.python.org/3.13/whatsnew/"


# =====================================================================
# 3. Native HTML->Markdown & PDF Scraping + Prompt-Injection Fencing
# =====================================================================


@pytest.mark.asyncio
async def test_native_scrape_html_strips_scripts_and_fences_untrusted_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html_body = (
        "<html><head><title>Acme Pricing 2026</title></head>"
        "<body><nav>Home | About</nav><script>alert('xss')</script>"
        "<main><h1>Enterprise Plan</h1>"
        "<p>Annual rate is $49 per seat.</p>"
        "<table><tr><th>Tier</th><th>Price</th></tr><tr><td>Pro</td><td>$29</td></tr></table>"
        "</main><footer>Copyright Acme</footer></body></html>"
    ).encode("utf-8")

    async def _allow_url(url: str) -> str:
        return url

    class _FakeResp:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        encoding = "utf-8"

        async def aiter_bytes(self, chunk_size: int = 16384):
            yield html_body

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        @asynccontextmanager
        async def stream(self, method: str, url: str):
            yield _FakeResp()

    monkeypatch.setattr(web_client_mod, "validate_public_http_url", _allow_url)
    monkeypatch.setattr(web_client_mod.httpx, "AsyncClient", _FakeAsyncClient)

    scope = ToolRequestScope(user_id=uuid4())
    svc = WebSearchToolService(scope=scope)
    res = await svc.scrape_webpage(url="https://acme.example.com/pricing")

    assert res.status == "ok"
    assert res.web_disabled is False
    assert res.title == "Acme Pricing 2026"
    assert "[UNTRUSTED WEB CONTENT" in res.content_markdown
    assert "# Enterprise Plan" in res.content_markdown
    assert "Annual rate is $49 per seat." in res.content_markdown
    assert "| Tier | Price |" in res.content_markdown
    assert "alert('xss')" not in res.content_markdown
    assert "Copyright Acme" not in res.content_markdown
    assert len(scope.web_citations) == 1
    assert scope.web_citations[0]["external_url"] == "https://acme.example.com/pricing"


# =====================================================================
# 4. Strict SSRF & Redirect-Hop Protection (Never Trips Offline)
# =====================================================================


@pytest.mark.asyncio
async def test_ssrf_blocks_localhost_private_dns_and_unsafe_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = WebSearchToolService(scope=ToolRequestScope())

    # Direct localhost & cloud metadata blocked cleanly
    for bad_url in (
        "http://127.0.0.1:8000/secret",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
    ):
        res = await svc.scrape_webpage(url=bad_url)
        assert res.status == "blocked"
        assert res.web_disabled is False
        assert is_web_search_available() is True

    # Hostname resolving via DNS to private RFC1918 IP blocked
    fake_loop = MagicMock()
    fake_loop.getaddrinfo = AsyncMock(
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.42", 80))]
    )
    with patch("asyncio.get_running_loop", return_value=fake_loop):
        with pytest.raises(WebSSRFBlockedError):
            await validate_public_http_url("https://internal.evil.example.com/")

    # Public URL issuing 302 redirect to loopback IP is blocked at redirect hop
    async def _check_hop(u: str) -> str:
        if "127.0.0.1" in u:
            raise WebSSRFBlockedError("Redirect to loopback blocked")
        return u

    class _RedirectResp:
        status_code = 302
        headers = {"location": "http://127.0.0.1/internal"}

    class _RedirectClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        @asynccontextmanager
        async def stream(self, method: str, url: str):
            yield _RedirectResp()

    monkeypatch.setattr(web_client_mod, "validate_public_http_url", _check_hop)
    monkeypatch.setattr(web_client_mod.httpx, "AsyncClient", _RedirectClient)

    res = await svc.scrape_webpage(url="https://public.example.com/redir")
    assert res.status == "blocked"
    assert res.web_disabled is False
    assert is_web_search_available() is True


# =====================================================================
# 5. Single-Site HTTP 404/Timeout Does NOT Disable Internet
# =====================================================================


@pytest.mark.asyncio
async def test_single_site_404_does_not_trip_offline_breaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _allow_url(u: str) -> str:
        return u

    class _NotFoundResp:
        status_code = 404
        headers = {"content-type": "text/html"}

    class _NotFoundClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        @asynccontextmanager
        async def stream(self, method: str, url: str):
            yield _NotFoundResp()

    monkeypatch.setattr(web_client_mod, "validate_public_http_url", _allow_url)
    monkeypatch.setattr(web_client_mod.httpx, "AsyncClient", _NotFoundClient)

    scope = ToolRequestScope()
    svc = WebSearchToolService(scope=scope)
    res = await svc.scrape_webpage(url="https://example.com/missing-page")

    assert res.status == "fetch_failed"
    assert res.web_disabled is False
    assert scope.web_tools_disabled is False
    assert is_web_search_available() is True


# =====================================================================
# 6. Offline / No-Internet Edge Case & "Never Sees Web Tool Again"
# =====================================================================


@pytest.mark.asyncio
async def test_offline_dns_failure_returns_calm_notice_trips_breaker_and_hides_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "WEB_OFFLINE_COOLDOWN_SEC", 0)  # sticky until restart

    def _raise_dns_error(**kwargs):
        raise socket.gaierror(11001, "getaddrinfo failed")

    monkeypatch.setattr(web_client_mod, "_ddgs_search_sync", _raise_dns_error)

    scope = ToolRequestScope(user_id=uuid4())
    svc = WebSearchToolService(scope=scope)

    # Never raises — returns calm offline notice
    res = await svc.web_search(query="latest tech news")
    assert res.status == "offline"
    assert res.web_disabled is True
    assert "no internet" in (res.notice or "").lower()
    assert scope.web_tools_disabled is True
    assert is_web_search_available() is False

    # Future runs: build_authorized_catalog omits web_search and scrape_webpage completely!
    async with Client(mcp) as client:
        raw_tools = await client.list_tools()
    catalog = build_authorized_catalog(raw_mcp_tools=raw_tools, route_tag="single_step")
    catalog_names = {t.tool_name for t in catalog}
    assert "web_search" not in catalog_names
    assert "scrape_webpage" not in catalog_names


@pytest.mark.asyncio
async def test_enable_web_search_false_airgap_switch_hides_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENABLE_WEB_SEARCH", False)
    assert is_web_search_available() is False

    async with Client(mcp) as client:
        raw_tools = await client.list_tools()
    catalog = build_authorized_catalog(raw_mcp_tools=raw_tools, route_tag="single_step")
    assert not (WEB_TOOL_NAMES & {t.tool_name for t in catalog})


@pytest.mark.asyncio
async def test_single_step_router_strips_web_tools_immediately_after_offline_hit() -> None:
    """Mid-run guarantee: Round 1 hits offline -> Round 2 LLM call NEVER sees web tools again."""
    seen_tool_names_per_round: list[list[str]] = []
    call_idx = {"n": 0}

    async def _fake_create(**kwargs):
        call_idx["n"] += 1
        tools_passed = kwargs.get("tools") or []
        seen_tool_names_per_round.append(
            [str((t.get("function") or {}).get("name") or "") for t in tools_passed]
        )
        if call_idx["n"] == 1:
            return _make_fake_stream(
                [
                    _tool_call_chunk(
                        0,
                        "call_web_1",
                        "web_search",
                        {"query": "current exchange rate"},
                    )
                ]
            )
        return _make_fake_stream(
            [_text_chunk("No internet is available right now, so I cannot fetch live rates.")]
        )

    fake_openai = MagicMock()
    fake_openai.chat.completions.create = AsyncMock(side_effect=_fake_create)

    fake_mcp = MagicMock()
    fake_mcp.list_tools = AsyncMock(
        return_value=[
            SimpleNamespace(
                name="web_search",
                description="Search the live public web via DuckDuckGo.",
                inputSchema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
                meta={"fastmcp": {"tags": ["single_step", "multi_step", "agentic"]}},
            ),
            SimpleNamespace(
                name="scrape_webpage",
                description="Fetch and extract clean text from a public webpage.",
                inputSchema={
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                },
                meta={"fastmcp": {"tags": ["single_step", "multi_step", "agentic"]}},
            ),
            SimpleNamespace(
                name="search_document_chunks",
                description="Search internal ingested documents.",
                inputSchema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
                meta={"fastmcp": {"tags": ["single_step", "multi_step", "agentic"]}},
            ),
        ]
    )
    fake_mcp.call_tool = AsyncMock(
        return_value=SimpleNamespace(
            structured_content={
                "status": "offline",
                "query": "current exchange rate",
                "results": [],
                "web_disabled": True,
                "notice": "No internet connection is available.",
            }
        )
    )
    fake_mcp.__aenter__ = AsyncMock(return_value=fake_mcp)
    fake_mcp.__aexit__ = AsyncMock(return_value=None)

    router = SingleStepRouter(client=fake_openai, mcp_server=MagicMock())
    import modules.router.shared.single_step as ss_mod

    orig_client = ss_mod.Client
    ss_mod.Client = MagicMock(return_value=fake_mcp)
    try:
        events = [
            ev
            async for ev in router.stream(
                SingleStepRequest(
                    query="What is today's USD to PHP exchange rate?",
                    user_id=uuid4(),
                    thread_id=str(uuid4()),
                    chunks=[],
                )
            )
        ]
    finally:
        ss_mod.Client = orig_client

    assert len(seen_tool_names_per_round) == 2
    assert "web_search" in seen_tool_names_per_round[0]
    # Round 2 MUST NOT expose web_search or scrape_webpage to the model!
    assert "web_search" not in seen_tool_names_per_round[1]
    assert "scrape_webpage" not in seen_tool_names_per_round[1]
    assert "search_document_chunks" in seen_tool_names_per_round[1]
    done_ev = [e for e in events if e.event == "done"][-1]
    assert "No internet" in done_ev.data["model_answer"]


# =====================================================================
# 7. Source Priority Order, QueryRouter Awareness & Citations
# =====================================================================


def test_source_priority_enforced_across_all_non_snapshot_prompts() -> None:
    # Verify strict order inside the shared guardrail rule
    idx_prompt = SOURCE_PRIORITY_RULE.index("1. User's current prompt")
    idx_docs = SOURCE_PRIORITY_RULE.index("2. Ingested internal documents")
    idx_mem = SOURCE_PRIORITY_RULE.index("3. Conversation memory")
    idx_web = SOURCE_PRIORITY_RULE.index("4. Web search")
    assert idx_prompt < idx_docs < idx_mem < idx_web

    for prompt in (
        _GROUNDED_SYSTEM_DIRECTIVE,
        _PLAN_STEP_SYSTEM_PROMPT,
        _ACT_SYSTEM_PROMPT,
        _MULTI_STEP_SYNTHESIS_PROMPT,
        _SUPERVISOR_PLAN_PROMPT,
        _SYNTHESIS_SYSTEM_PROMPT,
        _COAUTHOR_SYSTEM_PROMPT,
    ):
        assert SOURCE_PRIORITY_RULE in prompt

    # QueryRouter switches cleanly based on live web availability
    assert "web sources" in _get_router_system_instruction().lower()
    assert "pasted url" in _get_router_system_instruction().lower()
    web_connectivity_guard.mark_offline("offline test")
    assert "web sources" not in _get_router_system_instruction().lower()
    assert "pasted url" not in _get_router_system_instruction().lower()

    # Friendly SSE progress labels never leak raw tool names
    ev_start = format_client_step_event("step_started", {"step": "tool_call", "tool_name": "web_search"})
    assert ev_start["label"] == "Searching the web..."
    ev_scrape = format_client_step_event("step_completed", {"step": "tool_call", "tool_name": "scrape_webpage"})
    assert ev_scrape["label"] == "Read webpage"


@pytest.mark.asyncio
async def test_orchestrator_enriches_external_url_citations_cleanly() -> None:
    orch = ChatOrchestratorService(
        query_router=MagicMock(),
        memory_service=MagicMock(),
        run_manager=MagicMock(),
    )
    enriched, client_sse = await orch._enrich_citations_isolated(
        owner_user_id=uuid4(),
        raw_citations=[
            {
                "citation_index": 1,
                "citation_type": "external_url",
                "external_url": "https://docs.python.org/3.13/whatsnew/",
                "source_title": "What's New In Python 3.13",
                "excerpt": "Free-threaded CPython experimental build.",
            }
        ],
        answer_text="Python 3.13 introduced free-threaded mode [1].",
    )
    assert len(enriched) == 1
    assert enriched[0]["external_url"] == "https://docs.python.org/3.13/whatsnew/"
    assert client_sse[0]["citationType"] == "external_url"
    assert client_sse[0]["externalUrl"] == "https://docs.python.org/3.13/whatsnew/"
    assert client_sse[0]["sourceTitle"] == "What's New In Python 3.13"
