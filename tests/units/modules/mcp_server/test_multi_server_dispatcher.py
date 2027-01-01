import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from fastmcp.client.transports import SSETransport, StreamableHttpTransport
import httpx
import pytest

from exceptions.app_exception import BadRequestException
from modules.mcp_server.dispatcher import (
    MultiServerMCPClient,
    build_auth_headers,
    build_external_transport,
    redact_secret_values,
)
from modules.mcp_server.model import MCPApprovalMode, MCPAuthType, MCPToolRisk, MCPTransport
from modules.mcp_server.registry.schema import ResolvedToolEntry
from modules.mcp_server.tool_retrieval.retriever import build_authorized_catalog
from modules.router.shared.schema import AgenticRequest, MultiStepRequest


def test_build_auth_headers_and_secret_redaction() -> None:
    assert build_auth_headers(auth_type=MCPAuthType.NONE, credentials={"api_key": "abc"}) == {}
    assert build_auth_headers(
        auth_type=MCPAuthType.BEARER_TOKEN,
        credentials={"bearer_token": "tok_secret_12345"},
    ) == {"Authorization": "Bearer tok_secret_12345"}
    assert build_auth_headers(
        auth_type=MCPAuthType.API_KEY,
        credentials={"api_key": "sk_live_98765"},
    ) == {"X-API-Key": "sk_live_98765"}
    assert build_auth_headers(
        auth_type=MCPAuthType.API_KEY,
        credentials={"api_key": "sk_live_98765", "header_name": "X-Jira-Key"},
    ) == {"X-Jira-Key": "sk_live_98765"}
    assert build_auth_headers(
        auth_type=MCPAuthType.OAUTH2,
        credentials={"oauth_tokens": {"access_token": "oauth_tok_abcde"}},
    ) == {"Authorization": "Bearer oauth_tok_abcde"}

    scrubbed = redact_secret_values(
        "401 Unauthorized for Bearer tok_secret_12345 on host",
        ["tok_secret_12345"],
    )
    assert "tok_secret_12345" not in scrubbed
    assert "[REDACTED]" in scrubbed


def test_build_external_transport_enforces_ssrf_and_selects_concrete_transport() -> None:
    t_sse = build_external_transport(
        transport=MCPTransport.SSE,
        endpoint_url="https://mcp.example.com/sse",
        headers={"Authorization": "Bearer tok"},
    )
    assert isinstance(t_sse, SSETransport)

    t_http = build_external_transport(
        transport=MCPTransport.STREAMABLE_HTTP,
        endpoint_url="https://mcp.example.com/mcp",
        headers={"X-API-Key": "secret"},
    )
    assert isinstance(t_http, StreamableHttpTransport)

    with pytest.raises(BadRequestException):
        build_external_transport(
            transport=MCPTransport.STREAMABLE_HTTP,
            endpoint_url="http://127.0.0.1:9000/mcp",
        )
    with pytest.raises(BadRequestException):
        build_external_transport(
            transport=MCPTransport.SSE,
            endpoint_url="http://169.254.169.254/latest/meta-data/",
        )


def test_server_credentials_excluded_from_request_serialization_and_repr() -> None:
    srv_id = uuid4()
    creds = {srv_id: {"bearer_token": "SUPER_SECRET_BEARER_999"}}
    ag = AgenticRequest(query="Check Jira", server_credentials=creds)
    ms = MultiStepRequest(query="Check Jira", server_credentials=creds)

    assert "SUPER_SECRET_BEARER_999" not in repr(ag)
    assert "SUPER_SECRET_BEARER_999" not in ag.model_dump_json()
    assert "SUPER_SECRET_BEARER_999" not in repr(ms)
    assert "SUPER_SECRET_BEARER_999" not in ms.model_dump_json()


@pytest.mark.asyncio
async def test_multi_server_dispatcher_lazy_connect_routing_collision_and_cleanup() -> None:
    internal_srv_id = uuid4()
    jira_srv_id = uuid4()
    slack_srv_id = uuid4()

    # Both Jira and Slack expose a colliding bare tool named `search`!
    resolved = [
        ResolvedToolEntry(
            tool_id=uuid4(),
            server_id=internal_srv_id,
            server_slug="builtin-mcp",
            server_name="Built-in RAG",
            transport=MCPTransport.IN_PROCESS,
            endpoint_url=None,
            auth_type=MCPAuthType.NONE,
            tool_name="search_document_chunks",
            description="Search internal docs",
            risk_level=MCPToolRisk.READ_ONLY,
            effective_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        ),
        ResolvedToolEntry(
            tool_id=uuid4(),
            server_id=jira_srv_id,
            server_slug="jira-mcp",
            server_name="Jira",
            transport=MCPTransport.STREAMABLE_HTTP,
            endpoint_url="https://mcp.jira.example.com/mcp",
            auth_type=MCPAuthType.BEARER_TOKEN,
            tool_name="search",
            description="Search Jira issues",
            risk_level=MCPToolRisk.READ_ONLY,
            effective_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        ),
        ResolvedToolEntry(
            tool_id=uuid4(),
            server_id=slack_srv_id,
            server_slug="slack-mcp",
            server_name="Slack",
            transport=MCPTransport.SSE,
            endpoint_url="https://mcp.slack.example.com/sse",
            auth_type=MCPAuthType.API_KEY,
            tool_name="search",
            description="Search Slack messages",
            risk_level=MCPToolRisk.READ_ONLY,
            effective_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        ),
    ]

    # Verify build_authorized_catalog uses identical collision namespacing!
    catalog = build_authorized_catalog(resolved_tools=resolved)
    assert {c.tool_name for c in catalog} == {
        "search_document_chunks",
        "jira-mcp__search",
        "slack-mcp__search",
    }

    opened_targets: list[tuple[str, Any]] = []
    closed_targets: list[str] = []
    called_log: list[tuple[str, str, dict]] = []

    def _fake_client_factory(target: Any):
        label = (
            "internal"
            if target == "FAKE_INTERNAL_SERVER"
            else str(getattr(target, "url", target))
        )
        headers = getattr(target, "headers", None) or {}
        opened_targets.append((label, headers))

        class _FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                closed_targets.append(label)
                return False

            async def list_tools(self):
                return []

            async def call_tool(self, name: str, args: dict):
                called_log.append((label, name, args))
                return SimpleNamespace(structured_content={"server": label, "tool": name})

        return _FakeClient()

    creds = {
        jira_srv_id: {"bearer_token": "jira_bearer_secret"},
        slack_srv_id: {"api_key": "slack_key_secret"},
    }

    async with MultiServerMCPClient(
        internal_server="FAKE_INTERNAL_SERVER",
        resolved_tools=resolved,
        server_credentials=creds,
        client_factory=_fake_client_factory,
    ) as dispatcher:
        # 1. Entering context ONLY opens internal server (lazy external connect!)
        assert [lbl for lbl, _ in opened_targets] == ["internal"]

        # 2. Built-in tool runs in-process without opening Jira or Slack
        r_int = await dispatcher.call_tool("search_document_chunks", {"query": "policy"})
        assert r_int.structured_content["server"] == "internal"
        assert len(opened_targets) == 1

        # 3. Concurrent calls to Jira open Jira ONCE (per-server asyncio.Lock) and pass remote bare 'search'
        r_j1, r_j2 = await asyncio.gather(
            dispatcher.call_tool("jira-mcp__search", {"jql": "project = OPS"}),
            dispatcher.call_tool("jira-mcp__search", {"jql": "project = ENG"}),
        )
        assert r_j1.structured_content["tool"] == "search"
        assert r_j2.structured_content["tool"] == "search"
        jira_opens = [h for lbl, h in opened_targets if "jira" in lbl]
        assert len(jira_opens) == 1
        assert jira_opens[0] == {"Authorization": "Bearer jira_bearer_secret"}

        # 4. Calling Slack opens SSE transport with X-API-Key header
        r_s = await dispatcher.call_tool("slack-mcp__search", {"query": "incident"})
        assert r_s.structured_content["tool"] == "search"
        slack_opens = [h for lbl, h in opened_targets if "slack" in lbl]
        assert len(slack_opens) == 1
        assert slack_opens[0] == {"X-API-Key": "slack_key_secret"}

    # 5. __aexit__ closed internal + both lazily opened external clients cleanly
    assert len(closed_targets) == 3


@pytest.mark.asyncio
async def test_multi_server_dispatcher_redacts_secrets_and_raises_connection_error_on_outage() -> None:
    ext_srv_id = uuid4()
    resolved = [
        ResolvedToolEntry(
            tool_id=uuid4(),
            server_id=ext_srv_id,
            server_slug="erp-mcp",
            server_name="ERP",
            transport=MCPTransport.STREAMABLE_HTTP,
            endpoint_url="https://mcp.erp.example.com/mcp",
            auth_type=MCPAuthType.BEARER_TOKEN,
            tool_name="fetch_invoices",
            description="Fetch invoices",
            risk_level=MCPToolRisk.READ_ONLY,
            effective_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        ),
    ]
    creds = {ext_srv_id: {"bearer_token": "ERP_TOP_SECRET_999"}}

    # Case A: Network outage raises ConnectionError (triggering LangGraph exact-node resume) with secret redacted
    def _outage_client_factory(target: Any):
        class _FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def call_tool(self, name: str, args: dict):
                raise httpx.ConnectError(
                    "Connect failed with Authorization: Bearer ERP_TOP_SECRET_999"
                )

        return _FakeClient()

    async with MultiServerMCPClient(
        internal_server="INTERNAL",
        resolved_tools=resolved,
        server_credentials=creds,
        client_factory=_outage_client_factory,
    ) as dispatcher:
        with pytest.raises(ConnectionError) as exc_info:
            await dispatcher.call_tool("fetch_invoices", {})
        msg = str(exc_info.value)
        assert "ERP_TOP_SECRET_999" not in msg
        assert "[REDACTED]" in msg

    # Case B: Non-connection tool error raises RuntimeError with secret redacted
    def _domain_err_client_factory(target: Any):
        class _FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def call_tool(self, name: str, args: dict):
                raise ValueError("Invalid token ERP_TOP_SECRET_999")

        return _FakeClient()

    async with MultiServerMCPClient(
        internal_server="INTERNAL",
        resolved_tools=resolved,
        server_credentials=creds,
        client_factory=_domain_err_client_factory,
    ) as dispatcher:
        with pytest.raises(RuntimeError) as exc_info:
            await dispatcher.call_tool("fetch_invoices", {})
        msg = str(exc_info.value)
        assert "ERP_TOP_SECRET_999" not in msg
        assert "[REDACTED]" in msg
