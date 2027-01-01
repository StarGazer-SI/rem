from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID

from fastmcp import Client
from fastmcp.client.transports import SSETransport, StreamableHttpTransport
import httpx
from loguru import logger

from modules.mcp_server.crypto import validate_mcp_endpoint_url
from modules.mcp_server.model import MCPAuthType, MCPTransport

if TYPE_CHECKING:
    from modules.mcp_server.registry.schema import ResolvedToolEntry

_RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504})


def build_auth_headers(
    *,
    auth_type: MCPAuthType,
    credentials: dict[str, Any] | None,
) -> dict[str, str]:
    """Translate decrypted per-user MCP credentials into outbound HTTP headers.

    Returned headers stay strictly in RAM for the duration of the outbound client
    and MUST NEVER be persisted to checkpoints, logs, or step traces.
    """
    if not credentials or auth_type == MCPAuthType.NONE:
        return {}

    if auth_type == MCPAuthType.BEARER_TOKEN:
        token = str(
            credentials.get("bearer_token")
            or credentials.get("token")
            or ""
        ).strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    if auth_type == MCPAuthType.API_KEY:
        api_key = str(credentials.get("api_key") or "").strip()
        if not api_key:
            return {}
        header_name = str(credentials.get("header_name") or "X-API-Key").strip() or "X-API-Key"
        return {header_name: api_key}

    if auth_type == MCPAuthType.OAUTH2:
        oauth_blob = credentials.get("oauth_tokens")
        access_token = ""
        if isinstance(oauth_blob, dict):
            access_token = str(oauth_blob.get("access_token") or "").strip()
        if not access_token:
            access_token = str(credentials.get("access_token") or "").strip()
        return {"Authorization": f"Bearer {access_token}"} if access_token else {}

    return {}


def extract_secret_strings(credentials: dict[str, Any] | None) -> list[str]:
    """Collect plaintext secret values from a credential payload for error-message redaction."""
    if not credentials:
        return []
    found: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)
        elif isinstance(obj, str):
            val = obj.strip()
            if len(val) >= 4:
                found.append(val)

    _walk(credentials)
    return found


def redact_secret_values(text: str, secrets: Iterable[str]) -> str:
    """Scrub any plaintext credential strings that may appear in transport error messages."""
    redacted = text
    for secret in secrets:
        if secret and len(secret) >= 4 and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def build_external_transport(
    *,
    transport: MCPTransport,
    endpoint_url: str,
    headers: dict[str, str] | None = None,
) -> SSETransport | StreamableHttpTransport:
    """Re-validate SSRF guardrails and build a concrete FastMCP HTTP/SSE transport."""
    safe_url = validate_mcp_endpoint_url(endpoint_url)
    clean_headers = dict(headers) if headers else None

    if transport == MCPTransport.SSE:
        return SSETransport(url=safe_url, headers=clean_headers)
    if transport == MCPTransport.STREAMABLE_HTTP:
        return StreamableHttpTransport(url=safe_url, headers=clean_headers)
    raise ValueError(f"Unsupported external MCP transport: {transport.value}")


@dataclass(slots=True)
class ExternalServerTarget:
    """In-memory runtime connection spec for one authorized external MCP server."""

    server_id: UUID
    server_slug: str
    transport: MCPTransport
    endpoint_url: str
    auth_type: MCPAuthType = MCPAuthType.NONE
    auth_headers: dict[str, str] = field(default_factory=dict, repr=False)
    secret_values: list[str] = field(default_factory=list, repr=False)


@dataclass(slots=True)
class _ToolRoute:
    """Resolved runtime dispatch entry for a single tool name."""

    dispatch_name: str
    remote_tool_name: str
    is_internal: bool
    server_target: ExternalServerTarget | None = None


def _is_connection_outage_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            ConnectionError,
            OSError,
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
            httpx.NetworkError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = getattr(exc.response, "status_code", None)
        if status_code in _RETRYABLE_HTTP_STATUS_CODES:
            return True
    return False


class MultiServerMCPClient:
    """Drop-in `fastmcp.Client`-compatible multiplexer for internal + external MCP servers.

    Design guarantees:
    1. Built-in `in_process` tools (`mcp`) keep zero-network in-process execution.
    2. External `http_sse` / `streamable_http` servers are opened **lazily** on first
       `call_tool()` with SSRF re-validation and per-user decrypted auth headers.
    3. Parallel `Send()` `ChildLabourer` workers share one per-server `asyncio.Lock` so
       each external server is dialed at most once per run and closed cleanly in `__aexit__`.
    4. Plaintext secrets are scrubbed from every error message, and external connection
       outages raise `ConnectionError` so LangGraph checkpoints allow exact-node resume.
    """

    def __init__(
        self,
        *,
        internal_server: Any,
        resolved_tools: Sequence[Any] | None = None,
        server_credentials: dict[UUID, dict[str, Any]] | None = None,
        client_factory: Any = Client,
    ) -> None:
        self._internal_server = internal_server
        self._client_factory = client_factory
        self._exit_stack: AsyncExitStack | None = None
        self._internal_client: Any | None = None
        self._external_clients: dict[UUID, Any] = {}
        self._external_locks: dict[UUID, asyncio.Lock] = {}

        self._server_targets: dict[UUID, ExternalServerTarget] = {}
        self._tool_routes: dict[str, _ToolRoute] = {}
        self._all_secrets: list[str] = []

        self._build_routing_table(
            resolved_tools=resolved_tools or (),
            server_credentials=server_credentials or {},
        )

    def _build_routing_table(
        self,
        *,
        resolved_tools: Sequence[Any],
        server_credentials: dict[UUID, dict[str, Any]],
    ) -> None:
        # Count occurrences of each bare tool_name to detect cross-server collisions
        name_counts: dict[str, int] = {}
        from modules.mcp_server.registry.schema import ResolvedToolEntry

        entries: list[ResolvedToolEntry] = [
            t for t in resolved_tools if isinstance(t, ResolvedToolEntry)
        ]
        for entry in entries:
            name_counts[entry.tool_name] = name_counts.get(entry.tool_name, 0) + 1

        for entry in entries:
            is_internal = entry.transport == MCPTransport.IN_PROCESS
            target: ExternalServerTarget | None = None

            if not is_internal:
                if not entry.endpoint_url:
                    continue
                target = self._server_targets.get(entry.server_id)
                if target is None:
                    creds = server_credentials.get(entry.server_id)
                    headers = build_auth_headers(
                        auth_type=entry.auth_type,
                        credentials=creds,
                    )
                    secrets = extract_secret_strings(creds)
                    self._all_secrets.extend(secrets)
                    target = ExternalServerTarget(
                        server_id=entry.server_id,
                        server_slug=entry.server_slug,
                        transport=entry.transport,
                        endpoint_url=entry.endpoint_url,
                        auth_type=entry.auth_type,
                        auth_headers=headers,
                        secret_values=secrets,
                    )
                    self._server_targets[entry.server_id] = target
                    self._external_locks[entry.server_id] = asyncio.Lock()

            # Register primary bare name when unique; always allow namespaced alias on collision
            bare_name = entry.tool_name
            if not is_internal and name_counts.get(bare_name, 0) > 1:
                dispatch_name = f"{entry.server_slug}__{bare_name}"
            else:
                dispatch_name = bare_name

            route = _ToolRoute(
                dispatch_name=dispatch_name,
                remote_tool_name=bare_name,
                is_internal=is_internal,
                server_target=target,
            )
            self._tool_routes[dispatch_name] = route
            # Also register namespaced alias so explicit slug-prefixed calls always resolve
            if not is_internal:
                self._tool_routes.setdefault(
                    f"{entry.server_slug}__{bare_name}",
                    route,
                )

    @property
    def external_server_ids(self) -> set[UUID]:
        return set(self._server_targets.keys())

    async def __aenter__(self) -> "MultiServerMCPClient":
        self._exit_stack = AsyncExitStack()
        await self._exit_stack.__aenter__()
        # Open the zero-network in-process built-in server immediately so list_tools() works
        self._internal_client = await self._exit_stack.enter_async_context(
            self._client_factory(self._internal_server)
        )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        stack = self._exit_stack
        self._exit_stack = None
        self._internal_client = None
        self._external_clients.clear()
        if stack is not None:
            return bool(await stack.__aexit__(exc_type, exc, tb))
        return False

    async def list_tools(self) -> list[Any]:
        """List built-in in-process tools (external tools come from pre-resolved DB catalog)."""
        if self._internal_client is None:
            raise RuntimeError("MultiServerMCPClient must be entered via 'async with'.")
        return await self._internal_client.list_tools()

    async def _get_or_open_external_client(
        self,
        target: ExternalServerTarget,
    ) -> Any:
        existing = self._external_clients.get(target.server_id)
        if existing is not None:
            return existing

        lock = self._external_locks.setdefault(target.server_id, asyncio.Lock())
        async with lock:
            existing = self._external_clients.get(target.server_id)
            if existing is not None:
                return existing

            if self._exit_stack is None:
                raise RuntimeError("MultiServerMCPClient must be entered via 'async with'.")

            # Re-validate SSRF guardrails right before dialing the external MCP server
            transport = build_external_transport(
                transport=target.transport,
                endpoint_url=target.endpoint_url,
                headers=target.auth_headers,
            )
            logger.info(
                "Opening lazy outbound MCP client for server='{}' (transport={}).",
                target.server_slug,
                target.transport.value,
            )
            client = await self._exit_stack.enter_async_context(
                self._client_factory(transport)
            )
            self._external_clients[target.server_id] = client
            return client

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        """Route `call_tool` to either built-in in-process `mcp` or lazy external MCP server."""
        if self._internal_client is None:
            raise RuntimeError("MultiServerMCPClient must be entered via 'async with'.")

        args = arguments or {}
        route = self._tool_routes.get(tool_name)

        if route is None or route.is_internal or route.server_target is None:
            remote_name = route.remote_tool_name if route is not None else tool_name
            return await self._internal_client.call_tool(remote_name, args)

        target = route.server_target
        secrets = target.secret_values or self._all_secrets
        try:
            ext_client = await self._get_or_open_external_client(target)
            return await ext_client.call_tool(route.remote_tool_name, args)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe_msg = redact_secret_values(str(exc) or type(exc).__name__, secrets)
            if _is_connection_outage_error(exc):
                raise ConnectionError(
                    f"External MCP server '{target.server_slug}' unreachable: {safe_msg}"
                ) from None
            raise RuntimeError(
                f"External MCP tool '{route.remote_tool_name}' on '{target.server_slug}' failed: {safe_msg}"
            ) from None


__all__ = [
    "ExternalServerTarget",
    "MultiServerMCPClient",
    "build_auth_headers",
    "build_external_transport",
    "extract_secret_strings",
    "redact_secret_values",
]
