"""Offline unit tests for MCP Admin Registry, RBAC Gating, Encryption, SSRF & User Connections."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from pydantic import SecretStr

from exceptions.app_exception import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    InternalServerException,
    NotFoundException,
)
from modules.mcp_server.crypto import MCPCredentialCipher, validate_mcp_endpoint_url
from modules.mcp_server.model import (
    MCPAccessScope,
    MCPApprovalMode,
    MCPAuthType,
    MCPConnectionStatus,
    MCPServerType,
    MCPToolRisk,
    MCPTransport,
)
from modules.mcp_server.registry.router import router as mcp_registry_router
from modules.mcp_server.registry.schema import (
    CreateMCPConnectionRequest,
    CreateMCPServerRequest,
    UpdateMCPToolRequest,
    UpsertMCPAssignmentsRequest,
    UpsertUserToolPolicyRequest,
    UserMCPConnectionResponse,
)
from modules.mcp_server.registry.service import (
    BUILTIN_MCP_SLUG,
    MCPRegistryService,
    humanize_tool_name,
)
from modules.personal_chat.agent.schema import AgentStepResponse, HILApprovalResponse
from shares.rbac_enums import RoleName, SystemPermission


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_perm(code: str, perm_id: UUID | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=perm_id or uuid4(), code=code)


def _make_tool(
    *,
    server_id: UUID,
    tool_name: str,
    display_name: str | None = None,
    risk_level: MCPToolRisk = MCPToolRisk.READ_ONLY,
    default_approval_mode: MCPApprovalMode = MCPApprovalMode.AUTO_APPROVE,
    required_permission: SimpleNamespace | None = None,
    access_scope: MCPAccessScope = MCPAccessScope.SHARED_DEFAULT,
    is_enabled_globally: bool = True,
    assignments: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    ts = _now()
    return SimpleNamespace(
        id=uuid4(),
        server_id=server_id,
        tool_name=tool_name,
        display_name=display_name or humanize_tool_name(tool_name),
        description=f"Tool {humanize_tool_name(tool_name)}",
        input_schema={"type": "object", "properties": {}},
        risk_level=risk_level,
        default_approval_mode=default_approval_mode,
        required_permission_id=required_permission.id if required_permission else None,
        required_permission=required_permission,
        access_scope=access_scope,
        assignments=assignments if assignments is not None else [],
        is_enabled_globally=is_enabled_globally,
        created_at=ts,
        updated_at=ts,
    )


def _make_server(
    *,
    slug: str,
    name: str,
    server_type: MCPServerType = MCPServerType.PROVIDER,
    transport: MCPTransport = MCPTransport.STREAMABLE_HTTP,
    endpoint_url: str | None = "https://mcp.example.com/sse",
    auth_type: MCPAuthType = MCPAuthType.API_KEY,
    required_permission: SimpleNamespace | None = None,
    access_scope: MCPAccessScope = MCPAccessScope.SHARED_DEFAULT,
    is_active: bool = True,
    tools: list[SimpleNamespace] | None = None,
    assignments: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    ts = _now()
    return SimpleNamespace(
        id=uuid4(),
        slug=slug,
        name=name,
        description=f"{name} server",
        server_type=server_type,
        transport=transport,
        endpoint_url=endpoint_url,
        auth_type=auth_type,
        oauth_config_json=None,
        required_permission_id=required_permission.id if required_permission else None,
        required_permission=required_permission,
        registered_by_user_id=uuid4(),
        access_scope=access_scope,
        assignments=assignments if assignments is not None else [],
        is_active=is_active,
        last_synced_at=ts,
        tools=tools if tools is not None else [],
        created_at=ts,
        updated_at=ts,
    )


def _make_connection(
    *,
    user_id: UUID,
    server: SimpleNamespace,
    status: MCPConnectionStatus = MCPConnectionStatus.CONNECTED,
    is_enabled: bool = True,
    encrypted_credentials: bytes | None = None,
    key_version: str = "v1",
    tool_policies: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    ts = _now()
    return SimpleNamespace(
        id=uuid4(),
        user_id=user_id,
        server_id=server.id,
        server=server,
        status=status,
        is_enabled=is_enabled,
        encrypted_credentials=encrypted_credentials,
        key_version=key_version,
        token_expires_at=None,
        external_account_label="work@example.com",
        last_used_at=None,
        tool_policies=tool_policies if tool_policies is not None else [],
        created_at=ts,
        updated_at=ts,
    )


def _make_policy(
    *,
    user_id: UUID,
    connection_id: UUID,
    tool: SimpleNamespace,
    is_enabled: bool = True,
    approval_mode: MCPApprovalMode = MCPApprovalMode.AUTO_APPROVE,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        user_id=user_id,
        connection_id=connection_id,
        tool_id=tool.id,
        tool=tool,
        is_enabled=is_enabled,
        approval_mode=approval_mode,
        updated_at=_now(),
    )


def _make_mock_repo() -> MagicMock:
    repo = MagicMock()
    repo.db = MagicMock()
    repo.db.commit = AsyncMock()
    repo.db.rollback = AsyncMock()
    repo.db.refresh = AsyncMock()
    repo.get_server_by_slug = AsyncMock(return_value=None)
    repo.get_server_by_id = AsyncMock(return_value=None)
    repo.get_permission_by_id = AsyncMock(return_value=None)
    repo.create_server = AsyncMock()
    repo.list_servers = AsyncMock(return_value=[])
    repo.upsert_synced_tools = AsyncMock(return_value=[])
    repo.get_tool_by_id = AsyncMock(return_value=None)
    repo.update_tool = AsyncMock()
    repo.list_user_connections = AsyncMock(return_value=[])
    repo.get_user_connection_by_server = AsyncMock(return_value=None)
    repo.get_user_connection_by_id = AsyncMock(return_value=None)
    repo.create_user_connection = AsyncMock()
    repo.upsert_user_tool_policy = AsyncMock()
    repo.get_user_tool_policy = AsyncMock(return_value=None)
    repo.get_existing_user_ids = AsyncMock(return_value=set())
    repo.get_existing_role_ids = AsyncMock(return_value=set())
    repo.list_user_role_ids = AsyncMock(return_value=set())
    repo.list_effective_assignments_for_user = AsyncMock(return_value=(set(), set()))
    repo.list_server_assignments = AsyncMock(return_value=[])
    repo.upsert_server_assignments = AsyncMock(return_value=[])
    repo.get_server_assignment_by_id = AsyncMock(return_value=None)
    repo.delete_server_assignment = AsyncMock()
    repo.list_tool_assignments = AsyncMock(return_value=[])
    repo.upsert_tool_assignments = AsyncMock(return_value=[])
    repo.get_tool_assignment_by_id = AsyncMock(return_value=None)
    repo.delete_tool_assignment = AsyncMock()
    return repo


def _make_rbac_service(
    *,
    roles: list[str] | None = None,
    permissions: list[str] | None = None,
) -> MagicMock:
    rbac = MagicMock()
    rbac.get_or_cache_user_permissions = AsyncMock(
        return_value=SimpleNamespace(
            roles=roles if roles is not None else [RoleName.STAFF_USER.value],
            permissions=permissions if permissions is not None else [],
        )
    )
    return rbac


# =====================================================================
# 1. OpenAPI Route Registration, BaseSchema camelCase & Zero Secret Leaks
# =====================================================================


def test_openapi_routes_and_zero_secret_fields_in_responses() -> None:
    app = FastAPI()
    app.include_router(mcp_registry_router)

    schema = app.openapi()
    paths = set(schema["paths"].keys())

    expected_paths = {
        "/api/private/admin/mcp/servers",
        "/api/private/admin/mcp/servers/{server_id}",
        "/api/private/admin/mcp/servers/{server_id}/sync-tools",
        "/api/private/admin/mcp/servers/{server_id}/assignments",
        "/api/private/admin/mcp/servers/{server_id}/assignments/{assignment_id}",
        "/api/private/admin/mcp/tools/{tool_id}",
        "/api/private/admin/mcp/tools/{tool_id}/assignments",
        "/api/private/admin/mcp/tools/{tool_id}/assignments/{assignment_id}",
        "/api/private/mcp/catalog",
        "/api/private/mcp/connections",
        "/api/private/mcp/connections/{connection_id}",
        "/api/private/mcp/connections/{connection_id}/policies/{tool_id}",
    }
    assert expected_paths.issubset(paths)

    # Verify UserMCPConnectionResponse uses camelCase and exposes zero secret fields
    conn_schema = schema["components"]["schemas"]["UserMCPConnectionResponse"]
    props = set(conn_schema["properties"].keys())
    assert "hasCredentials" in props
    assert "serverSlug" in props
    assert "toolPolicies" in props
    forbidden_secret_fields = {
        "encryptedCredentials",
        "encrypted_credentials",
        "apiKey",
        "api_key",
        "bearerToken",
        "bearer_token",
        "oauthTokens",
        "oauth_tokens",
    }
    assert props.isdisjoint(forbidden_secret_fields)

    # Verify client-facing MCP & Agent DTOs NEVER expose raw internal tool_name / toolName
    tool_props = set(schema["components"]["schemas"]["MCPToolResponse"]["properties"].keys())
    assert "displayName" in tool_props
    assert "accessScope" in tool_props
    assert "toolName" not in tool_props
    assert "tool_name" not in tool_props

    policy_props = set(
        schema["components"]["schemas"]["UserToolPolicyResponse"]["properties"].keys()
    )
    assert "displayName" in policy_props
    assert "toolName" not in policy_props
    assert "tool_name" not in policy_props

    step_props = set(AgentStepResponse.model_json_schema(by_alias=True)["properties"].keys())
    assert "toolDisplayName" in step_props
    assert "toolName" not in step_props
    assert "tool_name" not in step_props

    hil_props = set(HILApprovalResponse.model_json_schema(by_alias=True)["properties"].keys())
    assert "toolDisplayName" in hil_props
    assert "toolName" not in hil_props
    assert "tool_name" not in hil_props


# =====================================================================
# 2. Credential Encryption Round-Trip (Fernet)
# =====================================================================


def test_credential_cipher_roundtrip_and_failure_modes() -> None:
    key = Fernet.generate_key().decode("utf-8")
    cipher = MCPCredentialCipher(encryption_key=key, key_version="v2")

    secret = {"api_key": "sk-live-secret-12345", "workspace": "acme"}
    ciphertext, version = cipher.encrypt_credentials(secret)

    assert version == "v2"
    assert isinstance(ciphertext, bytes)
    assert b"sk-live-secret-12345" not in ciphertext
    assert cipher.decrypt_credentials(ciphertext) == secret

    # Tampered ciphertext fails safely
    tampered = ciphertext[:-4] + b"AAAA"
    with pytest.raises(InternalServerException) as exc_info:
        cipher.decrypt_credentials(tampered)
    assert exc_info.value.error_code == "MCP_CREDENTIAL_DECRYPT_FAILED"

    # Wrong key fails safely
    other_cipher = MCPCredentialCipher(
        encryption_key=Fernet.generate_key().decode("utf-8"),
        key_version="v2",
    )
    with pytest.raises(InternalServerException):
        other_cipher.decrypt_credentials(ciphertext)

    # Missing key raises explicit error
    missing_cipher = MCPCredentialCipher(encryption_key="", key_version="v1")
    with pytest.raises(InternalServerException) as missing_exc:
        missing_cipher.encrypt_credentials(secret)
    assert missing_exc.value.error_code == "MCP_ENCRYPTION_KEY_MISSING"


# =====================================================================
# 3. SSRF Validation
# =====================================================================


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://localhost:8080/mcp",
        "http://127.0.0.1:9000/sse",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5:8000/mcp",
        "http://192.168.1.50/mcp",
        "http://172.16.0.10/mcp",
        "http://service.internal/mcp",
        "http://printer.local/mcp",
        "ftp://mcp.example.com/sse",
        "https://user:pass@mcp.example.com/sse",
    ],
)
def test_ssrf_blocks_unsafe_mcp_endpoints(bad_url: str) -> None:
    with pytest.raises(BadRequestException):
        validate_mcp_endpoint_url(bad_url, allowed_hosts_raw="")


def test_ssrf_allows_public_and_explicitly_allowlisted_hosts() -> None:
    assert (
        validate_mcp_endpoint_url("https://mcp.example.com/sse", allowed_hosts_raw="")
        == "https://mcp.example.com/sse"
    )
    assert (
        validate_mcp_endpoint_url(
            "http://10.20.0.15:8080/mcp",
            allowed_hosts_raw="10.20.0.0/24,mcp-internal.corp.local",
        )
        == "http://10.20.0.15:8080/mcp"
    )
    assert (
        validate_mcp_endpoint_url(
            "http://mcp-internal.corp.local:8080/mcp",
            allowed_hosts_raw="10.20.0.0/24,mcp-internal.corp.local",
        )
        == "http://mcp-internal.corp.local:8080/mcp"
    )


# =====================================================================
# 4. Admin Governance & Built-In `mcp` Seeding
# =====================================================================


@pytest.mark.asyncio
async def test_register_server_blocks_ssrf_and_duplicate_slug() -> None:
    repo = _make_mock_repo()
    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
    )

    # SSRF rejected before DB call
    with pytest.raises(BadRequestException) as ssrf_exc:
        await service.register_server(
            admin_user_id=uuid4(),
            payload=CreateMCPServerRequest(
                slug="evil-meta",
                name="Evil Meta",
                server_type=MCPServerType.PROVIDER,
                transport=MCPTransport.STREAMABLE_HTTP,
                endpoint_url="http://169.254.169.254/latest/meta-data/",
            ),
        )
    assert ssrf_exc.value.error_code == "SSRF_BLOCKED"
    repo.create_server.assert_not_awaited()

    # Duplicate slug -> 409 Conflict
    repo.get_server_by_slug.return_value = _make_server(
        slug="jira-cloud", name="Jira Cloud"
    )
    with pytest.raises(ConflictException) as dup_exc:
        await service.register_server(
            admin_user_id=uuid4(),
            payload=CreateMCPServerRequest(
                slug="jira-cloud",
                name="Jira Cloud",
                server_type=MCPServerType.PROVIDER,
                transport=MCPTransport.STREAMABLE_HTTP,
                endpoint_url="https://jira.example.com/mcp",
            ),
        )
    assert dup_exc.value.error_code == "MCP_SERVER_SLUG_CONFLICT"


@pytest.mark.asyncio
async def test_seed_internal_mcp_syncs_builtin_tools() -> None:
    repo = _make_mock_repo()
    builtin_server = _make_server(
        slug=BUILTIN_MCP_SLUG,
        name="Built-in MCP Tools",
        server_type=MCPServerType.INTERNAL,
        transport=MCPTransport.IN_PROCESS,
        endpoint_url=None,
        auth_type=MCPAuthType.NONE,
    )
    repo.get_server_by_slug.return_value = None
    repo.create_server.return_value = builtin_server

    service = MCPRegistryService(
        repo=repo,
        rbac_service=None,  # type: ignore[arg-type]
        cipher=MCPCredentialCipher(encryption_key=""),
    )

    seeded = await service.seed_internal_mcp()
    assert seeded.slug == BUILTIN_MCP_SLUG
    repo.create_server.assert_awaited_once()
    repo.upsert_synced_tools.assert_awaited_once()
    repo.db.commit.assert_awaited_once()

    call_kwargs = repo.upsert_synced_tools.call_args.kwargs
    synced_names = {d["tool_name"] for d in call_kwargs["tool_definitions"]}
    assert {
        "expand_chunk_context",
        "inspect_image",
        "inspect_prev_turns",
        "run_duckdb_sql",
        "search_document_chunks",
    }.issubset(synced_names)
    assert call_kwargs["default_risk"] == MCPToolRisk.READ_ONLY
    assert call_kwargs["default_approval"] == MCPApprovalMode.AUTO_APPROVE


@pytest.mark.asyncio
async def test_admin_update_tool_forbids_auto_approve_on_destructive_tool() -> None:
    repo = _make_mock_repo()
    tool = _make_tool(
        server_id=uuid4(),
        tool_name="delete_jira_issue",
        risk_level=MCPToolRisk.WRITE,
        default_approval_mode=MCPApprovalMode.REQUIRE_HIL,
    )
    repo.get_tool_by_id.return_value = tool

    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await service.update_tool(
            tool_id=tool.id,
            payload=UpdateMCPToolRequest(
                risk_level=MCPToolRisk.DESTRUCTIVE,
                default_approval_mode=MCPApprovalMode.AUTO_APPROVE,
            ),
        )
    assert exc_info.value.error_code == "DESTRUCTIVE_AUTO_APPROVE_FORBIDDEN"
    repo.update_tool.assert_not_awaited()


# =====================================================================
# 5. User Catalog RBAC Filtering, Encrypted Connections & Destructive Policy
# =====================================================================


@pytest.mark.asyncio
async def test_user_catalog_hides_unauthorized_servers_and_tools() -> None:
    repo = _make_mock_repo()
    perm_allowed = _make_perm("CUSTOM:JIRA:EXECUTE")
    perm_denied = _make_perm("CUSTOM:STRIPE:EXECUTE")
    perm_tool_denied = _make_perm("CUSTOM:JIRA_ADMIN:EXECUTE")

    srv_allowed = _make_server(
        slug="jira-cloud",
        name="Jira Cloud",
        required_permission=perm_allowed,
    )
    t_ok = _make_tool(server_id=srv_allowed.id, tool_name="jira_search")
    t_hidden = _make_tool(
        server_id=srv_allowed.id,
        tool_name="jira_delete_project",
        required_permission=perm_tool_denied,
    )
    srv_allowed.tools = [t_ok, t_hidden]

    srv_denied = _make_server(
        slug="stripe-prod",
        name="Stripe Production",
        required_permission=perm_denied,
    )
    srv_denied.tools = [_make_tool(server_id=srv_denied.id, tool_name="stripe_refund")]

    repo.list_servers.return_value = [srv_allowed, srv_denied]
    repo.list_user_connections.return_value = []

    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(permissions=["CUSTOM:JIRA:EXECUTE"]),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
    )

    catalog = await service.get_user_catalog(user_id=uuid4())
    assert len(catalog.servers) == 1
    assert catalog.servers[0].server.slug == "jira-cloud"
    assert [t.display_name for t in catalog.servers[0].tools] == ["Jira Search"]
    dumped_catalog = catalog.model_dump(by_alias=True)
    assert "jira_search" not in str(dumped_catalog)
    assert "toolName" not in str(dumped_catalog)


@pytest.mark.asyncio
async def test_create_connection_enforces_rbac_and_encrypts_credentials() -> None:
    user_id = uuid4()
    key = Fernet.generate_key().decode("utf-8")
    cipher = MCPCredentialCipher(encryption_key=key, key_version="v1")
    perm_jira = _make_perm("CUSTOM:JIRA:EXECUTE")
    srv = _make_server(
        slug="jira-cloud",
        name="Jira Cloud",
        auth_type=MCPAuthType.API_KEY,
        required_permission=perm_jira,
    )

    repo = _make_mock_repo()
    repo.get_server_by_id.return_value = srv

    # Unauthorized user -> 403 Forbidden
    unauth_service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(permissions=[]),
        cipher=cipher,
    )
    with pytest.raises(ForbiddenException):
        await unauth_service.create_connection(
            user_id=user_id,
            payload=CreateMCPConnectionRequest(
                server_id=srv.id,
                api_key=SecretStr("jira-secret-token"),
            ),
        )
    repo.create_user_connection.assert_not_awaited()

    # Authorized user -> encrypted at rest & masked in response
    captured_conn: dict[str, bytes] = {}

    async def _fake_create_conn(**kwargs):
        captured_conn["bytes"] = kwargs["encrypted_credentials"]
        return _make_connection(
            user_id=user_id,
            server=srv,
            encrypted_credentials=kwargs["encrypted_credentials"],
            key_version=kwargs["key_version"],
        )

    repo.create_user_connection.side_effect = _fake_create_conn
    auth_service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(permissions=["CUSTOM:JIRA:EXECUTE"]),
        cipher=cipher,
    )

    resp = await auth_service.create_connection(
        user_id=user_id,
        payload=CreateMCPConnectionRequest(
            server_id=srv.id,
            api_key=SecretStr("jira-secret-token"),
            external_account_label="dev@acme.com",
        ),
    )
    assert isinstance(resp.connection, UserMCPConnectionResponse)
    assert resp.connection.has_credentials is True
    assert b"jira-secret-token" not in captured_conn["bytes"]
    assert cipher.decrypt_credentials(captured_conn["bytes"]) == {
        "api_key": "jira-secret-token"
    }
    dumped = resp.model_dump(by_alias=True)
    assert "jira-secret-token" not in str(dumped)


@pytest.mark.asyncio
async def test_user_tool_policy_forbids_auto_approve_on_destructive_tool() -> None:
    user_id = uuid4()
    srv = _make_server(slug="jira-cloud", name="Jira Cloud")
    destructive_tool = _make_tool(
        server_id=srv.id,
        tool_name="jira_delete_issue",
        risk_level=MCPToolRisk.DESTRUCTIVE,
        default_approval_mode=MCPApprovalMode.REQUIRE_HIL,
    )
    conn = _make_connection(user_id=user_id, server=srv)

    repo = _make_mock_repo()
    repo.get_user_connection_by_id.return_value = conn
    repo.get_tool_by_id.return_value = destructive_tool

    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
    )

    with pytest.raises(BadRequestException) as exc_info:
        await service.upsert_tool_policy(
            user_id=user_id,
            connection_id=conn.id,
            tool_id=destructive_tool.id,
            payload=UpsertUserToolPolicyRequest(
                is_enabled=True,
                approval_mode=MCPApprovalMode.AUTO_APPROVE,
            ),
        )
    assert exc_info.value.error_code == "DESTRUCTIVE_AUTO_APPROVE_FORBIDDEN"
    repo.upsert_user_tool_policy.assert_not_awaited()


# =====================================================================
# 6. Live RBAC Revocation & 4-Gate Enforcement (`resolve_user_tools`)
# =====================================================================


@pytest.mark.asyncio
async def test_resolve_user_tools_enforces_live_rbac_revocation_and_hil_floor() -> None:
    user_id = uuid4()
    key = Fernet.generate_key().decode("utf-8")
    cipher = MCPCredentialCipher(encryption_key=key, key_version="v1")
    enc_creds, _ = cipher.encrypt_credentials({"api_key": "live-jira-key"})

    perm_jira = _make_perm("CUSTOM:JIRA:EXECUTE")

    builtin_srv = _make_server(
        slug=BUILTIN_MCP_SLUG,
        name="Built-in RAG",
        server_type=MCPServerType.INTERNAL,
        transport=MCPTransport.IN_PROCESS,
        endpoint_url=None,
        auth_type=MCPAuthType.NONE,
    )
    t_rag = _make_tool(
        server_id=builtin_srv.id,
        tool_name="retrieve_document_chunks",
        risk_level=MCPToolRisk.READ_ONLY,
        default_approval_mode=MCPApprovalMode.AUTO_APPROVE,
    )
    builtin_srv.tools = [t_rag]

    jira_srv = _make_server(
        slug="jira-cloud",
        name="Jira Cloud",
        auth_type=MCPAuthType.API_KEY,
        required_permission=perm_jira,
    )
    t_read = _make_tool(
        server_id=jira_srv.id,
        tool_name="jira_search",
        risk_level=MCPToolRisk.READ_ONLY,
        default_approval_mode=MCPApprovalMode.AUTO_APPROVE,
    )
    t_destructive = _make_tool(
        server_id=jira_srv.id,
        tool_name="jira_delete_issue",
        risk_level=MCPToolRisk.DESTRUCTIVE,
        default_approval_mode=MCPApprovalMode.REQUIRE_HIL,
    )
    t_disabled = _make_tool(
        server_id=jira_srv.id,
        tool_name="jira_bulk_edit",
        risk_level=MCPToolRisk.WRITE,
        default_approval_mode=MCPApprovalMode.REQUIRE_HIL,
    )
    jira_srv.tools = [t_read, t_destructive, t_disabled]

    conn_id = uuid4()
    # Even if a DB policy row tried to mark destructive as AUTO_APPROVE, Gate 4 forces REQUIRE_HIL
    pol_destructive_tampered = _make_policy(
        user_id=user_id,
        connection_id=conn_id,
        tool=t_destructive,
        is_enabled=True,
        approval_mode=MCPApprovalMode.AUTO_APPROVE,
    )
    pol_disabled = _make_policy(
        user_id=user_id,
        connection_id=conn_id,
        tool=t_disabled,
        is_enabled=False,
        approval_mode=MCPApprovalMode.DISABLED,
    )
    jira_conn = _make_connection(
        user_id=user_id,
        server=jira_srv,
        status=MCPConnectionStatus.CONNECTED,
        is_enabled=True,
        encrypted_credentials=enc_creds,
        tool_policies=[pol_destructive_tampered, pol_disabled],
    )
    jira_conn.id = conn_id

    repo = _make_mock_repo()
    repo.list_servers.return_value = [builtin_srv, jira_srv]
    repo.list_user_connections.return_value = [jira_conn]

    # Case A: User has MCP_TOOL_EXECUTE + CUSTOM:JIRA:EXECUTE
    rbac = _make_rbac_service(
        roles=[RoleName.STAFF_USER.value],
        permissions=[
            SystemPermission.MCP_TOOL_EXECUTE.value,
            "CUSTOM:JIRA:EXECUTE",
        ],
    )
    service = MCPRegistryService(repo=repo, rbac_service=rbac, cipher=cipher)

    resolved = await service.resolve_user_tools(user_id=user_id)
    assert resolved.allowed_tool_names == {
        "retrieve_document_chunks",
        "jira_search",
        "jira_delete_issue",
    }
    assert resolved.approval_required_tools == {"jira_delete_issue"}
    assert resolved.server_credentials[jira_srv.id] == {"api_key": "live-jira-key"}

    # Case B: Admin revokes CUSTOM:JIRA:EXECUTE -> Jira tools immediately disappear
    # even though jira_conn.status == CONNECTED in Postgres!
    rbac.get_or_cache_user_permissions.return_value = SimpleNamespace(
        roles=[RoleName.STAFF_USER.value],
        permissions=[SystemPermission.MCP_TOOL_EXECUTE.value],
    )
    revoked = await service.resolve_user_tools(user_id=user_id)
    assert revoked.allowed_tool_names == {"retrieve_document_chunks"}
    assert revoked.approval_required_tools == set()
    assert jira_srv.id not in revoked.server_credentials

    # Case C: Baseline MCP_TOOL_EXECUTE removed -> zero tools
    rbac.get_or_cache_user_permissions.return_value = SimpleNamespace(
        roles=[RoleName.STAFF_USER.value],
        permissions=[],
    )
    empty = await service.resolve_user_tools(user_id=user_id)
    assert empty.allowed_tool_names == set()
    assert empty.tools == []

    # Case D: SUPER_ADMIN bypasses permission checks cleanly
    rbac.get_or_cache_user_permissions.return_value = SimpleNamespace(
        roles=[RoleName.SUPER_ADMIN.value],
        permissions=[],
    )
    super_resolved = await service.resolve_user_tools(user_id=user_id)
    assert super_resolved.allowed_tool_names == {
        "retrieve_document_chunks",
        "jira_search",
        "jira_delete_issue",
    }
    assert super_resolved.approval_required_tools == {"jira_delete_issue"}


@pytest.mark.asyncio
async def test_resolve_user_tools_isolates_corrupted_server_credentials() -> None:
    user_id = uuid4()
    cipher = MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8"))

    builtin_srv = _make_server(
        slug=BUILTIN_MCP_SLUG,
        name="Built-in RAG",
        server_type=MCPServerType.INTERNAL,
        transport=MCPTransport.IN_PROCESS,
        endpoint_url=None,
        auth_type=MCPAuthType.NONE,
    )
    builtin_srv.tools = [
        _make_tool(server_id=builtin_srv.id, tool_name="retrieve_document_chunks")
    ]

    broken_srv = _make_server(slug="broken-mcp", name="Broken MCP")
    broken_srv.tools = [
        _make_tool(server_id=broken_srv.id, tool_name="broken_tool")
    ]
    broken_conn = _make_connection(
        user_id=user_id,
        server=broken_srv,
        encrypted_credentials=b"not-valid-fernet-token",
    )

    repo = _make_mock_repo()
    repo.list_servers.return_value = [builtin_srv, broken_srv]
    repo.list_user_connections.return_value = [broken_conn]

    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(
            permissions=[SystemPermission.MCP_TOOL_EXECUTE.value]
        ),
        cipher=cipher,
    )

    resolved = await service.resolve_user_tools(user_id=user_id)
    assert resolved.allowed_tool_names == {"retrieve_document_chunks"}
    assert broken_srv.id not in resolved.server_credentials
    assert resolved.tools[0].auth_type == MCPAuthType.NONE


@pytest.mark.asyncio
async def test_sync_server_tools_uses_concrete_external_transport_and_indexes() -> None:
    from unittest.mock import patch
    from fastmcp.client.transports import StreamableHttpTransport

    ext_srv = _make_server(
        slug="jira-sync-test",
        name="Jira Sync Test",
        transport=MCPTransport.STREAMABLE_HTTP,
        endpoint_url="https://mcp.jira.example.com/mcp",
        auth_type=MCPAuthType.BEARER_TOKEN,
    )
    synced_tool = _make_tool(
        server_id=ext_srv.id,
        tool_name="jira_create_issue",
    )
    repo = _make_mock_repo()
    repo.get_server_by_id.return_value = ext_srv
    repo.upsert_synced_tools.return_value = [synced_tool]

    captured_targets: list[object] = []

    class _FakeRemoteClient:
        def __init__(self, target):
            captured_targets.append(target)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def list_tools(self):
            return [
                SimpleNamespace(
                    name="jira_create_issue",
                    title="Create Jira Issue",
                    description="Create a Jira issue.",
                    inputSchema={"type": "object", "properties": {"summary": {"type": "string"}}},
                )
            ]

    indexer = MagicMock()
    indexer.upsert_tools = AsyncMock()
    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
        tool_indexer=indexer,
    )

    with patch("modules.mcp_server.registry.service.Client", _FakeRemoteClient):
        resp = await service.sync_server_tools(server_id=ext_srv.id)

    assert resp.synced_count == 1
    assert len(captured_targets) == 1
    assert isinstance(captured_targets[0], StreamableHttpTransport)
    indexer.upsert_tools.assert_awaited_once()


# =====================================================================
# 7. Distributed Tools: Server + Tool Level (Users & Roles) & Privacy
# =====================================================================


@pytest.mark.asyncio
async def test_register_server_defaults_external_to_assigned_only_and_internal_to_shared() -> None:
    repo = _make_mock_repo()
    created_scopes: list[MCPAccessScope] = []

    async def _capture_create(**kwargs):
        created_scopes.append(kwargs["access_scope"])
        return _make_server(
            slug=kwargs["slug"],
            name=kwargs["name"],
            server_type=kwargs["server_type"],
            transport=kwargs["transport"],
            endpoint_url=kwargs["endpoint_url"],
            auth_type=kwargs["auth_type"],
            access_scope=kwargs["access_scope"],
        )

    repo.create_server.side_effect = _capture_create
    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
    )

    ext_resp = await service.register_server(
        admin_user_id=uuid4(),
        payload=CreateMCPServerRequest(
            slug="hubspot-crm",
            name="HubSpot CRM",
            server_type=MCPServerType.PROVIDER,
            transport=MCPTransport.STREAMABLE_HTTP,
            endpoint_url="https://mcp.hubspot.example.com/mcp",
            auth_type=MCPAuthType.BEARER_TOKEN,
        ),
    )
    assert ext_resp.server.access_scope == MCPAccessScope.ASSIGNED_ONLY

    int_resp = await service.register_server(
        admin_user_id=uuid4(),
        payload=CreateMCPServerRequest(
            slug="internal-extra",
            name="Internal Extra",
            server_type=MCPServerType.INTERNAL,
            transport=MCPTransport.IN_PROCESS,
            auth_type=MCPAuthType.NONE,
        ),
    )
    assert int_resp.server.access_scope == MCPAccessScope.SHARED_DEFAULT
    assert created_scopes == [
        MCPAccessScope.ASSIGNED_ONLY,
        MCPAccessScope.SHARED_DEFAULT,
    ]


@pytest.mark.asyncio
async def test_distributed_server_and_tool_assignments_for_users_and_roles() -> None:
    alice_id = uuid4()
    bob_id = uuid4()
    carol_id = uuid4()
    eng_role_id = uuid4()
    key = Fernet.generate_key().decode("utf-8")
    cipher = MCPCredentialCipher(encryption_key=key, key_version="v1")
    enc_creds, _ = cipher.encrypt_credentials({"api_key": "shared-test-key"})

    # 1. Built-in shared server with 1 shared tool + 1 restricted tool (`assigned_only`)
    builtin_srv = _make_server(
        slug=BUILTIN_MCP_SLUG,
        name="Built-in MCP Tools",
        server_type=MCPServerType.INTERNAL,
        transport=MCPTransport.IN_PROCESS,
        endpoint_url=None,
        auth_type=MCPAuthType.NONE,
        access_scope=MCPAccessScope.SHARED_DEFAULT,
    )
    t_shared = _make_tool(
        server_id=builtin_srv.id,
        tool_name="expand_chunk_context",
        display_name="Expand Chunk Context",
        access_scope=MCPAccessScope.SHARED_DEFAULT,
    )
    t_restricted_builtin = _make_tool(
        server_id=builtin_srv.id,
        tool_name="web_search",
        display_name="Native Web Search",
        access_scope=MCPAccessScope.ASSIGNED_ONLY,
    )
    builtin_srv.tools = [t_shared, t_restricted_builtin]

    # 2. External Jira server (`assigned_only`) with 1 shared-with-server tool + 1 tool-restricted tool
    jira_srv = _make_server(
        slug="jira-cloud",
        name="Jira Cloud",
        auth_type=MCPAuthType.API_KEY,
        access_scope=MCPAccessScope.ASSIGNED_ONLY,
    )
    t_jira_search = _make_tool(
        server_id=jira_srv.id,
        tool_name="jira_search",
        display_name="Jira Search",
        access_scope=MCPAccessScope.SHARED_DEFAULT,
    )
    t_jira_delete = _make_tool(
        server_id=jira_srv.id,
        tool_name="jira_delete_issue",
        display_name="Jira Delete Issue",
        risk_level=MCPToolRisk.DESTRUCTIVE,
        default_approval_mode=MCPApprovalMode.REQUIRE_HIL,
        access_scope=MCPAccessScope.ASSIGNED_ONLY,
    )
    jira_srv.tools = [t_jira_search, t_jira_delete]

    repo = _make_mock_repo()
    repo.list_servers.return_value = [builtin_srv, jira_srv]
    repo.get_server_by_id.return_value = jira_srv

    rbac = _make_rbac_service(
        roles=[RoleName.STAFF_USER.value],
        permissions=[SystemPermission.MCP_TOOL_EXECUTE.value],
    )
    service = MCPRegistryService(repo=repo, rbac_service=rbac, cipher=cipher)

    # --- Case A: Bob (no server or tool assignments) ---
    # Gets ONLY the shared built-in tool; Jira is completely hidden and cannot connect!
    repo.list_user_role_ids.return_value = set()
    repo.list_effective_assignments_for_user.return_value = (set(), set())
    repo.list_user_connections.return_value = []

    bob_catalog = await service.get_user_catalog(user_id=bob_id)
    assert [item.server.slug for item in bob_catalog.servers] == [BUILTIN_MCP_SLUG]
    assert [t.display_name for t in bob_catalog.servers[0].tools] == ["Expand Chunk Context"]
    assert "expand_chunk_context" not in str(bob_catalog.model_dump(by_alias=True))

    with pytest.raises(ForbiddenException) as bob_conn_exc:
        await service.create_connection(
            user_id=bob_id,
            payload=CreateMCPConnectionRequest(
                server_id=jira_srv.id,
                api_key=SecretStr("bob-key"),
            ),
        )
    assert bob_conn_exc.value.error_code == "MCP_SERVER_NOT_ASSIGNED"

    # --- Case B: Alice (assigned Jira server via custom Engineering role, plus web_search tool) ---
    # Gets Jira Search (inherited from server grant), NOT Jira Delete Issue (tool is assigned_only)
    alice_jira_conn = _make_connection(
        user_id=alice_id,
        server=jira_srv,
        encrypted_credentials=enc_creds,
    )
    repo.list_user_role_ids.return_value = {eng_role_id}
    repo.list_effective_assignments_for_user.return_value = (
        {jira_srv.id},
        {t_restricted_builtin.id},
    )
    repo.list_user_connections.return_value = [alice_jira_conn]

    alice_resolved = await service.resolve_user_tools(user_id=alice_id)
    assert alice_resolved.allowed_tool_names == {
        "expand_chunk_context",
        "web_search",
        "jira_search",
    }

    # --- Case C: Instant revocation — Alice loses Jira server assignment while connection stays CONNECTED ---
    repo.list_effective_assignments_for_user.return_value = (set(), set())
    alice_revoked = await service.resolve_user_tools(user_id=alice_id)
    assert alice_revoked.allowed_tool_names == {"expand_chunk_context"}
    assert jira_srv.id not in alice_revoked.server_credentials

    # --- Case D: Carol (NO Jira server assignment, ONLY cherry-picked `jira_delete_issue` tool) ---
    # Carol sees Jira in catalog with ONLY Jira Delete Issue and executes ONLY that tool (with HIL)
    carol_jira_conn = _make_connection(
        user_id=carol_id,
        server=jira_srv,
        encrypted_credentials=enc_creds,
    )
    repo.list_effective_assignments_for_user.return_value = (
        set(),
        {t_jira_delete.id},
    )
    repo.list_user_connections.return_value = [carol_jira_conn]

    carol_catalog = await service.get_user_catalog(user_id=carol_id)
    jira_cat = next(i for i in carol_catalog.servers if i.server.slug == "jira-cloud")
    assert [t.display_name for t in jira_cat.tools] == ["Jira Delete Issue"]

    carol_resolved = await service.resolve_user_tools(user_id=carol_id)
    assert carol_resolved.allowed_tool_names == {
        "expand_chunk_context",
        "jira_delete_issue",
    }
    assert carol_resolved.approval_required_tools == {"jira_delete_issue"}

    # --- Case E: Built-in connection explicitly toggled OFF (`is_enabled=False`) is honored ---
    disabled_builtin_conn = _make_connection(
        user_id=carol_id,
        server=builtin_srv,
        is_enabled=False,
    )
    repo.list_user_connections.return_value = [disabled_builtin_conn, carol_jira_conn]
    carol_toggled = await service.resolve_user_tools(user_id=carol_id)
    assert carol_toggled.allowed_tool_names == {"jira_delete_issue"}


@pytest.mark.asyncio
async def test_admin_upsert_assignments_validates_users_and_roles() -> None:
    repo = _make_mock_repo()
    srv = _make_server(
        slug="slack-mcp",
        name="Slack",
        access_scope=MCPAccessScope.ASSIGNED_ONLY,
    )
    tool = _make_tool(
        server_id=srv.id,
        tool_name="slack_post_message",
        display_name="Slack Post Message",
        access_scope=MCPAccessScope.ASSIGNED_ONLY,
    )
    repo.get_server_by_id.return_value = srv
    repo.get_tool_by_id.return_value = tool

    valid_user_id = uuid4()
    missing_user_id = uuid4()
    valid_role_id = uuid4()

    service = MCPRegistryService(
        repo=repo,
        rbac_service=_make_rbac_service(),
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
    )

    # Missing user -> 404 USER_NOT_FOUND
    repo.get_existing_user_ids.return_value = {valid_user_id}
    with pytest.raises(NotFoundException) as user_exc:
        await service.upsert_server_assignments(
            server_id=srv.id,
            admin_user_id=uuid4(),
            payload=UpsertMCPAssignmentsRequest(
                mode="replace",
                user_ids=[valid_user_id, missing_user_id],
                role_ids=[],
            ),
        )
    assert user_exc.value.error_code == "USER_NOT_FOUND"
    repo.upsert_server_assignments.assert_not_awaited()

    # Valid user + role on tool -> commits & returns hydrated assignments without tool_name
    repo.get_existing_user_ids.return_value = {valid_user_id}
    repo.get_existing_role_ids.return_value = {valid_role_id}
    ts = _now()
    repo.upsert_tool_assignments.return_value = [
        SimpleNamespace(
            id=uuid4(),
            tool_id=tool.id,
            user_id=valid_user_id,
            role_id=None,
            user=SimpleNamespace(username="alice", email="alice@corp.local"),
            role=None,
            assigned_by_user_id=uuid4(),
            created_at=ts,
        ),
        SimpleNamespace(
            id=uuid4(),
            tool_id=tool.id,
            user_id=None,
            role_id=valid_role_id,
            user=None,
            role=SimpleNamespace(name="Engineering"),
            assigned_by_user_id=uuid4(),
            created_at=ts,
        ),
    ]

    resp = await service.upsert_tool_assignments(
        tool_id=tool.id,
        admin_user_id=uuid4(),
        payload=UpsertMCPAssignmentsRequest(
            mode="replace",
            user_ids=[valid_user_id],
            role_ids=[valid_role_id],
        ),
    )
    assert resp.display_name == "Slack Post Message"
    assert len(resp.assignments) == 2
    assert {a.target_type for a in resp.assignments} == {"user", "role"}
    assert "slack_post_message" not in str(resp.model_dump(by_alias=True))
    repo.db.commit.assert_awaited_once()
