# MCP Tool Permission Registry, Distribution & Runtime Scoping

The **MCP Tool Permission Registry** implements **2-tier governance + per-user/per-role tool distribution** over all Model Context Protocol (MCP) tools—both built-in system tools (shared across teams by default) and external self-hosted or provider MCP servers (distributed selectively per user or role). **Admins** control what exists in the catalog, its risk tier, its RBAC permission gate, and **which individual users or roles** receive access at both the **server level** and the **individual tool level**. **Users** connect their own encrypted credentials and configure per-tool preferences only for servers and tools distributed and authorized to them. On every chat turn, the runtime resolver evaluates **5 live security gates** before exposing any tool to the LLM.

```mermaid
flowchart TD
    subgraph T1["Tier 1 — Admin Governance & Distribution (/api/private/admin/mcp/...)"]
        Admin["Admin / SUPER_ADMIN\n(MCP:MCP_SERVER:* & MCP:MCP_TOOL:*)"]
        SSRF["SSRF Endpoint Guard\nBlocks localhost, private CIDRs,\n169.254.169.254, .local/.internal"]
        Reg["Register Server & Sync Tools\n• Auto-seeds built-in server as shared_default\n• External servers default to assigned_only\n• Assigns risk_level, default_approval_mode, RBAC gate"]
        Dist["Server & Tool Distribution\n• access_scope: shared_default | assigned_only\n• Assign servers or individual tools to\n  specific Users and/or Roles"]
        Admin --> SSRF --> Reg --> Dist
    end

    subgraph T2["Tier 2 — User Plug-In (/api/private/mcp/...)"]
        Cat["GET /catalog\nLive RBAC + User/Role Distribution filter\n(Exposes friendly displayName only; no internal tool names)"]
        Conn["POST /connections\nEncrypts API key / Bearer / OAuth2\nvia Fernet (MCPCredentialCipher)"]
        Pol["PUT /connections/{id}/policies/{tool_id}\nUser toggle & approval_mode\n(Forbids auto_approve on destructive tools)"]
        Cat --> Conn --> Pol
    end

    subgraph T3["Tier 3 — Runtime Agent Gate: resolve_user_tools(user_id)"]
        G1{"Gate 1: Global Switch\nserver.is_active &\ntool.is_enabled_globally?"}
        G2{"Gate 2: Live RBAC\nMCP:MCP_TOOL:EXECUTE +\nserver & tool permission?"}
        G25{"Gate 2.5: Distribution Scope\nshared_default OR assigned to\nuser / user's role (server or tool)?"}
        G3{"Gate 3: Connection\nBuilt-in open (unless disabled)\nOR active UserMCPConnection?"}
        G4{"Gate 4: Policy & Risk Floor\nUser enabled? Destructive\nforces REQUIRE_HIL"}
        Out["ResolvedUserTools\n• Internal tool specs -> LLM / Dispatcher only\n• approval_required_tools -> HIL pause\n• server_credentials -> Server memory only"]

        G1 -- "Pass" --> G2 -- "Pass" --> G25 -- "Pass" --> G3 -- "Pass" --> G4 --> Out
        G1 -- "Fail" --> Drop["Tool Excluded\n(Invisible to LLM)"]
        G2 -- "Fail (Instant Revocation)" --> Drop
        G25 -- "Fail (Not Assigned / Revoked)" --> Drop
        G3 -- "Fail" --> Drop
        G4 -- "Disabled" --> Drop
    end

    Dist -. "Catalog & Assignments in mcp.* Tables" .-> Cat
    Pol -. "Connections & Policies in mcp.* Tables" .-> G1
```

---

## 1. Two-Tier Governance & Distribution Data Tables

**Source:** `src/modules/mcp_server/model.py`, `src/modules/mcp_server/registry/`

| Table (`mcp` Schema) | Managed By | Purpose |
| --- | --- | --- |
| `mcp.mcp_servers` | Admin | Registered internal, self-hosted, or provider MCP servers, transport (`in_process`, `streamable_http`, `sse`), auth type, active switch, `access_scope` (`shared_default` \| `assigned_only`), and optional `required_permission_id` FK to `rbac.permissions`. |
| `mcp.mcp_tools` | Admin (synced) | Individual tool definitions discovered from each server (internal invocation identifier, human-friendly `display_name`, `input_schema`, `risk_level`, `default_approval_mode`, `access_scope`, `is_enabled_globally`, and optional tool-level `required_permission_id`). |
| `mcp.mcp_server_assignments` | Admin | Explicit server-level distribution rows assigning an MCP server to either one **individual user** (`user_id` FK → `auth.users.id`) or one **role** (`role_id` FK → `rbac.roles.id`, supporting both system and custom roles). Enforces single-target `CHECK` constraint and partial unique indexes. |
| `mcp.mcp_tool_assignments` | Admin | Explicit individual-tool distribution rows assigning a specific MCP tool to either one **individual user** (`user_id`) or one **role** (`role_id`). Enables cherry-picking specific tools inside either a shared or restricted server. |
| `mcp.user_mcp_connections` | User | Per-user binding to an authorized server holding Fernet-encrypted `encrypted_credentials` (`BYTEA`), `key_version`, connection status (`connected`, `expired`, `revoked`), and `is_enabled`. |
| `mcp.user_tool_policies` | User | Per-user, per-tool overrides (`is_enabled`, `approval_mode`: `auto_approve`, `require_hil`, `disabled`). |

### Built-In Server Startup Seeding
During FastAPI `lifespan` startup (`src/main.py`), right after `rbac_repo.sync_enums_to_db()`, `MCPRegistryService.seed_internal_mcp()` idempotently registers the in-process built-in server (`server_type=internal`, `transport=in_process`, `auth_type=none`, `access_scope=shared_default`) and syncs its built-in read-only capabilities (Document Search, Context Expansion, Document Outline & Section Reader, DuckDB SQL Analytics, Image Vision Inspection, Conversation Turn Memory, CoWorkspace Documents, and Native Web Search) with `risk_level=read_only`, `default_approval_mode=auto_approve`, and `access_scope=shared_default` so core system capabilities are shared across teams by default.

By contrast, when admins register new external (`self_hosted` or `provider`) MCP servers without specifying `accessScope`, the registry defaults them to `access_scope=assigned_only` so external tools are **distributed selectively** to chosen users and roles rather than exposed globally by accident.

---

## 2. Server + Individual Tool Distribution Model (Users & Roles)

**Source:** `src/modules/mcp_server/registry/service.py`, `src/modules/mcp_server/registry/router.py`

Distribution operates at **two granularities**—Server Level and Individual Tool Level—and targets **both individual users and RBAC roles** (resolved directly from `rbac.user_roles`, so custom admin-created roles such as `Engineering` or `Finance` work identically to system roles):

| Scenario | Server `access_scope` | Tool `access_scope` | Who Gets Access |
| --- | --- | --- | --- |
| **Built-in team defaults** | `shared_default` | `shared_default` | All users passing RBAC |
| **Restricted tool inside a shared server** | `shared_default` | `assigned_only` | Only users/roles explicitly in `mcp_tool_assignments` (plus `SUPER_ADMIN`) |
| **Department/user-scoped external server** | `assigned_only` | `shared_default` | Only users/roles in `mcp_server_assignments` (plus `SUPER_ADMIN`) |
| **Least-privilege tool cherry-picking** | `assigned_only` | `assigned_only` (or specific tool grant) | A user assigned specific tools in `mcp_tool_assignments` sees the parent server in `/catalog` and can connect to use **only** those assigned tools |

### Admin Distribution Endpoints
- `GET /api/private/admin/mcp/servers/{server_id}` — Inspect a server with its synced tools, `accessScope`, and `assignedUserCount` / `assignedRoleCount`.
- `GET /api/private/admin/mcp/servers/{server_id}/assignments` — List assigned users and roles for a server.
- `PUT /api/private/admin/mcp/servers/{server_id}/assignments` — Assign (`mode: "replace" | "add"`) `userIds` and `roleIds` to a server.
- `DELETE /api/private/admin/mcp/servers/{server_id}/assignments/{assignment_id}` — Revoke one server assignment.
- `GET /api/private/admin/mcp/tools/{tool_id}/assignments` — List assigned users and roles for an individual tool.
- `PUT /api/private/admin/mcp/tools/{tool_id}/assignments` — Assign (`mode: "replace" | "add"`) `userIds` and `roleIds` to an individual tool.
- `DELETE /api/private/admin/mcp/tools/{tool_id}/assignments/{assignment_id}` — Revoke one tool assignment.

---

## 3. Client-Facing Internal Tool Name Privacy

Internal MCP invocation identifiers (snake_case function names required for LLM function calling and wire-level MCP `call_tool` dispatch) are treated as **strictly server-internal**:

- **HTTP Registry & Catalog DTOs (`MCPToolResponse`, `UserToolPolicyResponse`):** Never expose raw internal `toolName`. Every tool is addressed by its opaque UUID `id` and rendered via a guaranteed human-friendly `displayName` (auto-humanized from the synced title/identifier if an admin has not set a custom display name).
- **Agent Steps, SSE Status Events & HIL Approvals (`AgentStepResponse`, `HILApprovalResponse`, `format_client_step_event`):** User-facing progress messages, step audit records, HIL approval summaries, and permission-revocation notices expose human-friendly labels (`toolDisplayName`) instead of raw internal function identifiers.

---

## 4. Standard MCP RBAC Permissions (`MODULE:RESOURCE:ACTION`)

**Source:** `src/shares/rbac_enums.py`, `src/modules/mcp_server/registry/router.py`

MCP reuses the core `rbac.permissions` model with 11 default system permissions automatically synchronized on startup:

| Permission Code | Protected Scope | Default Roles |
| --- | --- | --- |
| `MCP:MCP_SERVER:CREATE` / `UPDATE` / `DELETE` | Admin server registration, updates, distribution assignments, tool sync, deletion | `SUPER_ADMIN`, `ADMIN` |
| `MCP:MCP_SERVER:READ` | View registered MCP servers, assignments & user catalog | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |
| `MCP:MCP_TOOL:READ` | View authorized tools & tool assignments | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |
| `MCP:MCP_TOOL:UPDATE` / `DELETE` | Admin risk-tier, HIL default, `accessScope`, tool assignments, permission gate & global toggle | `SUPER_ADMIN`, `ADMIN` |
| `MCP:MCP_TOOL:EXECUTE` | Baseline permission required by `resolve_user_tools()` to execute any MCP tool | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |
| `MCP:MCP_CONNECTION:CREATE` / `READ` / `UPDATE` / `DELETE` | User connect, list, rotate credentials, disconnect & set tool policies | `SUPER_ADMIN`, `ADMIN`, `STAFF_USER`, `PUBLIC_USER` |

Admins can combine coarse RBAC permission gates (`required_permission_id`) with fine-grained user/role assignments (`mcp_server_assignments`, `mcp_tool_assignments`) without creating one-off RBAC roles for every integration.

---

## 5. Runtime Resolution: The 5 Mandatory Security Gates

**Source:** `src/modules/mcp_server/registry/service.py` (`resolve_user_tools`)

On **every user turn** (and again before resuming any HIL approval), `MCPRegistryService.resolve_user_tools(user_id)` evaluates all 5 gates in strict order:

1. **Gate 1 — Global Admin Kill-Switch:** Both `server.is_active` and `tool.is_enabled_globally` must be `True`. Disabling a server or tool immediately removes it for every user.
2. **Gate 2 — Live Redis-Cached RBAC Check (Instant Revocation):**
   - Loads live roles and permissions from `RBACService.get_or_cache_user_permissions(user_id)` (`SUPER_ADMIN` bypasses).
   - Verifies baseline `MCP:MCP_TOOL:EXECUTE`, plus `server.required_permission` and `tool.required_permission` (if set).
3. **Gate 2.5 — Distribution Scope & User/Role Assignment Check (Instant Revocation):**
   - Evaluates `server.access_scope` and `tool.access_scope` against live `mcp_server_assignments` and `mcp_tool_assignments` matching `user_id` or any role in `rbac.user_roles` (`SUPER_ADMIN` bypasses; skipped with zero DB overhead when all active servers and tools are `shared_default`).
   - **Instant Revocation Guarantee:** If an admin revokes a user or role assignment (or switches a server/tool from `shared_default` to `assigned_only`), Gate 2.5 drops those tools on the very next turn—**even if the user still has an active `UserMCPConnection` row (`status = connected`) in PostgreSQL**.
4. **Gate 3 — User Connection Check:**
   - Built-in open servers (`transport = in_process` and `auth_type = none`) are available automatically **unless** the user explicitly created a connection and toggled `is_enabled = False`.
   - All external/authenticated servers require a user-owned `UserMCPConnection` with `status = connected` and `is_enabled = True`.
5. **Gate 4 — User Policy & Destructive Risk Floor:**
   - Excludes tools disabled by user policy (`is_enabled = False` or `approval_mode = disabled`) or by admin default (`disabled`).
   - **Non-Bypassable HIL Floor:** Any tool with `risk_level = destructive` **always** resolves to `effective_approval_mode = require_hil`, both at write time (HTTP `400 DESTRUCTIVE_AUTO_APPROVE_FORBIDDEN`) and at runtime.

---

## 6. Credential Encryption & SSRF Guardrails

**Source:** `src/modules/mcp_server/crypto.py`, `src/core/settings.py`

- **Fernet Encryption at Rest (`MCPCredentialCipher`):** User API keys, bearer tokens, and OAuth2 token bundles are serialized and encrypted with `MCP_CREDENTIAL_ENCRYPTION_KEY` (AES-CBC + HMAC-SHA256) and tagged with `MCP_CREDENTIAL_KEY_VERSION`.
  - All HTTP response schemas expose only `hasCredentials: bool` and `keyVersion`—never raw secrets or ciphertext.
  - Decrypted credentials live strictly in server memory inside `ResolvedUserTools.server_credentials` and are never placed into LLM prompts or agent step logs.
  - If a connection's ciphertext fails decryption, only that server's tools are skipped cleanly without crashing the turn.
- **SSRF Protection (`validate_mcp_endpoint_url`):** Before saving or syncing any remote MCP server URL, the validator enforces `http`/`https`, rejects inline credentials (`user:pass@host`), and blocks `localhost`, `.localhost`, `.local`, `.internal`, cloud metadata IPs (`169.254.169.254`), and private/loopback/link-local/reserved CIDRs—unless explicitly matched by an admin-configured `MCP_SSRF_ALLOWED_HOSTS` allowlist.

---

## Related Documentation
- **[Adaptive MCP Tool Retrieval & Schema-Bound Execution](adaptive-tool-retrieval.md)**
- **[Resource Gatekeeping: Hybrid RBAC/ABAC & Model Isolation](resource-access-and-abac.md)**
- **[Query Complexity Router](query-router.md)**
- **[Retrieval Pipeline](retrieval-pipeline.md)**
