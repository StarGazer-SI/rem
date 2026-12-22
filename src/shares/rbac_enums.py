from enum import Enum
from typing import Sequence

# Developer defined roles, module, resources, and actions
# Production system permissions or attributes are defined by a dedicated endpoints
# Which then be stored in database.

# THESE ARE JUST INITIAL AND GENERIC ATTRIBUTES

class RoleName(str, Enum):
    """Core System Roles (Generic & Reusable)."""
    SUPER_ADMIN = "SUPER_ADMIN"
    ADMIN = "ADMIN"
    STAFF_USER = "STAFF_USER"
    PUBLIC_USER = "PUBLIC_USER"


ROLE_RANKS: dict[RoleName, int] = {
    RoleName.SUPER_ADMIN: 100,
    RoleName.ADMIN: 50,
    RoleName.STAFF_USER: 10,
    RoleName.PUBLIC_USER: 0,
}


def get_role_rank(role_name: str | RoleName) -> int:
    """Returns numeric authority rank of a role."""
    if isinstance(role_name, str):
        try:
            role_name = RoleName(role_name)
        except ValueError:
            return -1
    return ROLE_RANKS.get(role_name, -1)


def get_user_highest_rank(roles: Sequence[str | RoleName]) -> int:
    """Returns highest numeric rank among a set of assigned roles."""
    if not roles:
        return -1
    return max((get_role_rank(r) for r in roles), default=-1)


ROLE_DESCRIPTIONS: dict[RoleName, str] = {
    RoleName.SUPER_ADMIN: "System Root Administrator with unrestricted operational authority and root bypass privileges.",
    RoleName.ADMIN: "System Administrator with comprehensive operational oversight, vetting, and audit authority.",
    RoleName.STAFF_USER: "Operational staff authorized for day-to-day business actions, profile views, and profile edits.",
    RoleName.PUBLIC_USER: "Default registered public or external user with baseline self-service capabilities.",
}


class ModuleName(str, Enum):
    """Functional system modules (matching src/modules directory names)."""
    AUTHENTICATION = "AUTHENTICATION"
    PROFILE = "PROFILE"
    SESSION = "SESSION"
    RBAC = "RBAC"
    SYSTEM = "SYSTEM"
    AUDIT_TRAIL = "AUDIT_TRAIL"
    MCP = "MCP"


MODULE_DESCRIPTIONS: dict[ModuleName, str] = {
    ModuleName.AUTHENTICATION: "User identity, credentials, registration onboarding, and access control.",
    ModuleName.PROFILE: "User profile records, personal metadata, and account settings.",
    ModuleName.SESSION: "Active login sessions, terminals, device tracking, and session revocation.",
    ModuleName.RBAC: "Role-Based Access Control hierarchy, permission catalog, and security assignments.",
    ModuleName.SYSTEM: "Core system health, operational parameters, and configuration services.",
    ModuleName.AUDIT_TRAIL: "System activity logging, event tracking, and operational audit inspection.",
    ModuleName.MCP: "MCP server catalog, tool risk governance, and user-scoped tool connections.",
}


class ResourceName(str, Enum):
    """
    Target resources / domain entities / endpoints.
    Each resource maps to an endpoint group across system modules.
    """
    USER = "USER"
    REGISTRATION = "REGISTRATION"
    ROLE = "ROLE"
    PERMISSION = "PERMISSION"
    SESSION = "SESSION"
    USER_ROLE = "USER_ROLE"
    ROLE_PERMISSION = "ROLE_PERMISSION"
    DIRECT_PERMISSION = "DIRECT_PERMISSION"
    CHANGE_REQUEST = "CHANGE_REQUEST"
    AUDIT_LOG = "AUDIT_LOG"
    EXPORT_JOB = "EXPORT_JOB"
    INTEGRITY_CHECK = "INTEGRITY_CHECK"
    MCP_SERVER = "MCP_SERVER"
    MCP_TOOL = "MCP_TOOL"
    MCP_CONNECTION = "MCP_CONNECTION"
    CONFIG = "CONFIG"


# Detailed descriptions for client UI and administrative metadata
RESOURCE_DESCRIPTIONS: dict[ResourceName, str] = {
    ResourceName.USER: "User account identity records and profile credentials.",
    ResourceName.REGISTRATION: "Pending user registration vetting and approvals.",
    ResourceName.ROLE: "Security roles grouping sets of permissions.",
    ResourceName.PERMISSION: "Granular access rights governing system module actions.",
    ResourceName.SESSION: "Active login sessions, terminals, and forced logouts.",
    ResourceName.USER_ROLE: "Assignment mapping connecting users to specific security roles.",
    ResourceName.ROLE_PERMISSION: "Assignment mapping granting specific permissions to security roles.",
    ResourceName.DIRECT_PERMISSION: "Direct custom user permission grants and explicit denials outside role defaults.",
    ResourceName.CHANGE_REQUEST: "Dual-authorization RBAC change requests requiring multi-tier hierarchical approval.",
    ResourceName.AUDIT_LOG: "Enterprise transaction and operational activity log stream.",
    ResourceName.EXPORT_JOB: "Asynchronous and on-demand audit log export tasks.",
    ResourceName.INTEGRITY_CHECK: "Log integrity verification and tamper detection checkpoints.",
    ResourceName.MCP_SERVER: "Admin-registered internal, self-hosted, and provider MCP servers.",
    ResourceName.MCP_TOOL: "Synced MCP tools, risk classifications, HIL defaults, and execution gates.",
    ResourceName.MCP_CONNECTION: "Per-user MCP server credential bindings and tool availability policies.",
    ResourceName.CONFIG: "Tier 1 dynamic runtime system configuration sections, history, imports, and rollbacks.",
}


class ActionName(str, Enum):
    """
    Actions performable on resources.
    Standard CRUD operations alongside administrative lifecycle operations.
    """
    # Standard CRUD & Administrative Lifecycle
    CREATE = "CREATE"          # Create draft or active records
    READ = "READ"              # Retrieve, inspect, or search records
    UPDATE = "UPDATE"          # Modify records
    DELETE = "DELETE"          # Purge or soft-delete records
    ACCEPT = "ACCEPT"          # Approve registration or workflow state
    REJECT = "REJECT"          # Decline or reject registration or workflow state
    APPROVE = "APPROVE"        # General administrative approval action
    ASSIGN = "ASSIGN"          # Assign role or permission links
    REVOKE = "REVOKE"          # Revoke assigned privileges or invalidate sessions
    GRANT = "GRANT"            # Grant specific privileges
    EXPORT = "EXPORT"          # Export records or report data
    IMPORT = "IMPORT"          # Import structured configuration or data payloads
    ROLLBACK = "ROLLBACK"      # Restore a previous immutable configuration snapshot
    EXECUTE = "EXECUTE"        # Invoke or execute a registered tool or automated action

    # Authentication & Security Lifecycle
    LOGIN = "LOGIN"                    # Successful user authentication
    FAILED_LOGIN = "FAILED_LOGIN"      # Unsuccessful authentication attempt
    LOGOUT = "LOGOUT"                  # Graceful session termination
    LOCKOUT = "LOCKOUT"                # Account lockout following repeated failed sign-ons
    PASSWORD_CHANGE = "PASSWORD_CHANGE"# Password update or reset
    FORCED_LOGOUT = "FORCED_LOGOUT"    # Administrative session termination
    ACCESS_DENIED = "ACCESS_DENIED"    # Security event: Attempted access to unauthorized resource


# Detailed descriptions for actions
ACTION_DESCRIPTIONS: dict[ActionName, str] = {
    ActionName.CREATE: "Create draft or active entity records",
    ActionName.READ: "Retrieve, view, or search records",
    ActionName.UPDATE: "Modify existing records",
    ActionName.DELETE: "Permanently delete or purge records",
    ActionName.ACCEPT: "Approve pending registration or workflow state",
    ActionName.REJECT: "Decline or reject pending registration or workflow",
    ActionName.APPROVE: "Approve requested administrative action or workflow",
    ActionName.ASSIGN: "Assign role or permission links to an entity",
    ActionName.REVOKE: "Revoke assigned privileges or invalidate sessions",
    ActionName.GRANT: "Grant specific privilege to a role or user",
    ActionName.EXPORT: "Generate and download exported file or data report",
    ActionName.IMPORT: "Import structured configuration or data payloads",
    ActionName.ROLLBACK: "Restore a previous immutable configuration snapshot",
    ActionName.EXECUTE: "Invoke or execute a registered tool or automated action",
    ActionName.LOGIN: "Successful user sign-on and session issuance",
    ActionName.FAILED_LOGIN: "Failed sign-on attempt with invalid credentials",
    ActionName.LOGOUT: "Explicit user sign-out and session invalidation",
    ActionName.LOCKOUT: "Account lockout following excessive failed sign-ons",
    ActionName.PASSWORD_CHANGE: "User credential modification or password reset",
    ActionName.FORCED_LOGOUT: "Administrative termination or revocation of active sessions",
    ActionName.ACCESS_DENIED: "Security event: Attempted access to an unauthorized endpoint or resource",
}


class SystemPermission(str, Enum):
    """
    Standard formatted permission strings: MODULE:RESOURCE:ACTION
    Format: ALL UPPERCASE. Used for type-safe code checks and DB seeding.
    """
    # Authentication & User Management
    AUTHENTICATION_USER_CREATE = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.USER.value}:{ActionName.CREATE.value}"
    AUTHENTICATION_USER_READ = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.USER.value}:{ActionName.READ.value}"
    AUTHENTICATION_USER_UPDATE = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.USER.value}:{ActionName.UPDATE.value}"
    AUTHENTICATION_USER_DELETE = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.USER.value}:{ActionName.DELETE.value}"

    # Registration & Role Approval Endpoints
    AUTHENTICATION_REGISTRATION_ACCEPT = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.REGISTRATION.value}:{ActionName.ACCEPT.value}"
    AUTHENTICATION_REGISTRATION_REJECT = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.REGISTRATION.value}:{ActionName.REJECT.value}"
    AUTHENTICATION_ROLE_GRANT = f"{ModuleName.AUTHENTICATION.value}:{ResourceName.ROLE.value}:{ActionName.GRANT.value}"

    # RBAC Module Endpoints
    RBAC_ROLE_READ = f"{ModuleName.RBAC.value}:{ResourceName.ROLE.value}:{ActionName.READ.value}"
    RBAC_ROLE_ASSIGN = f"{ModuleName.RBAC.value}:{ResourceName.USER_ROLE.value}:{ActionName.ASSIGN.value}"
    RBAC_PERMISSION_ASSIGN = f"{ModuleName.RBAC.value}:{ResourceName.ROLE_PERMISSION.value}:{ActionName.ASSIGN.value}"
    RBAC_DIRECT_PERMISSION_ASSIGN = f"{ModuleName.RBAC.value}:{ResourceName.DIRECT_PERMISSION.value}:{ActionName.ASSIGN.value}"
    RBAC_DIRECT_PERMISSION_REVOKE = f"{ModuleName.RBAC.value}:{ResourceName.DIRECT_PERMISSION.value}:{ActionName.REVOKE.value}"
    RBAC_CHANGE_REQUEST_READ = f"{ModuleName.RBAC.value}:{ResourceName.CHANGE_REQUEST.value}:{ActionName.READ.value}"
    RBAC_CHANGE_REQUEST_APPROVE = f"{ModuleName.RBAC.value}:{ResourceName.CHANGE_REQUEST.value}:{ActionName.ACCEPT.value}"
    RBAC_CHANGE_REQUEST_REJECT = f"{ModuleName.RBAC.value}:{ResourceName.CHANGE_REQUEST.value}:{ActionName.REJECT.value}"

    # Profile Module
    PROFILE_USER_READ = f"{ModuleName.PROFILE.value}:{ResourceName.USER.value}:{ActionName.READ.value}"
    PROFILE_USER_UPDATE = f"{ModuleName.PROFILE.value}:{ResourceName.USER.value}:{ActionName.UPDATE.value}"

    # Session Monitoring Module
    SESSION_SESSION_READ = f"{ModuleName.SESSION.value}:{ResourceName.SESSION.value}:{ActionName.READ.value}"
    SESSION_SESSION_REVOKE = f"{ModuleName.SESSION.value}:{ResourceName.SESSION.value}:{ActionName.REVOKE.value}"

    # Audit Trail Module
    AUDIT_TRAIL_AUDIT_LOG_READ = f"{ModuleName.AUDIT_TRAIL.value}:{ResourceName.AUDIT_LOG.value}:{ActionName.READ.value}"
    AUDIT_TRAIL_AUDIT_LOG_EXPORT = f"{ModuleName.AUDIT_TRAIL.value}:{ResourceName.AUDIT_LOG.value}:{ActionName.EXPORT.value}"
    AUDIT_TRAIL_INTEGRITY_READ = f"{ModuleName.AUDIT_TRAIL.value}:{ResourceName.INTEGRITY_CHECK.value}:{ActionName.READ.value}"

    # MCP Server Registry, Tool Governance & User Connections
    MCP_SERVER_CREATE = f"{ModuleName.MCP.value}:{ResourceName.MCP_SERVER.value}:{ActionName.CREATE.value}"
    MCP_SERVER_READ = f"{ModuleName.MCP.value}:{ResourceName.MCP_SERVER.value}:{ActionName.READ.value}"
    MCP_SERVER_UPDATE = f"{ModuleName.MCP.value}:{ResourceName.MCP_SERVER.value}:{ActionName.UPDATE.value}"
    MCP_SERVER_DELETE = f"{ModuleName.MCP.value}:{ResourceName.MCP_SERVER.value}:{ActionName.DELETE.value}"
    MCP_TOOL_READ = f"{ModuleName.MCP.value}:{ResourceName.MCP_TOOL.value}:{ActionName.READ.value}"
    MCP_TOOL_UPDATE = f"{ModuleName.MCP.value}:{ResourceName.MCP_TOOL.value}:{ActionName.UPDATE.value}"
    MCP_TOOL_EXECUTE = f"{ModuleName.MCP.value}:{ResourceName.MCP_TOOL.value}:{ActionName.EXECUTE.value}"
    MCP_CONNECTION_CREATE = f"{ModuleName.MCP.value}:{ResourceName.MCP_CONNECTION.value}:{ActionName.CREATE.value}"
    MCP_CONNECTION_READ = f"{ModuleName.MCP.value}:{ResourceName.MCP_CONNECTION.value}:{ActionName.READ.value}"
    MCP_CONNECTION_UPDATE = f"{ModuleName.MCP.value}:{ResourceName.MCP_CONNECTION.value}:{ActionName.UPDATE.value}"
    MCP_CONNECTION_DELETE = f"{ModuleName.MCP.value}:{ResourceName.MCP_CONNECTION.value}:{ActionName.DELETE.value}"

    # System Runtime Configuration Module
    SYSTEM_CONFIG_READ = f"{ModuleName.SYSTEM.value}:{ResourceName.CONFIG.value}:{ActionName.READ.value}"
    SYSTEM_CONFIG_UPDATE = f"{ModuleName.SYSTEM.value}:{ResourceName.CONFIG.value}:{ActionName.UPDATE.value}"
    SYSTEM_CONFIG_ROLLBACK = f"{ModuleName.SYSTEM.value}:{ResourceName.CONFIG.value}:{ActionName.ROLLBACK.value}"
    SYSTEM_CONFIG_IMPORT = f"{ModuleName.SYSTEM.value}:{ResourceName.CONFIG.value}:{ActionName.IMPORT.value}"


class AuditSeverity(str, Enum):
    """Statutory and operational log severity levels."""
    INFO = "INFO"
    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


# Bulk Default Permissions per Role (Source of Truth for initial/bulk access)
ROLE_DEFAULT_PERMISSIONS: dict[RoleName, set[SystemPermission]] = {
    RoleName.STAFF_USER: {
        SystemPermission.PROFILE_USER_READ,
        SystemPermission.PROFILE_USER_UPDATE,
        SystemPermission.MCP_SERVER_READ,
        SystemPermission.MCP_TOOL_READ,
        SystemPermission.MCP_TOOL_EXECUTE,
        SystemPermission.MCP_CONNECTION_CREATE,
        SystemPermission.MCP_CONNECTION_READ,
        SystemPermission.MCP_CONNECTION_UPDATE,
        SystemPermission.MCP_CONNECTION_DELETE,
        SystemPermission.SYSTEM_CONFIG_READ,
        SystemPermission.SYSTEM_CONFIG_UPDATE,
    },
    RoleName.ADMIN: {
        SystemPermission.AUTHENTICATION_USER_READ,
        SystemPermission.AUTHENTICATION_REGISTRATION_ACCEPT,
        SystemPermission.AUTHENTICATION_REGISTRATION_REJECT,
        SystemPermission.AUTHENTICATION_ROLE_GRANT,
        SystemPermission.RBAC_ROLE_READ,
        SystemPermission.RBAC_ROLE_ASSIGN,
        SystemPermission.RBAC_PERMISSION_ASSIGN,
        SystemPermission.RBAC_DIRECT_PERMISSION_ASSIGN,
        SystemPermission.RBAC_DIRECT_PERMISSION_REVOKE,
        SystemPermission.RBAC_CHANGE_REQUEST_READ,
        SystemPermission.PROFILE_USER_READ,
        SystemPermission.PROFILE_USER_UPDATE,
        SystemPermission.SESSION_SESSION_READ,
        SystemPermission.SESSION_SESSION_REVOKE,
        SystemPermission.AUDIT_TRAIL_AUDIT_LOG_READ,
        SystemPermission.AUDIT_TRAIL_AUDIT_LOG_EXPORT,
        SystemPermission.AUDIT_TRAIL_INTEGRITY_READ,
        SystemPermission.MCP_SERVER_CREATE,
        SystemPermission.MCP_SERVER_READ,
        SystemPermission.MCP_SERVER_UPDATE,
        SystemPermission.MCP_SERVER_DELETE,
        SystemPermission.MCP_TOOL_READ,
        SystemPermission.MCP_TOOL_UPDATE,
        SystemPermission.MCP_TOOL_EXECUTE,
        SystemPermission.MCP_CONNECTION_CREATE,
        SystemPermission.MCP_CONNECTION_READ,
        SystemPermission.MCP_CONNECTION_UPDATE,
        SystemPermission.MCP_CONNECTION_DELETE,
        SystemPermission.SYSTEM_CONFIG_READ,
        SystemPermission.SYSTEM_CONFIG_UPDATE,
    },
    RoleName.SUPER_ADMIN: set(SystemPermission),
    RoleName.PUBLIC_USER: set(),
}


def build_rbac_hierarchy() -> list[dict]:
    """
    Constructs the hierarchical Module -> Resource -> Action tree directly from enums.
    
    Structure:
    [
      {
        "name": "AUTHENTICATION",
        "description": "...",
        "resources": [
          {
            "name": "REGISTRATION",
            "description": "...",
            "actions": [
              {
                "name": "ACCEPT",
                "description": "Approve pending registration",
                "permission": "AUTHENTICATION:REGISTRATION:ACCEPT"
              }
            ]
          }
        ]
      }
    ]
    """
    # Group permissions by module and resource
    tree: dict[str, dict[str, list[dict]]] = {}
    for p_enum in SystemPermission:
        parts = p_enum.value.split(":")
        if len(parts) != 3:
            continue
        mod, res, act = parts[0], parts[1], parts[2]

        if mod not in tree:
            tree[mod] = {}
        if res not in tree[mod]:
            tree[mod][res] = []

        act_desc = ""
        try:
            act_desc = ACTION_DESCRIPTIONS.get(ActionName(act), f"Perform {act} action")
        except ValueError:
            act_desc = f"Perform {act} action"

        tree[mod][res].append({
            "name": act,
            "description": act_desc,
            "permission": p_enum.value,
        })

    modules_output: list[dict] = []
    for mod_enum in ModuleName:
        mod_key = mod_enum.value
        if mod_key not in tree:
            continue

        mod_desc = MODULE_DESCRIPTIONS.get(mod_enum, f"{mod_key} module operations.")
        resources_list: list[dict] = []

        for res_enum in ResourceName:
            res_key = res_enum.value
            if res_key not in tree[mod_key]:
                continue

            res_desc = RESOURCE_DESCRIPTIONS.get(res_enum, f"{res_key} resource endpoints.")
            resources_list.append({
                "name": res_key,
                "description": res_desc,
                "actions": tree[mod_key][res_key],
            })

        modules_output.append({
            "name": mod_key,
            "description": mod_desc,
            "resources": resources_list,
        })

    return modules_output
