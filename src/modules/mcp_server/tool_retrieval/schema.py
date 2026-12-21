from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from modules.mcp_server.model import MCPApprovalMode, MCPToolRisk


_UNSUPPORTED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "$schema",
        "$defs",
        "definitions",
        "title",
        "additionalProperties",
        "default",
        "exclusiveMinimum",
        "exclusiveMaximum",
    }
)


def sanitize_openai_parameters_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize Pydantic v2 JSON Schema into strict cross-provider OpenAI function schema.

    Flattens nullable `anyOf`/`oneOf` unions (`[{"type": "string"}, {"type": "null"}]` ->
    `{"type": "string"}`), resolves local `$ref` pointers, and strips keywords rejected by
    strict OpenAI-compatible gateways (e.g., Google Gemini, Ollama, vLLM).
    """
    if not isinstance(schema, dict) or not schema:
        return {"type": "object", "properties": {}}

    defs = schema.get("$defs") or schema.get("definitions") or {}

    def _clean(node: Any) -> Any:
        if isinstance(node, list):
            return [_clean(item) for item in node]
        if not isinstance(node, dict):
            return node

        # Resolve local $ref
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            ref_name = ref.rsplit("/", 1)[-1]
            target = defs.get(ref_name)
            if isinstance(target, dict):
                merged = dict(target)
                for k, v in node.items():
                    if k != "$ref":
                        merged[k] = v
                return _clean(merged)

        # Flatten nullable anyOf / oneOf unions
        for union_key in ("anyOf", "oneOf"):
            variants = node.get(union_key)
            if isinstance(variants, list) and variants:
                non_null = [
                    v
                    for v in variants
                    if not (isinstance(v, dict) and v.get("type") == "null")
                ]
                chosen = non_null[0] if non_null else {"type": "string"}
                merged = dict(chosen) if isinstance(chosen, dict) else {"type": "string"}
                for k, v in node.items():
                    if k not in (union_key, "default", "title"):
                        merged.setdefault(k, v)
                return _clean(merged)

        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _UNSUPPORTED_SCHEMA_KEYS:
                continue
            if k == "properties" and isinstance(v, dict):
                out["properties"] = {pk: _clean(pv) for pk, pv in v.items()}
            elif k == "items":
                out["items"] = _clean(v)
            else:
                out[k] = _clean(v)
        return out

    cleaned = _clean(schema)
    if not isinstance(cleaned, dict):
        return {"type": "object", "properties": {}}
    cleaned.setdefault("type", "object")
    if cleaned.get("type") == "object":
        cleaned.setdefault("properties", {})
    return cleaned


class ToolCatalogItem(BaseModel):
    """Canonical internal representation of an authorized MCP tool for indexing and routing."""

    tool_id: str = Field(
        description="Canonical tool ID (usually str(mcp_tools.id) UUID).",
    )
    server_id: str | None = Field(
        default=None,
        description="Owning MCP server UUID string when persisted in mcp.mcp_servers.",
    )
    server_slug: str = Field(default="", description="Owning MCP server slug.")
    server_name: str = Field(default="", description="Human-readable MCP server name.")
    tool_name: str = Field(description="Exact MCP tool invocation name.")
    display_name: str | None = Field(default=None, description="Optional friendly title.")
    description: str = Field(description="Context-rich tool description.")
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
        description="Full JSON Schema for the tool's input arguments.",
    )
    risk_level: MCPToolRisk = Field(default=MCPToolRisk.READ_ONLY)
    effective_approval_mode: MCPApprovalMode = Field(
        default=MCPApprovalMode.AUTO_APPROVE
    )
    is_enabled_globally: bool = Field(default=True)

    @property
    def requires_approval(self) -> bool:
        return (
            self.risk_level == MCPToolRisk.DESTRUCTIVE
            or self.effective_approval_mode == MCPApprovalMode.REQUIRE_HIL
        )

    def to_planner_spec(self) -> dict[str, Any]:
        """Full tool descriptor passed to the planner once selected."""
        return {
            "tool_name": self.tool_name,
            "description": self.description,
            "input_schema": dict(self.input_schema or {}),
            "requires_approval": self.requires_approval,
        }

    def to_openai_tool_schema(self) -> dict[str, Any]:
        """Cross-provider OpenAI function-calling schema for tool argument binding."""
        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.description,
                "parameters": sanitize_openai_parameters_schema(self.input_schema),
            },
        }


class ToolRetrievalHit(BaseModel):
    """One candidate tool returned from Qdrant hybrid search before full hydration."""

    tool_id: str
    tool_name: str
    server_id: str | None = None
    retrieval_text: str = ""
    rrf_score: float = 0.0
    rerank_score: float | None = None


class ToolSelectionResult(BaseModel):
    """Outcome of AdaptiveToolRetriever for one or more model thoughts."""

    tools: list[ToolCatalogItem] = Field(default_factory=list)
    bypassed_retrieval: bool = False
    used_fallback: bool = False
    queries_run: list[str] = Field(default_factory=list)


class ToolIndexSyncResult(BaseModel):
    """Summary returned by ToolCatalogIndexer upsert/delete operations."""

    upserted: int = 0
    skipped_unchanged: int = 0
    deleted: int = 0
    skipped_disabled: bool = False


def normalize_id_str(value: UUID | str | None) -> str | None:
    if value is None:
        return None
    return str(value)


__all__ = [
    "ToolCatalogItem",
    "ToolRetrievalHit",
    "ToolSelectionResult",
    "ToolIndexSyncResult",
    "normalize_id_str",
]
