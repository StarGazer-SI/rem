from fastmcp import FastMCP

from core.settings import settings
from modules.mcp_server.resources.document_retrieval.tool import document_retrieval_mcp
from modules.mcp_server.resources.duckdb_sql.tool import duckdb_sql_mcp
from modules.mcp_server.resources.image_vision.tool import image_vision_mcp
from modules.mcp_server.resources.turn_memory.tool import turn_memory_mcp
from modules.mcp_server.resources.web_search.tool import web_search_mcp
from modules.mcp_server.resources.workspace_documents.tool import (
    workspace_documents_mcp,
)


def create_mcp_server(name: str | None = None) -> FastMCP:
    """Create a FastMCP server instance."""
    return FastMCP(name=name or f"{settings.APP_NAME}-mcp")


mcp: FastMCP = create_mcp_server()
mcp.mount(duckdb_sql_mcp)
mcp.mount(document_retrieval_mcp)
mcp.mount(turn_memory_mcp)
mcp.mount(image_vision_mcp)
mcp.mount(workspace_documents_mcp)
mcp.mount(web_search_mcp)

mcp_http_app = mcp.http_app(path="/")
