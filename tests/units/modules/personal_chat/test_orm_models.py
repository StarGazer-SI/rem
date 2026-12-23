import importlib.util
from pathlib import Path

from sqlalchemy import Numeric
from sqlalchemy.orm import configure_mappers

from base.postgres_base import Base
import modules.mcp_server.model as mcp_model
import modules.personal_chat.agent.model as agent_model
import modules.personal_chat.chat.model as chat_model
import modules.coworkspace.model as docs_model
import modules.rag.ingestion_pipeline.model  # noqa: F401
import modules.system.audit_trail.audit_trail_model  # noqa: F401
import modules.system.authentication.auth_model  # noqa: F401
import modules.system.profile.user_profile_model  # noqa: F401
import modules.system.rbac.rbac_model  # noqa: F401
import modules.system.session.session_model  # noqa: F401
from modules.router.personal_chat.schema import PipelineRoute as RouterPipelineRoute
from shares.route_enums import PipelineRoute as SharedPipelineRoute


EXPECTED_PHASE_1_TABLES = {
    "chat.folders",
    "chat.conversations",
    "chat.messages",
    "chat.message_citations",
    "chat.folder_documents",
    "chat.conversation_documents",
    "chat.workspace_documents",
    "chat.document_revisions",
    "agent.agent_runs",
    "agent.agent_steps",
    "agent.hil_approvals",
    "mcp.mcp_servers",
    "mcp.mcp_tools",
    "mcp.mcp_server_assignments",
    "mcp.mcp_tool_assignments",
    "mcp.user_mcp_connections",
    "mcp.user_tool_policies",
}


def test_phase_1_mappers_and_tables_registered() -> None:
    configure_mappers()
    phase_1_tables = {
        key for key in Base.metadata.tables if key.split(".")[0] in {"chat", "agent", "mcp"}
    }
    assert phase_1_tables == EXPECTED_PHASE_1_TABLES


def test_pipeline_route_is_shared_from_route_enums() -> None:
    assert SharedPipelineRoute is RouterPipelineRoute
    assert SharedPipelineRoute is agent_model.PipelineRoute
    assert [r.value for r in SharedPipelineRoute] == [
        "snapshot",
        "single_step",
        "multi_step",
        "agentic",
    ]


def test_every_phase_1_foreign_key_has_backing_index_or_pk_or_uq() -> None:
    for table_key in EXPECTED_PHASE_1_TABLES:
        table = Base.metadata.tables[table_key]
        pk_cols = [c.name for c in table.primary_key.columns]
        indexed_cols = set()
        if pk_cols:
            indexed_cols.add(pk_cols[0])
        for idx in table.indexes:
            indexed_cols.update(c.name for c in idx.columns)
        for constraint in table.constraints:
            if hasattr(constraint, "columns") and constraint.__class__.__name__ == "UniqueConstraint":
                cols = [c.name for c in constraint.columns]
                if cols:
                    indexed_cols.add(cols[0])

        for fk in table.foreign_keys:
            assert fk.parent.name in indexed_cols, (
                f"Unindexed foreign key {table_key}.{fk.parent.name}"
            )


def test_monetary_and_score_columns_use_numeric_not_float() -> None:
    cost_col = agent_model.AgentRun.__table__.c.estimated_cost_usd
    score_col = chat_model.MessageCitation.__table__.c.relevance_score
    assert isinstance(cost_col.type, Numeric)
    assert cost_col.type.precision == 12
    assert cost_col.type.scale == 6
    assert isinstance(score_col.type, Numeric)
    assert score_col.type.precision == 6
    assert score_col.type.scale == 5


def test_hil_partial_pending_index_and_circular_fks_configured() -> None:
    hil_indexes = {idx.name: idx for idx in agent_model.HILApproval.__table__.indexes}
    assert "ix_agent_hil_conv_pending" in hil_indexes
    where_clause = hil_indexes["ix_agent_hil_conv_pending"].dialect_options["postgresql"]["where"]
    assert "pending" in str(where_clause)

    conv_fks = {fk.name: fk for fk in chat_model.Conversation.__table__.foreign_keys}
    assert conv_fks["fk_conversations_active_leaf_message_id_messages"].use_alter is True
    assert conv_fks["fk_conversations_forked_from_message_id_messages"].use_alter is True

    doc_fks = {fk.name: fk for fk in docs_model.WorkspaceDocument.__table__.foreign_keys}
    assert doc_fks["fk_workspace_documents_current_revision_id_document_revisions"].use_alter is True


def test_mcp_models_live_in_mcp_server_module_and_use_binary_credentials() -> None:
    assert mcp_model.MCPServer.__module__ == "modules.mcp_server.model"
    assert mcp_model.UserMCPConnection.__table__.c.encrypted_credentials.type.python_type is bytes


def test_alembic_migration_module_loads_cleanly() -> None:
    migration_path = (
        Path(__file__).resolve().parents[4]
        / "alembic"
        / "versions"
        / "7d15dd5e5111_add_phase_1_chat_agent_and_mcp_models.py"
    )
    spec = importlib.util.spec_from_file_location("phase1_migration", migration_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.revision == "7d15dd5e5111"
    assert module.down_revision == "f4a7c2d9e1b3"
    assert callable(module.upgrade)
    assert callable(module.downgrade)
