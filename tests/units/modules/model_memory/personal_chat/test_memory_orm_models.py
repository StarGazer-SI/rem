import importlib.util
from pathlib import Path

from sqlalchemy.orm import configure_mappers

from base.postgres_base import Base
import modules.mcp_server.model  # noqa: F401
import modules.model_memory.personal_chat.model as memory_model
import modules.personal_chat.agent.model  # noqa: F401
import modules.personal_chat.chat.model  # noqa: F401
import modules.coworkspace.model  # noqa: F401
import modules.rag.ingestion_pipeline.model  # noqa: F401
import modules.system.audit_trail.audit_trail_model  # noqa: F401
import modules.system.authentication.auth_model  # noqa: F401
import modules.system.profile.user_profile_model  # noqa: F401
import modules.system.rbac.rbac_model  # noqa: F401
import modules.system.session.session_model  # noqa: F401


EXPECTED_MEMORY_TABLES = {
    "memory.conversation_topics",
    "memory.memory_turns",
    "memory.memory_turn_topics",
}


def test_memory_mappers_and_tables_registered() -> None:
    configure_mappers()
    memory_tables = {
        key for key in Base.metadata.tables if key.startswith("memory.")
    }
    assert memory_tables == EXPECTED_MEMORY_TABLES


def test_every_memory_foreign_key_has_backing_index_or_pk_or_uq() -> None:
    for table_key in EXPECTED_MEMORY_TABLES:
        table = Base.metadata.tables[table_key]
        pk_cols = [c.name for c in table.primary_key.columns]
        indexed_cols = set()
        if pk_cols:
            indexed_cols.add(pk_cols[0])
        for idx in table.indexes:
            indexed_cols.update(c.name for c in idx.columns)
        for constraint in table.constraints:
            if (
                hasattr(constraint, "columns")
                and constraint.__class__.__name__ == "UniqueConstraint"
            ):
                cols = [c.name for c in constraint.columns]
                if cols:
                    indexed_cols.add(cols[0])

        for fk in table.foreign_keys:
            assert fk.parent.name in indexed_cols, (
                f"Unindexed foreign key {table_key}.{fk.parent.name}"
            )


def test_partial_unique_indexes_and_idempotency_constraints_exist() -> None:
    topic_indexes = {
        idx.name: idx for idx in memory_model.ConversationTopic.__table__.indexes
    }
    assert "ix_mem_topics_conv_focus" in topic_indexes
    focus_idx = topic_indexes["ix_mem_topics_conv_focus"]
    assert focus_idx.unique is True
    assert "is_current_focus = true" in str(
        focus_idx.dialect_options["postgresql"]["where"]
    )

    link_indexes = {
        idx.name: idx for idx in memory_model.MemoryTurnTopic.__table__.indexes
    }
    assert "ix_mem_turn_topics_primary" in link_indexes
    primary_idx = link_indexes["ix_mem_turn_topics_primary"]
    assert primary_idx.unique is True
    assert "is_primary = true" in str(
        primary_idx.dialect_options["postgresql"]["where"]
    )

    turn_uqs = {
        c.name: [col.name for col in c.columns]
        for c in memory_model.MemoryTurn.__table__.constraints
        if c.__class__.__name__ == "UniqueConstraint"
    }
    assert turn_uqs["uq_memory_turns_conv_assistant_msg"] == [
        "conversation_id",
        "assistant_message_id",
    ]


def test_memory_cascade_and_set_null_foreign_key_rules() -> None:
    topic_fks = {
        fk.parent.name: (fk.target_fullname, fk.ondelete)
        for fk in memory_model.ConversationTopic.__table__.foreign_keys
    }
    assert topic_fks["conversation_id"] == ("chat.conversations.id", "CASCADE")
    assert topic_fks["owner_user_id"] == ("auth.users.id", "CASCADE")

    turn_fks = {
        fk.parent.name: (fk.target_fullname, fk.ondelete)
        for fk in memory_model.MemoryTurn.__table__.foreign_keys
    }
    assert turn_fks["conversation_id"] == ("chat.conversations.id", "CASCADE")
    assert turn_fks["owner_user_id"] == ("auth.users.id", "CASCADE")
    assert turn_fks["user_message_id"] == ("chat.messages.id", "SET NULL")
    assert turn_fks["assistant_message_id"] == ("chat.messages.id", "SET NULL")

    link_fks = {
        fk.parent.name: (fk.target_fullname, fk.ondelete)
        for fk in memory_model.MemoryTurnTopic.__table__.foreign_keys
    }
    assert link_fks["turn_id"] == ("memory.memory_turns.id", "CASCADE")
    assert link_fks["topic_id"] == ("memory.conversation_topics.id", "CASCADE")


def test_memory_alembic_migration_loads_cleanly() -> None:
    migration_path = (
        Path(__file__).resolve().parents[5]
        / "alembic"
        / "versions"
        / "b856c50a4382_add_memory_topic_buckets_models.py"
    )
    spec = importlib.util.spec_from_file_location("memory_migration", migration_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.revision == "b856c50a4382"
    assert module.down_revision == "7d15dd5e5111"
    assert callable(module.upgrade)
    assert callable(module.downgrade)
