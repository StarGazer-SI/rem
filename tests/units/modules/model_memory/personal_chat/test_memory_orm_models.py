import importlib.util
from pathlib import Path

from sqlalchemy.orm import configure_mappers

from base.postgres_base import Base
import modules.coworkspace.model  # noqa: F401
import modules.mcp_server.model  # noqa: F401
import modules.model_memory.personal_chat.model as memory_model
import modules.personal_chat.agent.model  # noqa: F401
import modules.personal_chat.chat.model  # noqa: F401
import modules.rag.ingestion_pipeline.model  # noqa: F401
import modules.system.audit_trail.audit_trail_model  # noqa: F401
import modules.system.authentication.auth_model  # noqa: F401
import modules.system.profile.user_profile_model  # noqa: F401
import modules.system.rbac.rbac_model  # noqa: F401
import modules.system.session.session_model  # noqa: F401


EXPECTED_MEMORY_TABLES = {
    "memory.conversation_topics",
    "memory.memory_turns",
    "memory.sync_outbox",
    "memory.user_memories",
    "memory.folder_memories",
}


def test_memory_mappers_and_tables_registered() -> None:
    configure_mappers()
    memory_tables = {
        key for key in Base.metadata.tables if key.startswith("memory.")
    }
    assert EXPECTED_MEMORY_TABLES.issubset(memory_tables)
    assert "memory.memory_turn_topics" not in Base.metadata.tables


def test_topic_bucket_v2_columns_present_and_legacy_columns_removed() -> None:
    topic_cols = set(memory_model.ConversationTopic.__table__.columns.keys())
    assert {
        "uncompacted_token_est",
        "needs_recompaction",
        "qdrant_synced_version",
    }.issubset(topic_cols)
    assert "structured_facts" not in topic_cols

    turn_cols = set(memory_model.MemoryTurn.__table__.columns.keys())
    assert {
        "topic_id",
        "secondary_topic_id",
        "is_compacted",
        "token_count",
        "action_trace",
    }.issubset(turn_cols)
    assert "summary" not in turn_cols
    assert "qdrant_point_id" not in turn_cols

    outbox_cols = set(memory_model.MemorySyncOutbox.__table__.columns.keys())
    assert {
        "id",
        "owner_user_id",
        "conversation_id",
        "topic_id",
        "op",
        "payload",
        "attempts",
    }.issubset(outbox_cols)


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


def test_partial_unique_and_composite_indexes_exist() -> None:
    topic_indexes = {
        idx.name: idx for idx in memory_model.ConversationTopic.__table__.indexes
    }
    assert "ix_mem_topics_conv_focus" in topic_indexes
    focus_idx = topic_indexes["ix_mem_topics_conv_focus"]
    assert focus_idx.unique is True
    assert "is_current_focus = true" in str(
        focus_idx.dialect_options["postgresql"]["where"]
    )

    turn_indexes = {
        idx.name: idx for idx in memory_model.MemoryTurn.__table__.indexes
    }
    assert "ix_mem_turns_topic_uncompacted" in turn_indexes
    uncomp_idx = turn_indexes["ix_mem_turns_topic_uncompacted"]
    assert [c.name for c in uncomp_idx.columns] == [
        "topic_id",
        "is_active_branch",
        "is_compacted",
        "turn_index",
    ]
    assert "ix_mem_turns_secondary_topic" in turn_indexes

    turn_uqs = {
        c.name: [col.name for col in c.columns]
        for c in memory_model.MemoryTurn.__table__.constraints
        if c.__class__.__name__ == "UniqueConstraint"
    }
    assert turn_uqs["uq_memory_turns_conv_assistant_msg"] == [
        "conversation_id",
        "assistant_message_id",
    ]

    outbox_indexes = {
        idx.name: idx for idx in memory_model.MemorySyncOutbox.__table__.indexes
    }
    assert "ix_mem_outbox_conv_created" in outbox_indexes
    assert "ix_mem_outbox_created" in outbox_indexes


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
    assert turn_fks["topic_id"] == ("memory.conversation_topics.id", "SET NULL")
    assert turn_fks["secondary_topic_id"] == ("memory.conversation_topics.id", "SET NULL")
    assert turn_fks["user_message_id"] == ("chat.messages.id", "SET NULL")
    assert turn_fks["assistant_message_id"] == ("chat.messages.id", "SET NULL")


def test_memory_alembic_migrations_load_cleanly() -> None:
    versions_dir = Path(__file__).resolve().parents[5] / "alembic" / "versions"

    v1_path = versions_dir / "b856c50a4382_add_memory_topic_buckets_models.py"
    spec_v1 = importlib.util.spec_from_file_location("memory_migration_v1", v1_path)
    assert spec_v1 is not None and spec_v1.loader is not None
    mod_v1 = importlib.util.module_from_spec(spec_v1)
    spec_v1.loader.exec_module(mod_v1)
    assert mod_v1.revision == "b856c50a4382"
    assert callable(mod_v1.upgrade) and callable(mod_v1.downgrade)

    v2_path = versions_dir / "b2d4e6f80912_topic_bucket_v2_memory_architecture.py"
    spec_v2 = importlib.util.spec_from_file_location("memory_migration_v2", v2_path)
    assert spec_v2 is not None and spec_v2.loader is not None
    mod_v2 = importlib.util.module_from_spec(spec_v2)
    spec_v2.loader.exec_module(mod_v2)
    assert mod_v2.revision == "b2d4e6f80912"
    assert mod_v2.down_revision == "a1c2e3f4b506"
    assert callable(mod_v2.upgrade) and callable(mod_v2.downgrade)

    v3_path = versions_dir / "c3e5f7a91024_add_user_and_folder_memories.py"
    spec_v3 = importlib.util.spec_from_file_location("memory_migration_v3", v3_path)
    assert spec_v3 is not None and spec_v3.loader is not None
    mod_v3 = importlib.util.module_from_spec(spec_v3)
    spec_v3.loader.exec_module(mod_v3)
    assert mod_v3.revision == "c3e5f7a91024"
    assert mod_v3.down_revision == "b2d4e6f80912"
    assert callable(mod_v3.upgrade) and callable(mod_v3.downgrade)
