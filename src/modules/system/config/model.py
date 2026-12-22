from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum as PyEnum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Sequence,
    String,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk

if TYPE_CHECKING:
    from modules.system.authentication.auth_model import User

SYSTEM_SCHEMA = "system"

CONFIG_VERSION_SEQ = Sequence("config_version_seq", schema=SYSTEM_SCHEMA)


class ConfigScopeType(str, PyEnum):
    """Configuration scope tier (Phase 1 activates SYSTEM; Phase 2 unlocks WORKSPACE)."""

    SYSTEM = "SYSTEM"
    WORKSPACE = "WORKSPACE"


class ConfigSnapshotAction(str, PyEnum):
    """Mutation action recorded in immutable system configuration snapshots."""

    UPDATE = "UPDATE"
    RESET = "RESET"
    IMPORT = "IMPORT"
    ROLLBACK = "ROLLBACK"
    SEED = "SEED"


CONFIG_SCOPE_TYPE_ENUM = SAEnum(
    ConfigScopeType,
    name="config_scope_type_enum",
    schema=SYSTEM_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)

CONFIG_SNAPSHOT_ACTION_ENUM = SAEnum(
    ConfigSnapshotAction,
    name="config_snapshot_action_enum",
    schema=SYSTEM_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)


class SystemConfigEntry(Base, TimestampMixin):
    """Active sparse Tier 1 runtime configuration override for a typed domain section."""

    __tablename__ = "config_entries"
    __table_args__ = (
        CheckConstraint(
            "(scope_type = 'SYSTEM' AND scope_id IS NULL) "
            "OR (scope_type <> 'SYSTEM' AND scope_id IS NOT NULL)",
            name="ck_sys_cfg_scope_id_consistency",
        ),
        Index(
            "uq_sys_cfg_system_section",
            "section",
            unique=True,
            postgresql_where=text("scope_type = 'SYSTEM' AND scope_id IS NULL"),
        ),
        Index(
            "uq_sys_cfg_scoped_section",
            "scope_type",
            "scope_id",
            "section",
            unique=True,
            postgresql_where=text("scope_id IS NOT NULL"),
        ),
        Index("ix_sys_cfg_entries_version", "version"),
        Index("ix_sys_cfg_entries_updated_by", "updated_by_id"),
        {"schema": SYSTEM_SCHEMA},
    )

    id: Mapped[uuid_pk]
    scope_type: Mapped[ConfigScopeType] = mapped_column(
        CONFIG_SCOPE_TYPE_ENUM,
        default=ConfigScopeType.SYSTEM,
        server_default=text("'SYSTEM'"),
        nullable=False,
    )
    scope_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    section: Mapped[str] = mapped_column(String(80), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(
        BigInteger,
        CONFIG_VERSION_SEQ,
        server_default=CONFIG_VERSION_SEQ.next_value(),
        nullable=False,
    )
    updated_by_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    updated_reason: Mapped[str] = mapped_column(String(255), nullable=False)

    updated_by: Mapped["User | None"] = relationship(
        "User",
        foreign_keys=[updated_by_id],
        viewonly=True,
    )


class SystemConfigSnapshot(Base):
    """Immutable append-only history of Tier 1 configuration mutations for audit and 1-click rollback."""

    __tablename__ = "config_snapshots"
    __table_args__ = (
        CheckConstraint(
            "(scope_type = 'SYSTEM' AND scope_id IS NULL) "
            "OR (scope_type <> 'SYSTEM' AND scope_id IS NOT NULL)",
            name="ck_sys_cfg_snap_scope_id_consistency",
        ),
        Index(
            "ix_sys_cfg_snapshots_section_created",
            "section",
            text("created_at DESC"),
        ),
        Index("ix_sys_cfg_snapshots_changed_by", "changed_by_id"),
        {"schema": SYSTEM_SCHEMA},
    )

    id: Mapped[uuid_pk]
    version: Mapped[int] = mapped_column(
        BigInteger,
        unique=True,
        index=True,
        nullable=False,
    )
    scope_type: Mapped[ConfigScopeType] = mapped_column(
        CONFIG_SCOPE_TYPE_ENUM,
        default=ConfigScopeType.SYSTEM,
        server_default=text("'SYSTEM'"),
        nullable=False,
    )
    scope_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    section: Mapped[str] = mapped_column(String(80), nullable=False)
    action: Mapped[ConfigSnapshotAction] = mapped_column(
        CONFIG_SNAPSHOT_ACTION_ENUM,
        nullable=False,
    )
    previous_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    new_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    changed_by_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=text("now()"),
        nullable=False,
    )

    changed_by: Mapped["User | None"] = relationship(
        "User",
        foreign_keys=[changed_by_id],
        viewonly=True,
    )


__all__ = [
    "CONFIG_SCOPE_TYPE_ENUM",
    "CONFIG_SNAPSHOT_ACTION_ENUM",
    "CONFIG_VERSION_SEQ",
    "ConfigScopeType",
    "ConfigSnapshotAction",
    "SYSTEM_SCHEMA",
    "SystemConfigEntry",
    "SystemConfigSnapshot",
]
