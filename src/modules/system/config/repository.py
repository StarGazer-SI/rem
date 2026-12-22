from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import Depends
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from modules.system.config.model import (
    CONFIG_VERSION_SEQ,
    ConfigScopeType,
    ConfigSnapshotAction,
    SystemConfigEntry,
    SystemConfigSnapshot,
)


class SystemConfigRepository:
    """Async SQLAlchemy 2.0 repository for Tier 1 system configuration entries and snapshots.

    Follows flush-in-repository / commit-in-service so multi-table writes (entry + snapshot + audit)
    commit atomically in the service layer.
    """

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db

    async def next_version(self) -> int:
        """Allocate the next monotonic revision number from ``system.config_version_seq``."""
        result = await self.db.execute(select(CONFIG_VERSION_SEQ.next_value()))
        return int(result.scalar_one())

    async def get_max_version(
        self,
        *,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> int:
        """Return the highest snapshot/entry version for fast safety-net polling."""
        stmt = select(func.coalesce(func.max(SystemConfigSnapshot.version), 0)).where(
            SystemConfigSnapshot.scope_type == scope_type,
            SystemConfigSnapshot.scope_id.is_(None)
            if scope_id is None
            else SystemConfigSnapshot.scope_id == scope_id,
        )
        result = await self.db.execute(stmt)
        snap_ver = int(result.scalar_one() or 0)

        entry_stmt = select(func.coalesce(func.max(SystemConfigEntry.version), 0)).where(
            SystemConfigEntry.scope_type == scope_type,
            SystemConfigEntry.scope_id.is_(None)
            if scope_id is None
            else SystemConfigEntry.scope_id == scope_id,
        )
        entry_res = await self.db.execute(entry_stmt)
        entry_ver = int(entry_res.scalar_one() or 0)
        return max(snap_ver, entry_ver)

    async def list_entries(
        self,
        *,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> list[SystemConfigEntry]:
        """Return all active override rows for the requested scope."""
        stmt = (
            select(SystemConfigEntry)
            .where(
                SystemConfigEntry.scope_type == scope_type,
                SystemConfigEntry.scope_id.is_(None)
                if scope_id is None
                else SystemConfigEntry.scope_id == scope_id,
            )
            .order_by(SystemConfigEntry.section.asc())
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def get_entry(
        self,
        section: str,
        *,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> SystemConfigEntry | None:
        stmt = select(SystemConfigEntry).where(
            SystemConfigEntry.section == section,
            SystemConfigEntry.scope_type == scope_type,
            SystemConfigEntry.scope_id.is_(None)
            if scope_id is None
            else SystemConfigEntry.scope_id == scope_id,
        )
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def upsert_entry(
        self,
        *,
        section: str,
        payload: dict[str, Any],
        version: int,
        updated_by_id: UUID | None,
        reason: str,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> SystemConfigEntry:
        existing = await self.get_entry(section, scope_type=scope_type, scope_id=scope_id)
        if existing is not None:
            existing.payload = payload
            existing.version = version
            existing.updated_by_id = updated_by_id
            existing.updated_reason = reason
            await self.db.flush()
            return existing

        entry = SystemConfigEntry(
            scope_type=scope_type,
            scope_id=scope_id,
            section=section,
            payload=payload,
            version=version,
            updated_by_id=updated_by_id,
            updated_reason=reason,
        )
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def delete_entry(
        self,
        section: str,
        *,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> SystemConfigEntry | None:
        existing = await self.get_entry(section, scope_type=scope_type, scope_id=scope_id)
        if existing is None:
            return None
        await self.db.delete(existing)
        await self.db.flush()
        return existing

    async def create_snapshot(
        self,
        *,
        version: int,
        section: str,
        action: ConfigSnapshotAction,
        previous_payload: dict[str, Any] | None,
        new_payload: dict[str, Any] | None,
        changed_by_id: UUID | None,
        reason: str,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> SystemConfigSnapshot:
        snapshot = SystemConfigSnapshot(
            version=version,
            scope_type=scope_type,
            scope_id=scope_id,
            section=section,
            action=action,
            previous_payload=previous_payload,
            new_payload=new_payload,
            changed_by_id=changed_by_id,
            reason=reason,
        )
        self.db.add(snapshot)
        await self.db.flush()
        return snapshot

    async def get_snapshot_by_version(self, version: int) -> SystemConfigSnapshot | None:
        stmt = select(SystemConfigSnapshot).where(SystemConfigSnapshot.version == version)
        result = await self.db.execute(stmt)
        return result.scalars().first()

    async def list_snapshots(
        self,
        *,
        section: str | None = None,
        limit: int = 50,
        offset: int = 0,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> tuple[list[SystemConfigSnapshot], int]:
        filters = [
            SystemConfigSnapshot.scope_type == scope_type,
            SystemConfigSnapshot.scope_id.is_(None)
            if scope_id is None
            else SystemConfigSnapshot.scope_id == scope_id,
        ]
        if section:
            filters.append(SystemConfigSnapshot.section == section)

        count_stmt = select(func.count(SystemConfigSnapshot.id)).where(*filters)
        total = int((await self.db.execute(count_stmt)).scalar_one() or 0)

        stmt = (
            select(SystemConfigSnapshot)
            .where(*filters)
            .order_by(desc(SystemConfigSnapshot.version))
            .offset(offset)
            .limit(limit)
        )
        items = list((await self.db.execute(stmt)).scalars().all())
        return items, total

    async def load_effective_entries_map(
        self,
        *,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id: UUID | None = None,
    ) -> tuple[int, dict[str, dict[str, Any]]]:
        """Return ``(max_version, {section: payload})`` for ``RuntimeConfigStore`` hydration."""
        entries = await self.list_entries(scope_type=scope_type, scope_id=scope_id)
        max_ver = await self.get_max_version(scope_type=scope_type, scope_id=scope_id)
        overrides: dict[str, dict[str, Any]] = {
            e.section: dict(e.payload or {}) for e in entries
        }
        return max_ver, overrides
