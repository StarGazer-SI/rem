---
name: sqlalchemy
description: >-
  Standard practices, model patterns, repository wrappers, and async database conventions for SQLAlchemy 2.0 in the Rem codebase. Use when creating or modifying ORM models, repositories, database sessions, and executing queries.
---

# SQLAlchemy 2.0 & Async Database Standards

---

## 1. Core Stack & Dependencies

- **SQLAlchemy:** `2.0+` (`sqlalchemy[asyncio]`)
- **Async Runtime Driver:** `asyncpg` (runtime pool in `src/clients/postgres_client.py`)
- **Sync Migration Driver:** `psycopg[binary]` (used by Alembic CLI via `parse_sync_database_url`)
- **Primary Keys:** Time-ordered UUIDv7 (`uuid6.uuid7()`) via `base.postgres_base.uuid_pk`

---

## 2. Model Declarations (`src/base/postgres_base.py`)

Inherit from `Base` (`AsyncAttrs, DeclarativeBase` with `POSTGRES_NAMING_CONVENTION`) and `TimestampMixin`, using SQLAlchemy 2.0 `Mapped[...]` and `mapped_column(...)` (never legacy `Column(...)` or `declarative_base()`):

```python
from enum import Enum as PyEnum
from sqlalchemy import Enum, ForeignKey, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from base.postgres_base import Base, TimestampMixin, uuid_pk

class Document(Base, TimestampMixin):
    __tablename__ = "documents"
    __table_args__ = {"schema": "ingestion"}

    id: Mapped[uuid_pk]
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("auth.users.id", ondelete="CASCADE"), index=True, nullable=False
    )
```

- Always declare explicit `__table_args__ = {"schema": "<schema>"}` and schema-qualified `ForeignKey("<schema>.<table>.<col>")`.
- Map Python `(str, PyEnum)` enums with `Enum(<EnumClass>, native_enum=True)`.
- Guard cross-module relationship imports with `if TYPE_CHECKING:` and use explicit `lazy="selectin"` for async-safe eager collections.

---

## 3. Engine & Session Management

- **Singleton Engine (`src/clients/postgres_client.py`):** `init_postgres_client()`, `close_postgres_connection()`, `get_db_engine()`, and `postgres_session()` (`async_sessionmaker(engine, expire_on_commit=False)`, `pool_size=5`, `max_overflow=10`, `pool_pre_ping=True`, `pool_recycle=3600`, plus SSL/PgBouncer `connect_args` from `settings.async_database_connect_args`).
- **FastAPI Dependency (`src/database/db_session.py`):** Always inject `db: AsyncSession = Depends(get_async_db)`; rolls back on exception and closes automatically.
- **Background Tasks:** Never reuse a request-scoped `AsyncSession` in background tasks; open an isolated session via `postgres_session()`.

---

## 4. Async Querying & Transaction Boundaries

1. **SQLAlchemy 2.0 Statements Only:** Use `select()`, `update()`, `delete()`, `exists()` with `await self.db.execute(stmt)` and `.scalars().first()` / `.scalars().all()`. Never use legacy `session.query(...)`.
2. **Eager Loading:** Use `selectinload(...)` or `joinedload(...)` in async queries to prevent `MissingGreenlet` lazy-load errors.
3. **Flush in Repository, Commit in Service:** Inject `db: AsyncSession = Depends(get_async_db)` directly in repositories and stage writes with `self.db.add(...)` + `await self.db.flush()`. Keep `commit()` and `rollback()` exclusively in the **Service layer** so multi-repository operations stay atomic.
