---
name: alembic-migration
description: >-
   Standard operating procedure for creating, modifying, reviewing, and handling Alembic database migrations in the Rem codebase. Use whenever database schema changes, new tables, columns, indexes, or enums are created or altered.
---

# Alembic Database Migration Guide

---

## 1. Golden Rules & Invariants

> [!CAUTION]
> **CRITICAL EXECUTION RULE (User Runs Migrations):**
> - Notify the user first if an implementation requires a migration.
> - The AI agent may generate (`revision --autogenerate`) and review/refine migration scripts.
> - **NEVER run `uv run alembic upgrade head`, `downgrade`, or any DB-mutating Alembic command directly.**
> - **The USER always executes migration upgrades/downgrades.**

---

## 2. Pre-Requisite: Register Models in `alembic/env.py`

`alembic/env.py` uses `target_metadata = Base.metadata` (`from base.postgres_base import Base`) with `include_schemas=True` and `parse_sync_database_url`. Ensure every new or modified ORM model module is imported in `alembic/env.py`:

```python
from modules.rag.ingestion_pipeline import model  # noqa: F401
from modules.system.authentication import auth_model  # noqa: F401
from modules.system.rbac import rbac_model  # noqa: F401
from modules.system.profile import user_profile_model  # noqa: F401
from modules.system.session import session_model  # noqa: F401
from modules.system.audit_trail import audit_trail_model  # noqa: F401
```

---

## 3. Generate & Review Workflow

```bash
uv run alembic revision --autogenerate -m "<descriptive_migration_message>"
```

After generation, inspect `alembic/versions/<rev>_<message>.py`:
1. **Schema Qualification:** Every table, index, and FK includes its explicit `schema=` (`auth`, `rbac`, `ingestion`, etc.).
2. **PostgreSQL Enums:** Custom `postgresql.ENUM(...)` types are created cleanly in `upgrade()` and dropped in `downgrade()` without duplicates.
3. **No Unintended Drops:** Confirm no accidental `drop_table`/`drop_column`/`drop_index` from unimported models.
4. **Symmetric Downgrade:** `downgrade()` cleanly reverses `upgrade()` in reverse order.
5. **Naming Convention:** Constraints match `POSTGRES_NAMING_CONVENTION` (`pk_`, `fk_`, `uq_`, `ix_`, `ck_`).

---

## 4. Handoff to User

Report the generated file path, summarize schema changes, and ask the user to run:
```bash
uv run alembic upgrade head
```
