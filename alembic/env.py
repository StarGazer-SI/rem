import asyncio
import os
import sys
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# Ensure src is in sys.path so clean imports work seamlessly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from core.settings import parse_sync_database_url, settings
from base.postgres_base import Base

# Import all module models so Base.metadata is fully populated for autogenerate
from modules.rag.ingestion_pipeline import model  # noqa: F401
from modules.system.authentication import auth_model  # noqa: F401
from modules.system.rbac import rbac_model  # noqa: F401
from modules.system.profile import user_profile_model  # noqa: F401
from modules.system.session import session_model  # noqa: F401
from modules.system.audit_trail import audit_trail_model  # noqa: F401
from modules.system.config import model as system_config_model  # noqa: F401
from modules.personal_chat.chat import model as chat_model  # noqa: F401
from modules.coworkspace import model as workspace_documents_model  # noqa: F401
from modules.personal_chat.agent import model as agent_model  # noqa: F401
from modules.mcp_server import model as mcp_model  # noqa: F401
from modules.model_memory.personal_chat import model as memory_model  # noqa: F401
from modules.workspace import model as workspace_model  # noqa: F401
from modules.model_memory.workspace_chat import model as workspace_memory_model  # noqa: F401

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Format connection URL for Alembic CLI (prefer psycopg sync driver).
# Priority: programmatic attribute override -> env/settings TEST_DATABASE_URL (when test) -> DATABASE_URL.
env_name = os.getenv("ENVIRONMENT") or settings.ENVIRONMENT
test_url = os.getenv("TEST_DATABASE_URL") or settings.TEST_DATABASE_URL
default_url = os.getenv("DATABASE_URL") or settings.DATABASE_URL

override_url = config.attributes.get("sqlalchemy.url")
if override_url:
    db_url = override_url
elif env_name == "test" and test_url:
    db_url = test_url
else:
    db_url = default_url or ""

db_url = parse_sync_database_url(db_url)

config.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))


# add your model's MetaData object here
# for 'autogenerate' support
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_schemas=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    """Execute migrations within an active database connection context."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_schemas=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations using SQLAlchemy AsyncEngine."""
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (supporting both sync psycopg and async asyncpg)."""
    url = config.get_main_option("sqlalchemy.url", "")
    if "asyncpg" in url:
        asyncio.run(run_async_migrations())
    else:
        connectable = engine_from_config(
            config.get_section(config.config_ini_section, {}),
            prefix="sqlalchemy.",
            poolclass=pool.NullPool,
        )

        with connectable.connect() as connection:
            do_run_migrations(connection)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
    