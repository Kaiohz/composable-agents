"""Shared pytest fixtures for the composable-agents test suite.

Real PostgreSQL (testcontainers) backs EVERY database fixture — the former
in-memory SQLite is retired (owner requirement: one supported test dialect).
The unit floor boots the real PostgresAdapter implementations against
``Base.metadata.create_all`` (no policy layer: RLS behaviour is verified by
the behavioral suite against the Alembic-migrated schema). External adapters
are mocked via tests/fixtures/external.py.
"""

import os

# Provide a DATABASE_URL so Settings() (instantiated at import time in
# src.dependencies) can validate. Tests that need a real engine use the
# testcontainers-backed pg fixture, not this value.
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
# Provide auth-related env vars so Settings() accepts the new auth fields
# without requiring real Logto/JWKS/encryption configuration in tests.
os.environ.setdefault("LOGTO_URL", "http://test")
os.environ.setdefault("JWT_AUDIENCE", "test-audience")
os.environ.setdefault("SECRET_ENCRYPTION_KEY", "")
# feat-mcp-oauth2-dual-auth (REQ-003 / REQ-013) configuration seam: a two-value
# audience list (legacy single value first — identical single-audience subset)
# and the MCP transport-security host list for the session test server
# (127.0.0.1:<port> wildcard) plus the production Host used by the
# Host-header-override behavioral probes. Green-phase Settings will read these;
# absent fields ignore the env vars entirely (RED-safe).
os.environ.setdefault("JWT_AUDIENCES", "test-audience,opencode-audience")
os.environ.setdefault(
    "MCP_ALLOWED_HOSTS",
    "127.0.0.1:*,localhost:*,[::1]:*,composables-agent.soludev.tech",
)
# feat-mcp-oauth2 M-2: the discovery-origin Host fallback is the branch the
# behavioral probes exercise (the probes present the production Host, which is
# allow-listed). The configured MCP_PUBLIC_BASE_URL always wins
# (precedence is unit-tested); keeping the env unset here makes the fallback
# branch deterministic in the suite.
os.environ.setdefault("MCP_PUBLIC_BASE_URL", "")

from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from src.infrastructure.database.models.base import Base
from src.infrastructure.postgres_thread.adapter import PostgresThreadRepository
from src.infrastructure.postgres_trace.adapter import PostgresTraceEventRepository
from src.infrastructure.tracing.noop_adapter import NoopTracingProvider
from src.infrastructure.yaml_config.adapter import YamlAgentConfigLoader

# Re-export external fixtures so they are available to all tests
pytest_plugins = ["tests.fixtures.external"]


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def pg_dsn() -> str:
    """One real PostgreSQL server (testcontainers) for the whole session.

    Yields:
        The asyncpg DSN of the containerised postgres:16-alpine. The fixture
        holds NO engine/loop state: engines are created per test inside the
        test's own event loop (an asyncpg connection can never cross loops).
    """
    from testcontainers.community.postgres import PostgresContainer

    try:
        pg = PostgresContainer(image="postgres:16-alpine", username="test", password="test", dbname="test")
        pg.start()
    except Exception as exc:  # noqa: BLE001 — fail fast with an explicit message
        raise RuntimeError(
            f"Tests require Docker (testcontainers) for a REAL PostgreSQL. Docker unavailable: {exc!r}"
        ) from exc
    host = pg.get_container_host_ip()
    port = pg.get_exposed_port(5432)
    try:
        yield f"postgresql+asyncpg://test:test@{host}:{port}/test"
    finally:
        pg.stop()


@pytest_asyncio.fixture
async def db_engine(pg_dsn):
    """A fresh engine + fresh schema per test, bound to the TEST's loop.

    Yields:
        An AsyncEngine (NullPool) with all tables created (dropped after).
    """
    # Import EVERY model module so Base.metadata holds all FK targets
    # (create_all fails on dangling references otherwise).
    import importlib
    import pkgutil

    import src.infrastructure.database.models as models_pkg

    for mod in pkgutil.iter_modules(models_pkg.__path__):
        importlib.import_module(f"{models_pkg.__name__}.{mod.name}")

    engine = create_async_engine(pg_dsn, poolclass=NullPool)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        yield engine
    finally:
        await engine.dispose()
        teardown = create_async_engine(pg_dsn, poolclass=NullPool)
        try:
            async with teardown.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)
        finally:
            await teardown.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine) -> AsyncGenerator[AsyncSession, None]:
    """Provide a real PostgreSQL session for each test.

    Yields:
        An AsyncSession on the testcontainer-backed engine.
    """
    sessionmaker = async_sessionmaker(db_engine, expire_on_commit=False)
    async with sessionmaker() as session:
        yield session


@pytest_asyncio.fixture
async def thread_repo(db_engine) -> PostgresThreadRepository:
    """Provide a real PostgresThreadRepository backed by testcontainer PostgreSQL.

    This replaces the former InMemoryThreadRepository fake. Tests use a real
    internal repository implementation per the test-writer-python conventions.
    """
    return PostgresThreadRepository(engine=db_engine)


@pytest_asyncio.fixture
async def trace_repo(db_engine) -> PostgresTraceEventRepository:
    """Provide a real PostgresTraceEventRepository backed by testcontainer PostgreSQL."""
    return PostgresTraceEventRepository(engine=db_engine)


@pytest.fixture
def yaml_loader() -> YamlAgentConfigLoader:
    """Provide a real YamlAgentConfigLoader for each test."""
    return YamlAgentConfigLoader()


@pytest.fixture
def noop_tracing() -> NoopTracingProvider:
    """Provide a real NoopTracingProvider for each test."""
    return NoopTracingProvider()
