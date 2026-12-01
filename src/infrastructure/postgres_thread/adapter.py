"""PostgreSQL adapter for the ThreadRepository port.

Each method opens its own :class:`AsyncSession` (session-per-method). The
``add_message`` method has been removed — message persistence now goes through
:class:`~src.infrastructure.postgres_trace.adapter.PostgresTraceEventRepository`.

Per-user isolation (RLS plumbing):

* The repository reads the ``current_user_id`` contextvar via
  :meth:`_current_user_id`.
* On **writes** (``create``) the row's ``user_id`` is set to the contextvar
  value (or ``""`` when unset, preserving existing behaviour).
* On **reads** (``get`` / ``list_all``) and **delete** a ``WHERE user_id ==
  <contextvar>`` filter is added when the contextvar is set. When the
  contextvar is ``None`` (no auth context, pre-auth-core tests) no filter is
  applied so existing behaviour is preserved.
"""

import logging
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src.domain.entities.thread import Thread, ThreadSource
from src.domain.entities.trace_event import TraceEvent, TraceEventType
from src.domain.errors.messages import ErrorMessage
from src.domain.errors.storage import StorageError
from src.domain.errors.thread import ThreadNotFoundError
from src.domain.ports.thread_repository import ThreadRepository
from src.domain.services.trace.slimming import cap_message_payload_thinking
from src.infrastructure.database.models.thread import ThreadModel
from src.infrastructure.database.models.trace_event import TraceEventModel
from src.infrastructure.database.rls_context import current_user_id

logger = logging.getLogger(__name__)


def _event_from_model(m) -> TraceEvent:
    """ORM trace event row -> domain TraceEvent (shared by the projections)."""
    return TraceEvent(
        id=m.id,
        thread_id=m.thread_id,
        turn_id=m.turn_id,
        type=TraceEventType(m.type),
        source=m.source,
        name=m.name,
        content=m.content,
        metadata=m.event_metadata,
        timestamp=m.timestamp,
        sequence=m.sequence,
        user_id=m.user_id,
    )


def _model_to_thread(thread_model: ThreadModel, message_events: list[TraceEvent] | None = None) -> Thread:
    """Reconstruct a domain Thread from its ORM model plus its MESSAGE events.

    The caller passes the events the projection consumed as DOMAIN entities
    (already read-side slimmed). Sorting is defensive (timestamp, sequence)."""
    events_sorted = sorted(message_events or [], key=lambda e: (e.timestamp, e.sequence))
    return Thread(
        id=thread_model.id,
        agent_name=thread_model.agent_name,
        source=ThreadSource(thread_model.source),
        trace_events=events_sorted,
        created_at=thread_model.created_at,
        updated_at=thread_model.updated_at,
        user_id=thread_model.user_id,
    )


class PostgresThreadRepository(ThreadRepository):
    """Adapter that persists conversation threads in PostgreSQL via SQLAlchemy async.

    Each method creates its own AsyncSession from the engine, ensuring thread-safety
    and proper session lifecycle for concurrent operations.
    """

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    @staticmethod
    def _current_user_id() -> str | None:
        """Return the ``current_user_id`` contextvar value or ``None``."""
        return current_user_id.get()

    async def create(self, agent_name: str | Thread, source: ThreadSource = ThreadSource.CHAT) -> Thread:
        """Create a new conversation thread with an immutable source (SRC-001).

        Chat / public creation always receives ``chat`` (the default); only
        the trusted cron execution path requests ``cron`` and only the trusted
        one-shot MCP execution path requests ``mcp``. A pre-built
        :class:`Thread` entity may be passed instead of a name: its
        ``agent_name`` and ``source`` are persisted verbatim (repository
        round-trip contract) while the id/timestamps/owner plumbing stays
        repository-owned. The row's ``user_id`` is set from the
        ``current_user_id`` contextvar (or ``""`` when the contextvar is
        unset, preserving existing behaviour).

        Args:
            agent_name: Name of the agent owning this thread, or the Thread
                entity whose agent_name/source are persisted.
            source: Immutable thread origin (ignored when a Thread is given).

        Returns:
            The newly created Thread.

        Raises:
            StorageError: If the database operation fails.
        """
        if isinstance(agent_name, Thread):
            source = agent_name.source
            agent_name = agent_name.agent_name
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                now = datetime.now(UTC)
                uid = self._current_user_id() or ""
                model = ThreadModel(
                    id=str(uuid4()),
                    agent_name=agent_name,
                    source=source.value,
                    created_at=now,
                    updated_at=now,
                    user_id=uid,
                )
                session.add(model)
                await session.commit()
                # New thread has no trace_events — construct directly to avoid lazy='raise'
                return Thread(
                    id=model.id,
                    agent_name=model.agent_name,
                    source=ThreadSource(model.source),
                    trace_events=[],
                    created_at=model.created_at,
                    updated_at=model.updated_at,
                    user_id=model.user_id,
                )
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.THREAD_FAILED_CREATE.format(error=e)) from e

    async def get(self, thread_id: str) -> Thread:
        """Retrieve a thread by its ID with its MESSAGE events only.

        The full trace (thinking chunks, tool calls/results) is NOT loaded —
        one prospection thread serialized 153 MB through this projection.
        Message events power the ``messages`` computed field; detailed reads
        go through ``/history``, ``/traces`` or the tool-calls endpoints.

        When ``current_user_id`` is set, a ``WHERE user_id == <ctx>`` filter
        is applied so a thread owned by another user appears as not found.

        Args:
            thread_id: The unique thread identifier.

        Returns:
            The domain Thread with its message trace events.

        Raises:
            ThreadNotFoundError: If no thread exists with this ID (or it is
                owned by another user when the contextvar is set).
            StorageError: If the database operation fails.
        """
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                uid = self._current_user_id()
                if uid is None:
                    model = await session.get(ThreadModel, thread_id)
                else:
                    stmt = select(ThreadModel).where(ThreadModel.id == thread_id, ThreadModel.user_id == uid)
                    model = (await session.execute(stmt)).scalar_one_or_none()
                if model is None:
                    raise ThreadNotFoundError(ErrorMessage.THREAD_NOT_FOUND.format(thread_id=thread_id))
                return _model_to_thread(model, await self._load_message_events(session, thread_id))
            except ThreadNotFoundError:
                raise
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.THREAD_FAILED_GET.format(thread_id=thread_id, error=e)) from e

    @staticmethod
    async def _load_message_events(session: AsyncSession, thread_id: str) -> list:
        """The HUMAN/AI message events of a thread — the ONLY events the
        message projection consumes (full traces stay in trace_events).
        Embedded reasoning is capped (legacy rows carry uncapped payloads)."""
        stmt = (
            select(TraceEventModel)
            .filter(
                TraceEventModel.thread_id == thread_id,
                TraceEventModel.type.in_([TraceEventType.HUMAN_MESSAGE.value, TraceEventType.AI_MESSAGE.value]),
            )
            .order_by(TraceEventModel.timestamp, TraceEventModel.sequence)
        )
        result = await session.execute(stmt)
        return [cap_message_payload_thinking(_event_from_model(m)) for m in result.scalars().all()]

    async def list_all(self) -> list[Thread]:
        """List all conversation threads visible to the current user, message
        events included (targeted query — never the full traces)."""
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                uid = self._current_user_id()
                stmt = select(ThreadModel).order_by(ThreadModel.created_at.desc())
                if uid is not None:
                    stmt = stmt.where(ThreadModel.user_id == uid)
                models = (await session.execute(stmt)).scalars().all()
                message_events = await self._load_message_events_multi(session, [r.id for r in models])
                return [_model_to_thread(model, message_events.get(model.id, [])) for model in models]
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.THREAD_FAILED_LIST.format(error=e)) from e

    @staticmethod
    async def _load_message_events_multi(session: AsyncSession, thread_ids: list[str]) -> dict[str, list]:
        """Message events for MANY threads in ONE targeted query (RLS-aware)."""
        if not thread_ids:
            return {}
        stmt = (
            select(TraceEventModel)
            .filter(
                TraceEventModel.thread_id.in_(thread_ids),
                TraceEventModel.type.in_([TraceEventType.HUMAN_MESSAGE.value, TraceEventType.AI_MESSAGE.value]),
            )
            .order_by(TraceEventModel.timestamp, TraceEventModel.sequence)
        )
        result = await session.execute(stmt)
        grouped: dict[str, list] = {}
        for row_model in result.scalars().all():
            grouped.setdefault(row_model.thread_id, []).append(
                cap_message_payload_thinking(_event_from_model(row_model))
            )
        return grouped

    async def delete(self, thread_id: str) -> None:
        """Delete a thread and all its trace events.

        When ``current_user_id`` is set, only a thread owned by the current
        user can be deleted (otherwise :class:`ThreadNotFoundError` is raised).

        Args:
            thread_id: The unique thread identifier.

        Raises:
            ThreadNotFoundError: If no thread exists with this ID (or it is
                owned by another user when the contextvar is set).
            StorageError: If the database operation fails.
        """
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                uid = self._current_user_id()
                if uid is None:
                    model = await session.get(ThreadModel, thread_id)
                else:
                    stmt = select(ThreadModel).where(ThreadModel.id == thread_id, ThreadModel.user_id == uid)
                    model = (await session.execute(stmt)).scalar_one_or_none()
                if model is None:
                    raise ThreadNotFoundError(ErrorMessage.THREAD_NOT_FOUND.format(thread_id=thread_id))
                await session.delete(model)
                await session.commit()
            except ThreadNotFoundError:
                raise
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.THREAD_FAILED_DELETE.format(thread_id=thread_id, error=e)) from e
