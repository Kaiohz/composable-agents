"""PostgreSQL adapter for the ToolCallRepository port.

Session-per-method, ``user_id`` denormalization and the RLS contextvar
plumbing follow :mod:`src.infrastructure.postgres_trace.adapter`.
"""

import logging
from datetime import UTC, datetime

from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src.domain.entities.hitl_decision import HitlDecision
from src.domain.entities.tool_call import (
    PendingGate,
    ToolCall,
    ToolCallStatus,
    ToolResultRef,
)
from src.domain.entities.tool_call import new_hitl_decision_id
from src.domain.errors.messages import ErrorMessage
from src.domain.errors.storage import StorageError
from src.domain.errors.hitl import HitlGateNotPendingError
from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.services.chat.tool_call_projection import decision_status
from src.infrastructure.database.models.hitl_decision import HitlDecisionModel
from src.infrastructure.database.models.thread import ThreadModel
from src.infrastructure.database.models.tool_call import ToolCallModel
from src.infrastructure.database.rls_context import current_user_id

logger = logging.getLogger(__name__)


def _model_to_call(model: ToolCallModel) -> ToolCall:
    return ToolCall(
        id=model.id,
        thread_id=model.thread_id,
        turn_id=model.turn_id,
        name=model.name,
        args=model.args,
        status=ToolCallStatus(model.status),
        source=model.source,
        result_summary=model.result_summary,
        result_event_id=model.result_event_id,
        error=model.error,
        created_at=model.created_at,
        decided_at=model.decided_at,
        user_id=model.user_id,
    )


class PostgresToolCallRepository(ToolCallRepository):
    """Adapter that persists tool-call lifecycle rows in PostgreSQL."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    @staticmethod
    def _current_user_id() -> str | None:
        return current_user_id.get()

    async def _resolve_user_id(self, session: AsyncSession, thread_id: str) -> str | None:
        """The RLS owner: the contextvar when set, else the parent thread's."""
        uid = self._current_user_id()
        if uid is not None:
            return uid
        row = await session.execute(select(ThreadModel).where(ThreadModel.id == thread_id))
        thread = row.scalar_one_or_none()
        return thread.user_id if thread is not None else ""

    async def sync_pending(self, thread_id: str, gates: list[PendingGate], user_id: str | None = None) -> None:
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                owner = user_id if user_id is not None else await self._resolve_user_id(session, thread_id)
                now = datetime.now(UTC)
                for gate in gates:
                    stmt = pg_insert(ToolCallModel).values(
                        id=gate.id,
                        thread_id=thread_id,
                        turn_id=gate.turn_id,
                        name=gate.name,
                        args=gate.args,
                        status=ToolCallStatus.PENDING.value,
                        source=gate.source,
                        created_at=now,
                        user_id=owner or "",
                    )
                    # Idempotent re-park: keep an already-undecided row; never
                    # resurrect a decided/completed one.
                    stmt = stmt.on_conflict_do_update(
                        index_elements=[ToolCallModel.id],
                        set_={
                            "status": ToolCallStatus.PENDING.value,
                            "decided_at": None,
                            "error": None,
                            "args": stmt.excluded.args,
                            "source": stmt.excluded.source,
                            "turn_id": stmt.excluded.turn_id,
                        },
                        where=ToolCallModel.status == ToolCallStatus.PENDING.value,
                    )
                    await session.execute(stmt)
                await session.commit()
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_SYNC.format(thread_id=thread_id, error=e)) from e

    async def pending(self, thread_id: str) -> list[ToolCall]:
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                result = await session.execute(
                    select(ToolCallModel)
                    .where(ToolCallModel.thread_id == thread_id)
                    .where(ToolCallModel.status == ToolCallStatus.PENDING.value)
                    .order_by(ToolCallModel.created_at, ToolCallModel.id)
                )
                return [_model_to_call(m) for m in result.scalars().all()]
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_LIST.format(thread_id=thread_id, error=e)) from e

    async def decide(
        self,
        thread_id: str,
        decisions: list[HitlDecision],
        *,
        source: str = "chat",
    ) -> None:
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                owner = await self._resolve_user_id(session, thread_id)
                now = datetime.now(UTC)
                for decision in decisions:
                    row_status = decision_status(decision.action)
                    # Transactional claim: only a still-pending row transitions
                    # (RETURNING). A row already claimed by a concurrent resume
                    # fails the update — its hitl_decisions row is NOT written,
                    # and the mismatch raises the 409 the caller maps.
                    claimed = (
                        await session.execute(
                            update(ToolCallModel)
                            .where(ToolCallModel.thread_id == thread_id)
                            .where(ToolCallModel.id == decision.tool_call_id)
                            .where(ToolCallModel.status == ToolCallStatus.PENDING.value)
                            .values(
                                status=row_status.value,
                                decided_at=now,
                            )
                            .returning(ToolCallModel.id)
                        )
                    ).scalar_one_or_none()
                    if claimed is None:
                        raise HitlGateNotPendingError(
                            ErrorMessage.HITL_GATE_NOT_PENDING.format(
                                thread_id=thread_id, tool_call_id=decision.tool_call_id
                            )
                        )
                    await session.execute(
                        insert(HitlDecisionModel).values(
                            id=new_hitl_decision_id(),
                            thread_id=thread_id,
                            tool_call_id=decision.tool_call_id,
                            action=decision.action,
                            reason=decision.reason,
                            edits=decision.edits,
                            source=source,
                            decided_at=now,
                            user_id=owner or "",
                        )
                    )
                await session.commit()
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_DECIDE.format(thread_id=thread_id, error=e)) from e

    async def upsert_results(
        self, thread_id: str, results: list[ToolResultRef], user_id: str | None = None
    ) -> None:
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                owner = user_id if user_id is not None else await self._resolve_user_id(session, thread_id)
                now = datetime.now(UTC)
                for ref in results:
                    status = ToolCallStatus.FAILED if ref.failed else ToolCallStatus.COMPLETED
                    stmt = pg_insert(ToolCallModel).values(
                        id=ref.tool_call_id,
                        thread_id=thread_id,
                        turn_id=ref.turn_id,
                        name=ref.name or "unknown",
                        status=status.value,
                        source=ref.source,
                        result_summary=ref.result_summary,
                        result_event_id=ref.result_event_id,
                        error=ref.error,
                        created_at=now,
                        user_id=owner or "",
                    )
                    stmt = stmt.on_conflict_do_update(
                        index_elements=[ToolCallModel.id],
                        set_={
                            "status": status.value,
                            "result_summary": ref.result_summary,
                            "result_event_id": ref.result_event_id,
                            "error": ref.error,
                            "turn_id": ref.turn_id,
                        },
                    )
                    await session.execute(stmt)
                await session.commit()
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_RESULTS.format(thread_id=thread_id, error=e)) from e

    async def list_calls(
        self,
        thread_id: str,
        *,
        status: ToolCallStatus | None = None,
        turn_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[ToolCall]:
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                stmt = (
                    select(ToolCallModel)
                    .where(ToolCallModel.thread_id == thread_id)
                    .order_by(ToolCallModel.created_at.desc(), ToolCallModel.id)
                    .limit(limit)
                    .offset(offset)
                )
                if status is not None:
                    stmt = stmt.where(ToolCallModel.status == status.value)
                if turn_id is not None:
                    stmt = stmt.where(ToolCallModel.turn_id == turn_id)
                result = await session.execute(stmt)
                return [_model_to_call(m) for m in result.scalars().all()]
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_LIST.format(thread_id=thread_id, error=e)) from e

    async def get(self, thread_id: str, tool_call_id: str) -> ToolCall | None:
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                stmt = select(ToolCallModel).where(
                    ToolCallModel.thread_id == thread_id,
                    ToolCallModel.id == tool_call_id,
                )
                model = (await session.execute(stmt)).scalar_one_or_none()
                return _model_to_call(model) if model is not None else None
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_GET.format(error=e)) from e

    async def pending_count(self, thread_id: str, tool_call_ids: list[str]) -> int:
        if not tool_call_ids:
            return 0
        async with AsyncSession(self._engine, expire_on_commit=False) as session:
            try:
                result = await session.execute(
                    select(func.count())
                    .select_from(ToolCallModel)
                    .where(ToolCallModel.thread_id == thread_id)
                    .where(ToolCallModel.status == ToolCallStatus.PENDING.value)
                    .where(ToolCallModel.id.in_(tool_call_ids))
                )
                return int(result.scalar_one())
            except SQLAlchemyError as e:
                raise StorageError(ErrorMessage.TOOL_CALLS_FAILED_LIST.format(thread_id=thread_id, error=e)) from e
