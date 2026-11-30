"""Backfill — project the tool_calls rows for parks that predate the table.

Deployed alongside migration 026: threads currently parked ``awaiting_hitl``
(their last AI message) have NO tool_calls rows yet. Their pending gates are
derived from the full trace, aligned to the checkpoint's ``action_requests``
(the runner's contract), and upserted — the resume contract then governs
every thread, legacy parks included.

Runs ONCE per startup, best effort (a failure never blocks the app), under
the system RLS context (it must see every user's threads).
"""

import logging

from src.domain.entities.message import MessageRole, MessageStatus
from src.domain.entities.trace_event import TraceEventType
from src.domain.logging.messages import LogMessage
from src.domain.services.chat.tool_call_projection import (
    align_pending_gates,
    derive_pending_gates,
)

logger = logging.getLogger(__name__)


async def backfill_tool_calls_after_upgrade() -> int:
    """Upsert pending rows for every still-parked thread. Returns the count."""
    import src.dependencies as deps

    if deps._root.tool_call_repository is None or deps._root.thread_repository is None:
        return 0
    registry = deps._root.agent_registry
    trace_repo = deps._root.trace_event_repository
    if registry is None or trace_repo is None:
        return 0

    from src.infrastructure.database.rls_context import system_rls_context

    backfilled = 0
    async with system_rls_context():
        threads = await deps._root.thread_repository.list_all()
        for thread in threads:
            ai_messages = [m for m in thread.messages if m.role is MessageRole.AI]
            if not ai_messages:
                continue
            last = ai_messages[-1]
            if last.status != MessageStatus.AWAITING_HITL:
                continue
            try:
                events = await trace_repo.list_by_thread(thread.id)
                gates = derive_pending_gates([e for e in events if e.type != TraceEventType.HITL_DECISION])
                if not gates:
                    continue
                runner = await registry.get_runner(thread.agent_name)
                gate_names = await runner.pending_gate_names(thread.id)
                gates = align_pending_gates(gates, gate_names)
                if gates:
                    await deps._root.tool_call_repository.sync_pending(thread.id, gates)
                    backfilled += len(gates)
                    logger.info(LogMessage.APP_TOOL_CALLS_BACKFILL_SYNCED, thread.id, len(gates))
            except Exception:
                logger.exception(LogMessage.APP_TOOL_CALLS_BACKFILL_THREAD_FAILED, thread.id)
    return backfilled
