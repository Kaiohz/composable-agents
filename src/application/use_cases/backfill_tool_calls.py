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
from src.domain.entities.thread import Thread
from src.domain.logging.messages import LogMessage
from src.domain.services.chat.tool_call_projection import (
    align_pending_gates,
    derive_pending_gates,
)
from src.infrastructure.database.rls_context import user_rls_context

logger = logging.getLogger(__name__)


def _thread_parked(thread: Thread) -> bool:
    """True when the thread's LAST AI message is parked awaiting a decision."""
    ai_messages = [m for m in thread.messages if m.role is MessageRole.AI]
    return bool(ai_messages) and ai_messages[-1].status is MessageStatus.AWAITING_HITL


async def _backfill_thread(thread: Thread, trace_repo, tool_call_repo, registry) -> int:
    """Sync the parked-gate rows of ONE thread. Returns the synced row count.

    Called under the thread OWNER's RLS context (see the caller)."""
    events = await trace_repo.list_by_thread(thread.id)
    gates = derive_pending_gates(events)
    if not gates:
        return 0
    runner = await registry.get_runner(thread.agent_name)
    gate_names = await runner.pending_gate_names(thread.id)
    gates = align_pending_gates(gates, gate_names)
    if not gates:
        return 0
    await tool_call_repo.sync_pending(thread.id, gates)
    return len(gates)


async def backfill_tool_calls_after_upgrade() -> int:
    """Upsert pending rows for every still-parked thread. Returns the count."""
    import src.dependencies as deps

    tool_call_repo = deps._root.tool_call_repository
    thread_repo = deps._root.thread_repository
    registry = deps._root.agent_registry
    trace_repo = deps._root.trace_event_repository
    if not (tool_call_repo and thread_repo and trace_repo and registry):
        return 0

    from src.infrastructure.database.rls_context import system_rls_context

    backfilled = 0
    async with system_rls_context():
        threads = await thread_repo.list_all()
    # Per-thread operations run AS THE THREAD'S OWNER: RLS then admits the
    # sync_pending writes, and the runner resolves the owner's LLM credentials
    # for the action_requests alignment (the system context has none).
    for thread in threads:
        if not _thread_parked(thread):
            continue
        try:
            async with user_rls_context(thread.user_id or ""):
                count = await _backfill_thread(thread, trace_repo, tool_call_repo, registry)
                if count:
                    backfilled += count
                    logger.info(LogMessage.APP_TOOL_CALLS_BACKFILL_SYNCED, thread.id, count)
        except Exception:
            logger.exception(LogMessage.APP_TOOL_CALLS_BACKFILL_THREAD_FAILED, thread.id)
    return backfilled
