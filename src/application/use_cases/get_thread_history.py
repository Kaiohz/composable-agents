"""GetThreadHistoryUseCase — rebuild the full history of a thread grouped by turn.

Loads the Thread and its TraceEvents, then groups events by ``turn_id``
(ordered by sequence) and rebuilds the HUMAN/AI Messages via
:meth:`Message.from_trace_event`. Intermediate events (THINKING, CONTENT,
HITL_DECISION, subagent streams) are kept in ``Turn.events``; the
TOOL_CALL/TOOL_RESULT envelopes are NOT (the grouped UI reads their rows
through the /tool-calls endpoints — the per-turn ``tool_call_count`` badge
travels on the turn itself).
"""

from collections import defaultdict

from src.application.responses.thread_history import ThreadHistory, Turn, project_turn
from src.domain.entities.trace_event import TraceEventType
from src.domain.ports.thread_repository import ThreadRepository
from src.domain.ports.trace_event_repository import TraceEventRepository
from src.domain.services.trace.slimming import (
    cap_message_payload_thinking,
    slim_history_events,
)

# The grouped UI fetches tool rows lazily: the history payload carries the
# per-turn COUNT, not the TOOL_CALL/TOOL_RESULT envelopes (~8 000 envelopes ≈
# 5 MB of pure JSON overhead on the orchestrator thread).
_TOOL_ENVELOPES: set[TraceEventType] = {
    TraceEventType.TOOL_CALL,
    TraceEventType.TOOL_RESULT,
}


class GetThreadHistoryUseCase:
    """Rebuild the full history of a thread grouped by turn."""

    def __init__(self, threads: ThreadRepository, trace_repo: TraceEventRepository) -> None:
        self._threads = threads
        self._trace_repo = trace_repo

    async def execute(self, thread_id: str) -> ThreadHistory:
        """Return the thread history grouped by turn.

        The raw trace runs through the SAME storage-slimming transformation as
        persistence (thinking fragments aggregated per block, tool results
        capped): legacy rows persisted before the slimming deploy keep
        fragment-per-chunk THINKING events — without the read-side transform
        a long thread's history serialized 305 MB (the /threads projection is
        capped separately).

        Args:
            thread_id: The conversation thread identifier.

        Returns:
            A :class:`ThreadHistory` containing the thread and its turns.

        Raises:
            ThreadNotFoundError: If the thread does not exist.
        """
        thread = await self._threads.get(thread_id)
        trace_events = slim_history_events(
            [cap_message_payload_thinking(ev) for ev in await self._trace_repo.list_by_thread(thread_id)]
        )

        # Sort by timestamp first (chronological), then by sequence within a turn.
        # turn_id is a UUID v4 (random), so sorting by turn_id would NOT preserve
        # chronological order. We track turn_ids in first-seen order.
        sorted_events = sorted(trace_events, key=lambda e: (e.timestamp, e.sequence))
        turns_map: dict[str, list] = defaultdict(list)
        turn_order: list[str] = []
        for ev in sorted_events:
            if ev.turn_id not in turns_map:
                turn_order.append(ev.turn_id)
            turns_map[ev.turn_id].append(ev)

        turns: list[Turn] = []
        for turn_id in turn_order:
            turns.append(
                project_turn(
                    turn_id,
                    turns_map[turn_id],
                    tool_call_count=sum(1 for e in turns_map[turn_id] if e.type is TraceEventType.TOOL_CALL),
                    excluded=_TOOL_ENVELOPES,
                )
            )

        return ThreadHistory(thread=thread, turns=turns)
