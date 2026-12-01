"""GetThreadHistoryUseCase — rebuild the full history of a thread grouped by turn.

Loads the Thread and its TraceEvents, then groups events by ``turn_id``
(ordered by sequence) and rebuilds the HUMAN/AI Messages via
:meth:`Message.from_trace_event`. Intermediate events (THINKING, CONTENT,
TOOL_CALL, TOOL_RESULT) are kept in ``Turn.events``.
"""

from collections import defaultdict

from src.application.responses.thread_history import ThreadHistory, Turn
from src.domain.entities.message import Message
from src.domain.entities.trace_event import TraceEvent, TraceEventType
from src.domain.ports.thread_repository import ThreadRepository
from src.domain.ports.trace_event_repository import TraceEventRepository
from src.domain.services.trace.slimming import (
    cap_message_payload_thinking,
    slim_history_events,
)


def project_turn(turn_id: str, events: list[TraceEvent]) -> Turn:
    """Project one turn's chronological events into the history Turn DTO.

    A multi-round HITL resume emits several AI_MESSAGE events in one turn
    (one per intermediate park + the final one) — the LAST is the turn's
    authoritative final message; the intermediate parks stay visible as
    events.
    """
    human_ev = next((e for e in events if e.type is TraceEventType.HUMAN_MESSAGE), None)
    ai_events = [e for e in events if e.type is TraceEventType.AI_MESSAGE]
    ai_ev = ai_events[-1] if ai_events else None
    final_ai_id = ai_ev.id if ai_ev is not None else None
    intermediate = [
        e
        for e in events
        if e.type is not TraceEventType.HUMAN_MESSAGE
        and (e.type is not TraceEventType.AI_MESSAGE or e.id != final_ai_id)
    ]
    return Turn(
        turn_id=turn_id,
        human_message=Message.from_trace_event(human_ev) if human_ev else None,
        ai_message=Message.from_trace_event(ai_ev) if ai_ev else None,
        events=intermediate,
    )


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
            turns.append(project_turn(turn_id, turns_map[turn_id]))

        return ThreadHistory(thread=thread, turns=turns)
