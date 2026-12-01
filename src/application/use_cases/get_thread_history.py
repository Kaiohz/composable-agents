"""GetThreadHistoryUseCase — the turn-limited, lazy history of a thread.

Loads ONLY the most recent turns (default 20); the streaming fragments are
aggregated inside PostgreSQL per (turn, source); tool state never travels —
it lives in the tool_calls rows (the grouped UI fetches the rows/result
lazily). ``has_older`` tells the client to fetch the previous page on
demand (load-older).
"""

from collections import defaultdict
from datetime import datetime

from src.application.responses.thread_history import ThreadHistory, Turn, project_turn
from src.domain.entities.trace_event import TraceEventType
from src.domain.ports.thread_repository import ThreadRepository
from src.domain.ports.trace_event_repository import TraceEventRepository
from src.domain.services.trace.slimming import (
    cap_message_payload_thinking,
    slim_history_events,
)

_TOOL_ENVELOPES: set[TraceEventType] = {
    TraceEventType.TOOL_CALL,
    TraceEventType.TOOL_RESULT,
}

DEFAULT_TURN_LIMIT = 20
MAX_TURN_LIMIT = 50


class GetThreadHistoryUseCase:
    """The LAZY history read: recent turns first, older turns on demand."""

    def __init__(self, threads: ThreadRepository, trace_repo: TraceEventRepository) -> None:
        self._threads = threads
        self._trace_repo = trace_repo

    async def execute(
        self,
        thread_id: str,
        *,
        turn_limit: int = DEFAULT_TURN_LIMIT,
        before_ts: datetime | None = None,
    ) -> ThreadHistory:
        """Project the thread's LAST ``turn_limit`` turns.

        Args:
            thread_id: Conversation thread identifier.
            turn_limit: How many recent turns (default 20, max 50).
            before_ts: Load-older cursor (exclusive).

        Returns:
            The ThreadHistory with ``has_older`` / ``oldest_ts`` pagination
            markers on the response object.
        """
        thread = await self._threads.get(thread_id)
        bounded = max(1, min(turn_limit, MAX_TURN_LIMIT))
        trace_events, has_older, tool_counts = await self._trace_repo.list_history_events(
            thread_id, turn_limit=bounded, before_ts=before_ts
        )
        trace_events = slim_history_events([cap_message_payload_thinking(ev) for ev in trace_events])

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

        history = ThreadHistory(thread=thread, turns=turns)
        history.has_older = has_older
        history.oldest_ts = min((t.events[0].timestamp for t in turns if t.events), default=None)
        return history
