"""Response DTOs for thread history (Ticket 3).

Groups TraceEvents by turn, with the reconstructed HUMAN/AI Messages and the
list of intermediate trace events (THINKING, CONTENT, TOOL_CALL, …).
"""

from datetime import datetime

from pydantic import BaseModel

from src.domain.entities.message import Message
from src.domain.entities.thread import Thread
from src.domain.entities.trace_event import TraceEvent, TraceEventType


class Turn(BaseModel):
    """A single conversation turn inside a thread.

    Attributes:
        turn_id: Identifier grouping all events of this turn.
        human_message: Reconstructed human Message (None if missing).
        ai_message: Reconstructed AI Message (None if the turn crashed before
            the AI_MESSAGE event was emitted).
        events: Intermediate TraceEvents (everything except HUMAN_MESSAGE and
            AI_MESSAGE — tool envelopes are excluded from the payload, the
            UI fetches their rows lazily through /tool-calls).
        tool_call_count: How many tool calls the turn ANNOUNCED — the
            collapsed ``Tools (N)`` badge of the grouped UI. Individual rows
            (name/args/status/result) come from the /tool-calls endpoints.
    """

    turn_id: str
    human_message: Message | None
    ai_message: Message | None
    events: list[TraceEvent]
    tool_call_count: int = 0


def project_turn(
    turn_id: str,
    events: list[TraceEvent],
    tool_call_count: int = 0,
    excluded: set[TraceEventType] | frozenset[TraceEventType] = frozenset(),
) -> Turn:
    """Project one turn's chronological events into the history Turn DTO.

    A multi-round HITL resume emits several AI_MESSAGE events in one turn
    (one per intermediate park + the final one) — the LAST is the turn's
    authoritative final message; the intermediate parks stay visible as
    events.

    Args:
        turn_id: Identifier grouping the turn's events.
        events: The turn's chronological events (already read-side slimmed).
        tool_call_count: The turn's announced tool-call count (the Tools(N)
            badge).
        excluded: Event types kept OUT of the payload — the grouped history
            excludes the TOOL_CALL/TOOL_RESULT envelopes (their runtime state
            lives in the tool_calls table; the UI fetches the rows lazily).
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
        and e.type not in excluded
    ]
    return Turn(
        turn_id=turn_id,
        human_message=Message.from_trace_event(human_ev) if human_ev else None,
        ai_message=Message.from_trace_event(ai_ev) if ai_ev else None,
        events=intermediate,
        tool_call_count=tool_call_count,
    )


class ThreadHistory(BaseModel):
    """Turn-limited history of a thread grouped by turn (lazy contract).

    Attributes:
        thread: The parent Thread.
        turns: The projected turns — the MOST RECENT page (ordered old→new).
        has_older: True when older turns remain (load-older cursor).
        oldest_ts: The oldest projected turn's timestamp (the cursor for the
            next page).
    """

    thread: Thread
    turns: list[Turn]
    has_older: bool = False
    oldest_ts: datetime | None = None
