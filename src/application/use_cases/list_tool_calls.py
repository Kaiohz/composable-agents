"""ListToolCallsUseCase — lightweight tool-call rows for a thread."""

from src.domain.entities.tool_call import ToolCall, ToolCallStatus
from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.ports.trace_event_repository import TraceEventRepository
from src.domain.services.chat.tool_call_projection import derive_recorded_calls


class ListToolCallsUseCase:
    """Project the runtime tool-call rows for the list endpoint (thin).

    The ``tool_calls`` table carries the runtime projection. Turns that
    predate it (legacy history) hold their calls in the trace ONLY: the
    turn-scoped query falls back to ONE lazy turn read (bounded, on
    demand — never a full-thread hydration), so the UI drill-down stays
    functional for old turns.
    """

    def __init__(self, tool_calls: ToolCallRepository, trace_repo: TraceEventRepository) -> None:
        self._tool_calls = tool_calls
        self._trace_repo = trace_repo

    async def execute(
        self,
        thread_id: str,
        *,
        status: ToolCallStatus | None = None,
        turn_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[ToolCall]:
        """Return the thread's tool call rows, newest first (bounded)."""
        bounded = max(1, min(limit, 500))
        rows = await self._tool_calls.list_calls(
            thread_id,
            status=status,
            turn_id=turn_id,
            limit=bounded,
            offset=max(0, offset),
        )
        if rows or not turn_id:
            # A projection hit answers; the unfiltered thread query keeps
            # the projection-only contract (legacy turns read per turn).
            return rows
        # Legacy turn fallback: one bounded trace read of THIS turn.
        events = await self._trace_repo.list_by_turn(thread_id, turn_id)
        return derive_recorded_calls(events)[:bounded]
