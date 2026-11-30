"""GetToolCallUseCase — one row, with its full result when asked."""

from src.domain.entities.tool_call import ToolCall
from src.domain.entities.trace_event import TraceEventType
from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.ports.trace_event_repository import TraceEventRepository


class GetToolCallUseCase:
    """Fetch one tool call row; ``include_result`` joins the TOOL_RESULT
    payload by the row's ``result_event_id`` (metadata fallback for rows
    predating the projection)."""

    def __init__(
        self,
        tool_calls: ToolCallRepository,
        trace_repo: TraceEventRepository,
    ) -> None:
        self._tool_calls = tool_calls
        self._trace_repo = trace_repo

    async def execute(
        self,
        thread_id: str,
        tool_call_id: str,
        *,
        include_result: bool = False,
    ) -> dict | None:
        """The row dict (``result`` key added when include_result is set)."""
        call = await self._tool_calls.get(thread_id, tool_call_id)
        if call is None:
            return None
        payload: dict = call.model_dump(mode="json")
        if include_result:
            payload["result"] = await self._load_result(thread_id, call)
        return payload

    async def _load_result(self, thread_id: str, call: ToolCall) -> str | None:
        """The full TOOL_RESULT content: by event id first, then a targeted
        turn scan (``metadata.tool_call_id``) for rows predating the
        projection."""
        direct = await self._result_by_event_id(thread_id, call)
        if direct is not None:
            return direct
        return await self._result_by_turn_scan(thread_id, call)

    async def _result_by_event_id(self, thread_id: str, call: ToolCall) -> str | None:
        """The result via the row's direct pointer (projected rows)."""
        if call.result_event_id is None:
            return None
        events = await self._trace_repo.list_by_event_id(thread_id, call.result_event_id)
        return events[-1].content if events else None

    async def _result_by_turn_scan(self, thread_id: str, call: ToolCall) -> str | None:
        """The result via a targeted turn scan (legacy rows, no pointer)."""
        events = await self._trace_repo.list_by_turn(thread_id, call.turn_id)
        matched = [
            e
            for e in events
            if e.type is TraceEventType.TOOL_RESULT and (e.metadata or {}).get("tool_call_id") == call.id
        ]
        return matched[-1].content if matched else None
