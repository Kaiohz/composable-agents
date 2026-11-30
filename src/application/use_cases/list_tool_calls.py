"""ListToolCallsUseCase — lightweight tool-call rows for a thread."""

from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.entities.tool_call import ToolCall, ToolCallStatus


class ListToolCallsUseCase:
    """Project the runtime tool-call rows for the list endpoint (thin)."""

    def __init__(self, tool_calls: ToolCallRepository) -> None:
        self._tool_calls = tool_calls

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
        return await self._tool_calls.list_calls(
            thread_id,
            status=status,
            turn_id=turn_id,
            limit=max(1, min(limit, 500)),
            offset=max(0, offset),
        )
