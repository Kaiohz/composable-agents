"""ListPendingHitlUseCase — the exact gates awaiting a decision."""

from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.entities.tool_call import ToolCall


class ListPendingHitlUseCase:
    """List the still-pending gates of a thread (thin pass to the port)."""

    def __init__(self, tool_calls: ToolCallRepository) -> None:
        self._tool_calls = tool_calls

    async def execute(self, thread_id: str) -> list[ToolCall]:
        """Return the pending gates with their exact tool_call ids."""
        return await self._tool_calls.pending(thread_id)
