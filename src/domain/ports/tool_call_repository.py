"""Outbound port: ToolCallRepository.

The runtime tool-call lifecycle (HITL gates + results) as first-class rows.
The ``trace_events`` log stays the append-only audit record; this port adds
the queryable state on top of it.
"""

from abc import ABC, abstractmethod

from src.domain.entities.hitl_decision import HitlDecision
from src.domain.entities.tool_call import (
    PendingGate,
    ToolCall,
    ToolCallStatus,
    ToolResultRef,
)


class ToolCallRepository(ABC):
    """Outbound port implemented by the Postgres tool-call adapter."""

    @abstractmethod
    async def sync_pending(self, thread_id: str, gates: list[PendingGate], user_id: str | None = None) -> None:
        """Upsert parked-gate rows (status=pending) for the tool calls a turn
        interrupted. Existing rows (e.g. from a previous park) keep their id;
        the status resets to pending only when it was not already decided.

        Args:
            thread_id: The owning conversation thread.
            gates: The pending gates derived from the parked turn's trace.
            user_id: Owner to denormalize (resolved from the parent thread
                when None).
        """
        ...

    @abstractmethod
    async def has_any(self, thread_id: str) -> bool:
        """True when the thread carries AT LEAST ONE tool_calls row.

        Distinguishes 'genuinely decided' (rows exist, none pending → a
        replay resume is a conflict) from 'legacy park' (the checkpoint
        predates the projection — the runner keeps its own pairing)."""
        ...

    @abstractmethod
    async def pending(self, thread_id: str) -> list[ToolCall]:
        """List the pending gates of a thread (status=pending), park order."""
        ...

    @abstractmethod
    async def decide(
        self,
        thread_id: str,
        decisions: list[HitlDecision],
        *,
        source: str = "chat",
    ) -> None:
        """Record owner decisions: rows move out of pending
        (approved/rejected/edited) and hitl_decisions rows are inserted.

        Args:
            thread_id: The owning conversation thread.
            decisions: The validated decisions to apply.
            source: ``chat`` (REST), ``mcp`` (control plane) — for the audit.
        """
        ...

    @abstractmethod
    async def upsert_results(self, thread_id: str, results: list[ToolResultRef], user_id: str | None = None) -> None:
        """Upsert executed-call rows: completed (with a ≤500-char result
        summary + the full payload's trace event id) or failed.

        Idempotent: replaying the same trace produces the same row state.
        """
        ...

    @abstractmethod
    async def list_calls(
        self,
        thread_id: str,
        *,
        status: ToolCallStatus | None = None,
        turn_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[ToolCall]:
        """List a thread's tool call rows, newest first, optional filters."""
        ...

    @abstractmethod
    async def get(self, thread_id: str, tool_call_id: str) -> ToolCall | None:
        """Fetch one tool call row, or None when unknown to this thread."""
        ...
