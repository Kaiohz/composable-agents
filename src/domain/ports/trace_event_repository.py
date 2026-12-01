"""Outbound port: TraceEventRepository.

Persistence boundary for :class:`~src.domain.entities.trace_event.TraceEvent`.
The repository is the single source of truth for everything that happened inside
a thread; ``Message`` projections are rebuilt from the HUMAN_MESSAGE + AI_MESSAGE
events.
"""

from abc import ABC, abstractmethod

from src.domain.entities.trace_event import TraceEvent


class TraceEventRepository(ABC):
    """Outbound port for persisting and retrieving trace events."""

    @abstractmethod
    async def add(self, thread_id: str, event: TraceEvent) -> None:
        """Persist a single trace event.

        Args:
            thread_id: Parent thread id.
            event: The trace event to persist.

        Raises:
            ThreadNotFoundError: If the thread does not exist.
            StorageError: On infrastructure failure.
        """
        ...

    @abstractmethod
    async def add_batch(self, thread_id: str, events: list[TraceEvent]) -> None:
        """Persist a batch of trace events atomically.

        Args:
            thread_id: Parent thread id.
            events: The trace events to persist.

        Raises:
            ThreadNotFoundError: If the thread does not exist.
            StorageError: On infrastructure failure.
        """
        ...

    @abstractmethod
    async def list_by_thread(self, thread_id: str) -> list[TraceEvent]:
        """List all trace events for a thread, ordered by timestamp.

        Args:
            thread_id: Parent thread id.

        Returns:
            A list of TraceEvent ordered by timestamp (oldest first).
        """
        ...

    @abstractmethod
    async def list_by_turn(self, thread_id: str, turn_id: str) -> list[TraceEvent]:
        """List trace events for a specific turn of a thread.

        Args:
            thread_id: Parent thread id.
            turn_id: Turn identifier.

        Returns:
            A list of TraceEvent ordered by timestamp.
        """
        ...

    @abstractmethod
    async def list_messages(self, thread_id: str) -> list[TraceEvent]:
        """List only HUMAN_MESSAGE + AI_MESSAGE events for a thread.

        Used to rebuild the backward-compatible ``Message`` projection.

        Args:
            thread_id: Parent thread id.

        Returns:
            A list of TraceEvent filtered to HUMAN_MESSAGE + AI_MESSAGE,
            ordered by timestamp (oldest first).
        """
        ...

    @abstractmethod
    async def list_decision_events(self, thread_id: str) -> list[TraceEvent]:
        """List only HUMAN_MESSAGE + HITL_DECISION events for a thread.

        The reject-finality ban derivation consumes exactly these two types:
        a HUMAN_MESSAGE resets the ban chain, a reject HITL_DECISION extends
        it. Filtering at the query keeps the derivation off the full-thread
        scan (a long-running thread accumulates tens of thousands of events).

        Args:
            thread_id: Parent thread id.

        Returns:
            A list of TraceEvent filtered to HUMAN_MESSAGE + HITL_DECISION,
            ordered by timestamp (oldest first).
        """
        ...

    @abstractmethod
    async def list_by_event_id(self, thread_id: str, event_id: str) -> list[TraceEvent]:
        """Fetch ONE trace event by its id (scoped to the thread).

        Args:
            thread_id: Parent thread id (scopes the lookup + RLS).
            event_id: The event's primary key.

        Returns:
            A single-element list, or an empty list when unknown.
        """
        ...

    @abstractmethod
    async def list_history_events(self, thread_id: str) -> list[TraceEvent]:
        """The /history projection input: NON-tool events only.

        The TOOL_CALL/TOOL_RESULT envelopes are excluded AT THE QUERY (their
        hydration transferred ~20 MB of payloads before the projection
        discarded them — the /history read took 43 s). The grouped UI reads
        their runtime state from the tool_calls rows instead.

        Args:
            thread_id: Parent thread id.

        Returns:
            The remaining events (messages, thinking, content, hitl
            decisions), ordered by timestamp + sequence.
        """
        ...
