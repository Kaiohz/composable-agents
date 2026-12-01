"""TraceEventRepository port — see the abstract class at the bottom.

The history projection input is TURN-LIMITED and SQL-AGGREGATED (lazy
loading, spec feat-hitl-tool-calls): the caller asks for the LAST N turns of
a thread, and the streaming fragments (thinking/content) are aggregated
inside PostgreSQL per (turn, source) — a single orchestration thread holds
860 000 raw fragment rows, hydrating them per request is the 43 s read.
"""

from abc import ABC, abstractmethod

from src.domain.entities.trace_event import TraceEvent


class TraceEventRepository(ABC):
    @abstractmethod
    async def add(self, thread_id: str, event: TraceEvent) -> None:
        """Persist a single trace event."""
        ...

    @abstractmethod
    async def add_batch(self, thread_id: str, events: list[TraceEvent]) -> None:
        """Persist a batch of trace events atomically (storage-slimmed)."""
        ...

    @abstractmethod
    async def list_by_thread(self, thread_id: str) -> list[TraceEvent]:
        """List ALL trace events for a thread (audit path — heavy by design)."""
        ...

    @abstractmethod
    async def list_by_turn(self, thread_id: str, turn_id: str) -> list[TraceEvent]:
        """List the events of ONE turn."""
        ...

    @abstractmethod
    async def list_messages(self, thread_id: str) -> list[TraceEvent]:
        """List only HUMAN_MESSAGE + AI_MESSAGE events for a thread."""
        ...

    @abstractmethod
    async def list_decision_events(self, thread_id: str) -> list[TraceEvent]:
        """List only HUMAN_MESSAGE + HITL_DECISION events (the ban derivation)."""
        ...

    @abstractmethod
    async def list_by_event_id(self, thread_id: str, event_id: str) -> list[TraceEvent]:
        """Fetch ONE trace event by its id (thread-scoped, single PK lookup)."""
        ...

    @abstractmethod
    async def list_tool_call_envelopes(self, thread_id: str, tool_call_id: str) -> list[TraceEvent]:
        """The TOOL_CALL + TOOL_RESULT events of ONE tool call (LAZY).

        A targeted keyset read (metadata ``tool_call_id``), never a full
        trace hydration: the drill-down detail path of turns that predate
        the ``tool_calls`` projection.
        """
        ...

    @abstractmethod
    async def list_history_events(
        self,
        thread_id: str,
        turn_limit: int = 20,
        before_ts=None,
    ) -> tuple[list[TraceEvent], bool, dict[str, int]]:
        """The turn-limited /history projection input (LAZY loads).

        Loads ONLY the ``turn_limit`` most recent turns of the thread; the
        streaming fragments are aggregated inside PostgreSQL per
        (turn, source) — ``has_older`` tells the caller whether older turns
        remain (the UI's load-older fetches them on demand).

        Args:
            thread_id: Parent thread id.
            turn_limit: How many recent turns to project (default 20).
            before_ts: Exclusive lower bound (ISO timestamp) — the load-older
                pagination cursor.

        Returns:
            ``(events, has_older, tool_counts)`` — the projection ordered by
            timestamp + sequence; ``tool_counts`` maps turn_id -> announced
            TOOL_CALL count (SQL COUNT — the envelopes are never hydrated).
        """
        ...
