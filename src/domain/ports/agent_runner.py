"""Outbound port: AgentRunner.

The runner is the LLM/graph boundary. It captures a full conversation turn as
a stream of :class:`~src.domain.entities.trace_event.TraceEvent` records:
HUMAN_MESSAGE first, intermediate events (THINKING/CONTENT/TOOL_CALL/
TOOL_RESULT), then a final AI_MESSAGE.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from src.domain.entities.hitl_decision import HitlDecision
from src.domain.entities.human_turn import HumanTurnContent
from src.domain.entities.message import Message
from src.domain.entities.trace_event import TraceEvent


class AgentRunner(ABC):
    """Outbound port implemented by the deep-agent infrastructure adapter."""

    @abstractmethod
    async def invoke(
        self, thread_id: str, message: str | HumanTurnContent, turn_id: str
    ) -> tuple[Message, list[TraceEvent]]:
        """Invoke the agent and return the final Message + the full trace of events.

        Args:
            thread_id: The conversation thread identifier.
            message: The human turn payload — the plain message string (legacy
                path, REQ-017) or a prepared content-block turn (attachments,
                REQ-018).
            turn_id: Identifier grouping all events of this turn.

        Returns:
            A tuple ``(final_message, trace_events)`` where ``final_message`` is the
            AI :class:`Message` reconstructed from the trailing AI_MESSAGE event,
            and ``trace_events`` is the full ordered list of TraceEvents.
        """
        ...

    @abstractmethod
    def stream(self, thread_id: str, message: str | HumanTurnContent, turn_id: str) -> AsyncIterator[TraceEvent]:
        """Stream all TraceEvents of a turn.

        Emits HUMAN_MESSAGE first (with the attachment metadata in
        ``metadata.attachments`` when the turn carries attachments), intermediate
        events (THINKING, CONTENT, TOOL_CALL, TOOL_RESULT) as they arrive from
        the graph, then AI_MESSAGE as the trailing event.

        Args:
            thread_id: The conversation thread identifier.
            message: The human turn payload (plain string or prepared content
                blocks — REQ-017/REQ-018).
            turn_id: Identifier grouping all events of this turn.

        Yields:
            TraceEvent instances in turn order.
        """
        ...

    @abstractmethod
    async def resume_hitl(
        self,
        thread_id: str,
        decisions: list[HitlDecision],
        turn_id: str,
        banned_tools: frozenset[str] = frozenset(),
    ) -> tuple[Message, list[TraceEvent]]:
        """Resume a paused HITL turn with the human decisions.

        Args:
            thread_id: The conversation thread identifier.
            decisions: One :class:`HitlDecision` per interrupted tool call, in
                the positional order of the pending action requests.
            turn_id: Identifier grouping all events of this turn.
            banned_tools: Tool names the owner rejected earlier in this turn
                chain — retries of these are auto-rejected instead of
                surfacing a new gate (reject finality).

        Returns:
            A tuple ``(final_message, trace_events)`` where ``final_message``
            is the resulting AI :class:`Message` and ``trace_events`` is the
            full ordered list of TraceEvents (HITL_DECISION events first, then
            intermediate events, then a trailing AI_MESSAGE).

        Raises:
            AgentError: When there is no pending interrupt, when a decision
                references an unknown tool call id, when decisions are missing
                for some interrupted tool calls, when on graph failure, or when
                the agent keeps re-attempting a rejected operation past the
                automatic-rejection cap. A failed resume may still have
                produced trace events (the owner's decision and any automatic
                rejections): they are attached to the raised error as a
                ``partial_trace`` attribute for the caller to persist.
        """
        ...

    # ------------------------------------------------------------------ #
    # Pending gate introspection (feat-hitl-tool-calls)
    # ------------------------------------------------------------------ #

    @abstractmethod
    async def pending_gate_names(self, thread_id: str) -> list[str] | None:
        """The gate names the HITL middleware expects decisions for.

        The authoritative source: the parked interrupt's ``action_requests``
        (root gates AND the subagent gates propagated through the ``task``
        tool). ``None`` signals an unreadable checkpoint state.

        Returns:
            The ordered gate names, an empty list when nothing is parked, or
            ``None`` when the state is unreadable.
        """
        ...

    # ------------------------------------------------------------------ #
    # Deprecated single-decision HITL helpers (kept as concrete passthroughs
    # for backward compatibility). New code should call ``resume_hitl`` with
    # a list of :class:`HitlDecision`. These wrappers build a one-element
    # decisions list and delegate to ``resume_hitl``.
    # ------------------------------------------------------------------ #

    async def approve_hitl(self, thread_id: str, tool_call_id: str) -> Message:
        """Deprecated: approve a single interrupted tool call via ``resume_hitl``."""
        message, _ = await self.resume_hitl(
            thread_id, [HitlDecision(tool_call_id=tool_call_id, action="approve")], turn_id=""
        )
        return message

    async def reject_hitl(self, thread_id: str, tool_call_id: str, reason: str | None = None) -> Message:
        """Deprecated: reject a single interrupted tool call via ``resume_hitl``."""
        message, _ = await self.resume_hitl(
            thread_id, [HitlDecision(tool_call_id=tool_call_id, action="reject", reason=reason)], turn_id=""
        )
        return message

    async def edit_hitl(self, thread_id: str, tool_call_id: str, edits: dict) -> Message:
        """Deprecated: edit a single interrupted tool call via ``resume_hitl``."""
        message, _ = await self.resume_hitl(
            thread_id, [HitlDecision(tool_call_id=tool_call_id, action="edit", edits=edits)], turn_id=""
        )
        return message
