"""DeepAgentRunner: TraceEvent-based capture for the deepagents graph.

The runner streams a full conversation turn as a sequence of
:class:`~src.domain.entities.trace_event.TraceEvent` records:

  1. ``HUMAN_MESSAGE``     — emitted immediately with the input text.
  2. Intermediate events    — ``THINKING``, ``CONTENT``, ``TOOL_CALL``,
                              ``TOOL_RESULT`` as the graph streams chunks.
  3. ``AI_MESSAGE``        — emitted last, with the final ``Message`` payload
                              (content, status, structured_response, thinking).

The ``invoke`` method materializes the whole trace and returns the final
``Message`` alongside the event list. ``stream`` yields each event as it is
produced.
"""

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.tool_node import TOOL_CALL_ERROR_TEMPLATE
from langgraph.types import Command
from pydantic import BaseModel

from src.domain.services.trace.slimming import THINKING_PAYLOAD_CAP

try:
    from langgraph._internal._constants import NS_SEP
except ImportError:
    NS_SEP = "|"

from src.domain.entities.hitl_decision import HitlDecision
from src.domain.entities.human_turn import HumanTurnContent
from src.domain.entities.message import Message, MessageRole, MessageStatus
from src.domain.entities.trace_event import TraceEvent, TraceEventType
from src.domain.errors.agent import AgentError
from src.domain.errors.messages import ErrorMessage
from src.domain.logging.messages import LogMessage
from src.domain.ports.agent_runner import AgentRunner
from src.domain.ports.tracing_provider import TracingProvider

logger = logging.getLogger(__name__)


# Tuple produced by ``_classify`` and consumed by ``_collect_trace``.
# (type, name, content, metadata)
ClassifiedEvent = tuple[TraceEventType, str | None, str | None, dict[str, Any] | None]

# Reject finality: after an owner rejects a gated operation, retries of the
# SAME tool (a new tool_call id, a new sub-agent delegation, different
# arguments) are auto-rejected without a new owner decision. Past this many
# automatic rejections the run is terminated instead of looping forever.
HITL_MAX_AUTO_REJECTS = 2

_AUTO_REJECT_MESSAGE = (
    "OWNER AUTO-REJECT: the owner already rejected `{name}` in this thread. "
    "The tool was not executed. Do NOT attempt this operation again — not with "
    "these arguments, not with different arguments, not through another "
    "sub-agent. Cancel the current objective, write a short run record, and "
    "END your turn."
)
_AUTO_REJECT_FINAL_MESSAGE = (
    "OWNER AUTO-REJECT (FINAL WARNING): the owner already rejected `{name}` "
    "and this automatic rejection is the last one. The tool was not executed. "
    "Another attempt will TERMINATE this run with an error. Stop the current "
    "objective now, write a short run record, and END your turn."
)


def _interrupt_preserving_error_handler(error: Exception) -> str:
    """Surface any tool error to the model — except interrupt signals.

    The ToolNode error handler replacement for ``_handle_tool_errors=True``:
    every exception becomes a ``ToolMessage`` so the LLM self-corrects, but a
    ``GraphBubbleUp`` re-raises — it is a pause request from a nested graph
    (a subagent's HITL gate raising ``GraphInterrupt`` through the ``task``
    tool), and the parent engine must record it for the thread to pause in
    ``awaiting_hitl``. Swallowing it would silently drop the approval gate.
    """

    if isinstance(error, GraphBubbleUp):
        raise error
    return TOOL_CALL_ERROR_TEMPLATE.format(error=repr(error))


class DeepAgentRunner(AgentRunner):
    """Adapter that turns a deepagents CompiledStateGraph into TraceEvents."""

    def __init__(
        self,
        graph: CompiledStateGraph,
        tracing_provider: TracingProvider | None = None,
        response_format_model: type[BaseModel] | None = None,
        stream_idle_timeout: float = 120.0,
        invoke_timeout: float = 120.0,
        model_name: str | None = None,
        provider: str | None = None,
    ):
        self._graph = graph
        self._tracing_provider = tracing_provider
        self._response_format_model = response_format_model
        # Max idle window (s) between streamed chunks before the graph is
        # considered stuck (e.g. a tool result was lost) and aborted. Max wall
        # time (s) for a non-streaming invoke/HITL call.
        self._stream_idle_timeout = stream_idle_timeout
        self._invoke_timeout = invoke_timeout
        # LLM-usage capture identity (dashboard spec §1): the resolved serving
        # model and the provider label recorded on each turn's
        # ``metadata.llm_usage``. Populated by the agent registry.
        self._model_name = model_name
        self._provider = provider
        self._patch_tool_node_error_handling()

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    def _patch_tool_node_error_handling(self) -> None:
        """Patch ToolNode to catch all tool errors (not just ToolInvocationError).

        By default, LangGraph's ToolNode only catches ToolInvocationError, which
        means Pydantic ValidationError from hallucinated parameters crashes the
        graph. A custom handler converts any exception into a ToolMessage,
        allowing the LLM to self-correct — EXCEPT interrupt signals: a
        ``GraphBubbleUp`` (``GraphInterrupt``) raised through a tool is a pause
        request from a nested graph (e.g. a subagent's HITL gate), never a tool
        failure. It must reach the parent engine for the thread to pause in
        ``awaiting_hitl``; converting it to an error message would silently
        drop the approval gate.

        TODO: Prefer configuring handle_tool_errors at ToolNode construction
        time in the factory, rather than monkey-patching at runtime.
        """
        tools_node = self._graph.nodes.get("tools")
        if tools_node is None:
            logger.warning(LogMessage.TOOLS_NODE_MISSING)
            return
        tool_node_impl = getattr(tools_node, "bound", None)
        if tool_node_impl is None:
            logger.warning(LogMessage.TOOLS_NODE_NO_BOUND)
            return
        if hasattr(tool_node_impl, "_handle_tool_errors"):
            tool_node_impl._handle_tool_errors = _interrupt_preserving_error_handler
            logger.info(LogMessage.TOOLNODE_PATCHED)
        else:
            logger.warning(LogMessage.TOOLNODE_PATCH_MISSING_ATTR)

    # ------------------------------------------------------------------ #
    # Structured-response helpers (preserved from previous implementation)
    # ------------------------------------------------------------------ #

    def _validate_structured_response(self, data: dict) -> dict:
        """Validate structured_response against the response_format model.

        Strips any extra fields not defined in the schema and logs warnings.
        """
        try:
            validated = self._response_format_model.model_validate(data)  # type: ignore[union-attr]
            cleaned = validated.model_dump()
            self._log_extra_fields(data, cleaned)
            return cleaned
        except Exception:
            logger.warning(LogMessage.STRUCTURED_RESPONSE_VALIDATION_FAILED)
            return data

    @staticmethod
    def _log_extra_fields(original: dict, cleaned: dict) -> None:
        """Log any top-level or nested fields that were stripped."""
        for key in original:
            if key not in cleaned:
                logger.warning(LogMessage.STRUCTURED_FIELD_STRIPPED, key)
            elif isinstance(original[key], dict) and isinstance(cleaned[key], dict):
                for sub_key in original[key]:
                    if sub_key not in cleaned[key]:
                        logger.warning(LogMessage.STRUCTURED_NESTED_FIELD_STRIPPED, key, sub_key)

    @staticmethod
    def _is_nonblank_str(val: object) -> bool:
        return isinstance(val, str) and val.strip() != ""

    def _build_config(self, thread_id: str) -> RunnableConfig:
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        if self._tracing_provider:
            callbacks = self._tracing_provider.get_callbacks()
            if callbacks:
                config["callbacks"] = callbacks
        return config

    async def _aget_state(self, config: RunnableConfig):
        """Read the graph state, preferring the async ``aget_state`` API.

        ``CompiledStateGraph`` exposes both ``aget_state`` (async) and
        ``get_state`` (sync). We prefer the async one (required for the
        Postgres checkpointer). Some test doubles only wire ``get_state`` and
        leave ``aget_state`` as an unconfigured AsyncMock whose awaited result
        has a non-dict ``values`` — in that case we transparently fall back to
        the synchronous ``get_state`` so both contracts keep working.
        """
        state = await self._graph.aget_state(config)
        values = getattr(state, "values", None)
        if not isinstance(values, dict):
            return self._graph.get_state(config)
        return state

    def _resolve_status(self, all_tool_calls, state, resume_decided_ids: set[str] | None) -> MessageStatus:
        """Derive the final Message status from the graph state."""
        interrupts = getattr(state, "interrupts", None)
        if resume_decided_ids is not None:
            new_tool_call_ids = {tc.get("id") for tc in all_tool_calls if tc.get("id") not in resume_decided_ids}
            return MessageStatus.AWAITING_HITL if (interrupts and new_tool_call_ids) else MessageStatus.COMPLETED
        return MessageStatus.AWAITING_HITL if interrupts else MessageStatus.COMPLETED

    def _resolve_structured_response(self, raw_structured) -> dict | None:
        """Extract and validate the native structured_response, if any."""
        structured_response: dict | None = None
        if hasattr(raw_structured, "model_dump"):
            structured_response = raw_structured.model_dump()
        elif isinstance(raw_structured, dict):
            structured_response = raw_structured
        if structured_response is not None and self._response_format_model is not None:
            return self._validate_structured_response(structured_response)
        if structured_response is None and self._response_format_model is not None:
            logger.warning(LogMessage.STRUCTURED_RESPONSE_MISSING)
        return structured_response

    async def _build_response(
        self,
        result: dict,
        config: RunnableConfig,
        thinking: str | None,
        resume_decided_ids: set[str] | None = None,
    ) -> Message:
        """Build the final AI Message from the graph state.

        Args:
            result: Dict with ``messages`` and optional ``structured_response``.
            config: LangGraph runnable config.
            thinking: Concatenated thinking content (if any).
            resume_decided_ids: When set, this is a HITL resume and these are
                the tool_call ids just decided. Status is ``AWAITING_HITL`` only
                if the last message carries tool_calls whose ids are NOT a
                subset of these (i.e. a NEW interrupt appeared); otherwise
                ``COMPLETED``. When ``None`` (invoke/stream), status is derived
                from ``state.interrupts`` as before.
        """
        messages = result.get("messages", [])
        if not messages:
            raise AgentError(ErrorMessage.AGENT_NO_FINAL_MESSAGES)
        last_message = messages[-1]
        all_tool_calls = getattr(last_message, "tool_calls", None) or []
        state = await self._aget_state(config)
        status = self._resolve_status(all_tool_calls, state, resume_decided_ids)
        structured_response = self._resolve_structured_response(result.get("structured_response"))

        return Message(
            role=MessageRole.AI,
            content=last_message.content,
            tool_calls=all_tool_calls or None,
            status=status,
            structured_response=structured_response,
            thinking=thinking,
        )

    # ------------------------------------------------------------------ #
    # TraceEvent classification helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_source(metadata: dict) -> str | None:
        """Extract subagent name from ``langgraph_checkpoint_ns``.

        The ``langgraph_checkpoint_ns`` value uses ``NS_SEP`` ("|") as a
        separator and looks like ``"Agent:task:security-auditor:tools"`` for
        subagent events. We look for the ``"task"`` token and return the part
        that follows it.

        Args:
            metadata: LangGraph stream metadata dict.

        Returns:
            The subagent name, or ``None`` for parent-agent events / missing ns.
        """
        ns = metadata.get("langgraph_checkpoint_ns", "")
        if not ns:
            return None
        parts = ns.split(NS_SEP)
        if "task" in parts:
            idx = parts.index("task")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        return None

    @staticmethod
    def _classify_thinking(additional: dict, chunk) -> tuple[ClassifiedEvent | None, bool]:
        """Classify thinking chunks. Returns (event, is_thinking)."""
        # OpenRouter normalizes reasoning-capable models (GLM, DeepSeek, R1…)
        # into ``delta.reasoning`` which langchain-openai maps to
        # ``additional_kwargs["reasoning"]``; DeepSeek sends the legacy
        # ``reasoning_content``; Anthropic uses ``type == "thinking"``.
        reasoning = additional.get("reasoning_content") or additional.get("reasoning")
        if DeepAgentRunner._is_nonblank_str(reasoning):
            return (TraceEventType.THINKING, None, reasoning, None), True
        if additional.get("type") == "thinking" and DeepAgentRunner._is_nonblank_str(getattr(chunk, "content", "")):
            return (TraceEventType.THINKING, None, chunk.content, None), True
        return None, False

    @staticmethod
    def _classify_tool_call_chunks(tool_call_chunks) -> list[ClassifiedEvent]:
        """Classify tool call announcement chunks, skipping incomplete ones."""
        events: list[ClassifiedEvent] = []
        for tc in tool_call_chunks:
            if not isinstance(tc, dict):
                continue
            tc_name = tc.get("name")
            if not tc_name:
                continue
            tc_args = tc.get("args")
            tc_id = tc.get("id")
            if isinstance(tc_args, str):
                args_str: str | None = tc_args
            elif tc_args is not None:
                args_str = json.dumps(tc_args)
            else:
                args_str = None
            meta = {"tool_call_id": tc_id} if tc_id else None
            events.append((TraceEventType.TOOL_CALL, tc_name, args_str, meta))
        return events

    @staticmethod
    def _classify_tool_result(chunk) -> ClassifiedEvent:
        """Classify a ToolMessage into a TOOL_RESULT event."""
        tool_name = getattr(chunk, "name", None)
        tool_call_id = getattr(chunk, "tool_call_id", None)
        meta = {"tool_call_id": tool_call_id} if tool_call_id else None
        raw_content = chunk.content
        if isinstance(raw_content, str):
            content_str: str | None = raw_content
        elif raw_content is None:
            content_str = None
        else:
            content_str = json.dumps(raw_content)
        return (TraceEventType.TOOL_RESULT, tool_name, content_str, meta)

    @staticmethod
    def _classify(chunk, _metadata: dict, _source: str | None) -> list[ClassifiedEvent]:
        """Classify a stream chunk into a list of ``(type, name, content, metadata)`` tuples.

        Args:
            chunk: A langchain message chunk (AIMessageChunk / ToolMessage / ...).
            _metadata: LangGraph stream metadata dict (unused, kept for future use).
            _source: Subagent name extracted from metadata (unused, kept for future use).

        Returns:
            List of tuples to be wrapped into TraceEvent by ``_collect_trace``.
        """
        events: list[ClassifiedEvent] = []
        additional = getattr(chunk, "additional_kwargs", {}) or {}

        thinking_event, is_thinking = DeepAgentRunner._classify_thinking(additional, chunk)
        if thinking_event:
            events.append(thinking_event)

        tool_call_chunks = getattr(chunk, "tool_call_chunks", None)
        if tool_call_chunks:
            events.extend(DeepAgentRunner._classify_tool_call_chunks(tool_call_chunks))

        if isinstance(chunk, ToolMessage):
            events.append(DeepAgentRunner._classify_tool_result(chunk))
        elif (
            not is_thinking and not tool_call_chunks and DeepAgentRunner._is_nonblank_str(getattr(chunk, "content", ""))
        ):
            events.append((TraceEventType.CONTENT, None, chunk.content, None))

        return events

    # ------------------------------------------------------------------ #
    # Core: collect the full trace of a turn
    # ------------------------------------------------------------------ #

    @staticmethod
    def _unpack_stream_item(item) -> tuple:
        """Unpack a streamed item into (chunk, metadata) or (None, {}) if unusable."""
        if not (isinstance(item, tuple) and len(item) == 2):
            return None, {}
        first, second = item
        if isinstance(second, tuple) and len(second) == 2:
            _, raw_metadata = second
            return second[0], raw_metadata if isinstance(raw_metadata, dict) else {}
        return first, second if isinstance(second, dict) else {}

    @staticmethod
    def _make_trace_event(
        thread_id: str,
        turn_id: str,
        seq: int,
        ev_type,
        source,
        name,
        content,
        metadata,
        timestamp: datetime | None = None,
    ) -> TraceEvent:
        return TraceEvent(
            id=str(uuid.uuid4()),
            thread_id=thread_id,
            turn_id=turn_id,
            type=ev_type,
            source=source,
            name=name,
            content=content,
            metadata=metadata,
            timestamp=timestamp or datetime.now(UTC),
            sequence=seq,
        )

    @staticmethod
    def _extract_usage(chunk) -> dict[str, Any] | None:
        """Return the chunk's LangChain ``usage_metadata``, if present.

        Args:
            chunk: A streamed message chunk (AIMessage/AIMessageChunk/...).

        Returns:
            The ``usage_metadata`` dict (input/output/total tokens) or ``None``
            when the chunk (or the LLM) carries no usage.
        """
        usage = getattr(chunk, "usage_metadata", None)
        if isinstance(usage, dict) and usage:
            return usage
        return None

    def _build_llm_usage(
        self, usage: dict[str, Any] | None, turn_start_ts: datetime | None, ai_ts: datetime
    ) -> dict[str, Any] | None:
        """Build the ``metadata.llm_usage`` payload of the turn's AI_MESSAGE.

        The payload carries the token counts from the LLM's ``usage_metadata``,
        the resolved serving model/provider identity and the wall-time
        ``duration_ms`` measured from the turn's first persisted event
        timestamp (the HUMAN_MESSAGE in conversational turns) to the terminal
        AI_MESSAGE timestamp — an ``int >= 0``.

        Args:
            usage: The captured ``usage_metadata`` (``None`` when the LLM
                returned no usage).
            turn_start_ts: The turn's start timestamp (or ``None`` when the
                turn has no leading event; the AI timestamp is used then).
            ai_ts: The terminal AI_MESSAGE timestamp.

        Returns:
            The ``llm_usage`` dict, or ``None`` when there is no usage — the
            AI_MESSAGE metadata then stays absent (missing-usage contract: the
            persisted event keeps its legacy shape and the usage aggregation
            later reports the run with zero tokens, cost=0 and priced=false).
        """
        if not usage:
            return None
        start = turn_start_ts or ai_ts
        return {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
            "model_name": self._model_name or "unknown",
            "provider": self._provider or "openai",
            "duration_ms": max(0, int((ai_ts - start).total_seconds() * 1000)),
        }

    async def _stream_intermediate_events(
        self,
        stream_iter,
        thread_id: str,
        usage_sink: dict[str, Any] | None = None,
    ) -> AsyncIterator[
        tuple[
            str | None, TraceEventType, str | None, str | None, dict[str, Any] | None, str | None, dict[str, Any] | None
        ]
    ]:
        """Yield (source, ev_type, ev_name, ev_content, ev_meta, thinking_content, usage_metadata) from the stream.

        Args:
            stream_iter: The graph item iterator (astream messages mode).
            thread_id: Log context thread id.
            usage_sink: Optional mutable dict receiving EVERY chunk's
                ``usage_metadata`` (last chunk wins) — the terminal usage-only
                chunk emits no trace event, so the side channel is the only
                way the collector sees it (dashboard §1-§2).
        """
        import time

        stream_start = time.monotonic()
        first_chunk_time: float | None = None
        while True:
            try:
                item = await asyncio.wait_for(anext(stream_iter), timeout=self._stream_idle_timeout)
            except StopAsyncIteration:
                break
            except TimeoutError as e:
                logger.error(LogMessage.AGENT_STREAM_IDLE_TIMEOUT, thread_id, self._stream_idle_timeout)
                raise AgentError(
                    ErrorMessage.AGENT_STREAM_IDLE_TIMEOUT.format(
                        thread_id=thread_id, timeout=self._stream_idle_timeout
                    )
                ) from e

            if first_chunk_time is None:
                first_chunk_time = time.monotonic()
                logger.info(LogMessage.AGENT_FIRST_CHUNK, thread_id, first_chunk_time - stream_start)

            chunk, metadata = self._unpack_stream_item(item)
            if chunk is None:
                continue

            source = self._extract_source(metadata)
            usage_metadata = self._extract_usage(chunk)
            # Side-channel capture (dashboard §1-§2): the terminal usage-only
            # chunk (empty choices) classifies into NO trace event — recording
            # it here keeps every chunk's usage visible to the collector even
            # when no event is emitted.
            if usage_metadata is not None and usage_sink is not None:
                usage_sink["usage"] = usage_metadata
            for ev_type, ev_name, ev_content, ev_meta in self._classify(chunk, metadata, source):
                thinking_content = ev_content if ev_type == TraceEventType.THINKING and ev_content else None
                yield source, ev_type, ev_name, ev_content, ev_meta, thinking_content, usage_metadata

    async def _collect_trace(
        self,
        thread_id: str,
        config: RunnableConfig,
        turn_id: str,
        graph_input: Any,
        leading_events: list[ClassifiedEvent],
        resume_decided_ids: set[str] | None = None,
        drop_parent_content: bool = False,
    ) -> AsyncIterator[TraceEvent]:
        """Yield every TraceEvent of a turn: leading events, intermediates, AI_MESSAGE.

        Args:
            thread_id: Conversation thread identifier.
            config: LangGraph runnable config (thread_id + tracing callbacks).
            turn_id: Identifier grouping all events of this turn.
            graph_input: Input fed to ``astream`` (``{"messages": [...]}`` for a
                human turn, or a ``Command(resume=...)`` for a HITL resume).
            leading_events: Events emitted before streaming starts (e.g. the
                HUMAN_MESSAGE event, or the HITL_DECISION events), already
                classified into ``(type, name, content, metadata)`` tuples.
            resume_decided_ids: When set, forwarded to ``_build_response`` to
                derive the resume-specific status (see ``_build_response``).
            drop_parent_content: When set (non-streaming ``invoke`` path),
                parent-level CONTENT chunks are skipped inline instead of being
                yielded and de-duped afterwards — the durable AI_MESSAGE event
                carries the authoritative, complete payload, and skipping keeps
                the persisted per-turn sequences contiguous.

        Yields:
            TraceEvent instances in turn order, with monotonic sequences.
        """
        seq = 0
        turn_start_ts: datetime | None = None

        for ev_type, ev_name, ev_content, ev_meta in leading_events:
            event = self._make_trace_event(thread_id, turn_id, seq, ev_type, None, ev_name, ev_content, ev_meta)
            if turn_start_ts is None:
                turn_start_ts = event.timestamp
            yield event
            seq += 1

        thinking_parts: list[str] = []
        captured_usage: dict[str, Any] | None = None
        stream_iter = aiter(
            self._graph.astream(
                graph_input,
                config=config,
                stream_mode="messages",
                subgraphs=True,
            )
        )
        # Side channel for per-chunk usage: see _stream_intermediate_events.
        usage_sink: dict[str, Any] = {}
        try:
            async for (
                source,
                ev_type,
                ev_name,
                ev_content,
                ev_meta,
                thinking_content,
                usage_metadata,
            ) in self._stream_intermediate_events(stream_iter, thread_id, usage_sink):
                if usage_metadata is not None:
                    captured_usage = usage_metadata
                if thinking_content:
                    thinking_parts.append(thinking_content)
                if drop_parent_content and source is None and ev_type is TraceEventType.CONTENT:
                    # Invoke path: parent-level CONTENT chunks are transient
                    # streaming artifacts — the durable AI_MESSAGE event below
                    # carries the authoritative payload. Skipping them inline
                    # (instead of the legacy post-hoc dedupe) keeps the
                    # persisted per-turn sequences contiguous.
                    continue
                yield self._make_trace_event(thread_id, turn_id, seq, ev_type, source, ev_name, ev_content, ev_meta)
                seq += 1
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(RuntimeError):
                    await aclose()

        state = await self._aget_state(config)
        values = getattr(state, "values", None) or {}
        result = {
            "messages": values.get("messages", []),
            "structured_response": values.get("structured_response"),
        }
        thinking = "".join(thinking_parts) if thinking_parts else None
        # The AI_MESSAGE payload embeds the turn's reasoning — cap it (the
        # full reasoning lives on the aggregated THINKING events; an
        # uncapped payload made one thread's projection reach 21 MB).
        if thinking and len(thinking) > THINKING_PAYLOAD_CAP:
            thinking = thinking[:THINKING_PAYLOAD_CAP]
        final_message = await self._build_response(result, config, thinking, resume_decided_ids)

        # LLM-usage capture (dashboard spec §1-§2): when the streamed final AI
        # event carried ``usage_metadata``, enrich ONLY the terminal
        # AI_MESSAGE TraceEvent metadata under ``llm_usage`` — preserving the
        # legacy event shape otherwise (no usage ⇒ metadata stays None).
        ai_ts = datetime.now(UTC)
        # The sink is authoritative: it sees EVERY chunk (including the
        # terminal usage-only chunk that emits no trace event).
        llm_usage = self._build_llm_usage(usage_sink.get("usage") or captured_usage, turn_start_ts, ai_ts)
        yield self._make_trace_event(
            thread_id,
            turn_id,
            seq,
            TraceEventType.AI_MESSAGE,
            None,
            None,
            final_message.model_dump_json(),
            ({"llm_usage": llm_usage} if llm_usage else None),
            timestamp=ai_ts,
        )

    # ------------------------------------------------------------------ #
    # Prepared human turns (chat attachments REQ-017/018/019)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _prepare_turn_input(message: str | HumanTurnContent) -> tuple[Any, list[ClassifiedEvent]]:
        """Build the graph input + leading HUMAN_MESSAGE event for a turn.

        Args:
            message: The plain message string (legacy path — REQ-017 guarantees
                the exact same graph input) or a :class:`HumanTurnContent` with
                standard multimodal content blocks (REQ-018).

        Returns:
            Tuple ``(graph_input, leading_events)``. The attachments metadata
            rides on the HUMAN_MESSAGE event metadata (REQ-020) and NEVER
            carries any base64 payload (REQ-021).
        """
        if not isinstance(message, HumanTurnContent):
            legacy_input = {"messages": [{"role": "human", "content": message}]}
            return legacy_input, [(TraceEventType.HUMAN_MESSAGE, None, message, None)]

        graph_input: dict[str, Any] = {"messages": [{"role": "human", "content": list(message.content_blocks)}]}
        metadata: dict[str, Any] | None = None
        if message.attachments:
            metadata = {"attachments": list(message.attachments)}
        return graph_input, [(TraceEventType.HUMAN_MESSAGE, None, message.text, metadata)]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def stream(self, thread_id: str, message: str | HumanTurnContent, turn_id: str) -> AsyncIterator[TraceEvent]:
        """Stream all TraceEvents of a turn.

        Args:
            thread_id: Conversation thread identifier.
            message: Human input text (or prepared content-block turn).
            turn_id: Identifier grouping all events of this turn.

        Yields:
            TraceEvent instances in turn order.
        """
        config = self._build_config(thread_id)
        logger.info(LogMessage.AGENT_STREAMING, thread_id)
        return self._stream_impl(thread_id, message, config, turn_id)

    async def _stream_impl(
        self,
        thread_id: str,
        message: str | HumanTurnContent,
        config: RunnableConfig,
        turn_id: str,
    ) -> AsyncIterator[TraceEvent]:
        """Async generator backing ``stream`` (wraps ``_collect_trace`` with error handling)."""
        graph_input, leading_events = self._prepare_turn_input(message)
        try:
            async for event in self._collect_trace(thread_id, config, turn_id, graph_input, leading_events):
                yield event
        except AgentError:
            raise
        except Exception as e:
            logger.exception(LogMessage.AGENT_STREAMING_ERROR_LOG, thread_id)
            raise AgentError(ErrorMessage.AGENT_STREAMING_ERROR.format(error=e)) from e

    async def invoke(
        self, thread_id: str, message: str | HumanTurnContent, turn_id: str
    ) -> tuple[Message, list[TraceEvent]]:
        """Invoke the agent and return the final Message + the full trace.

        Args:
            thread_id: Conversation thread identifier.
            message: Human input text (or prepared content-block turn).
            turn_id: Identifier grouping all events of this turn.

        Returns:
            Tuple ``(final_message, trace_events)``.

        Raises:
            AgentError: On timeout, graph execution failure, or missing final state.
        """
        config = self._build_config(thread_id)
        logger.info(LogMessage.AGENT_INVOKING, thread_id)
        turn_text = message.text if isinstance(message, HumanTurnContent) else message
        logger.info(LogMessage.AGENT_MESSAGE, thread_id, (turn_text or "")[:200])
        try:
            start = time.monotonic()
            graph_input, leading_events = self._prepare_turn_input(message)
            trace: list[TraceEvent] = []
            final_message: Message | None = None
            async for event in self._collect_trace(
                thread_id, config, turn_id, graph_input, leading_events, drop_parent_content=True
            ):
                trace.append(event)
                if event.type == TraceEventType.AI_MESSAGE:
                    final_message = Message.from_trace_event(event)
            elapsed = time.monotonic() - start
            if final_message is None:
                # Fallback: no AI_MESSAGE was emitted (shouldn't happen with a
                # well-behaved graph). Build the response directly from ainvoke
                # with the SAME prepared graph input (REQ-019).
                result = await asyncio.wait_for(
                    self._graph.ainvoke(graph_input, config=config),
                    timeout=self._invoke_timeout,
                )
                final_message = await self._build_response(result, config, None)
            logger.info(LogMessage.AGENT_INVOKE_COMPLETE, thread_id, final_message.status, elapsed)
            return final_message, trace
        except TimeoutError as e:
            logger.error(LogMessage.AGENT_INVOKE_TIMEOUT, thread_id, self._invoke_timeout)
            raise AgentError(
                ErrorMessage.AGENT_INVOKE_TIMEOUT.format(thread_id=thread_id, timeout=self._invoke_timeout)
            ) from e
        except AgentError:
            raise
        except Exception as e:
            logger.exception(LogMessage.AGENT_EXECUTION_ERROR_LOG, thread_id)
            raise AgentError(ErrorMessage.AGENT_EXECUTION_ERROR.format(error=e)) from e

    # ------------------------------------------------------------------ #
    # HITL resume (replaces approve/reject/edit_hitl)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _last_ai_message(messages) -> object | None:
        """Return the last message with non-empty tool_calls from ``messages``, else None.

        Mirrors the langchain HITL middleware selection (last AIMessage with
        tool_calls) but uses a duck-typed check (``tool_calls`` attribute) so it
        also works with test doubles that are not real :class:`AIMessage`
        instances.
        """
        for msg in reversed(messages):
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                return msg
        return None

    @staticmethod
    def _pair_action_requests(last_ai_message, action_requests: list[dict]) -> list[tuple[str, dict]]:
        """Pair interrupted tool_call ids with their action_requests positionally.

        The langchain ``after_model`` middleware builds ``action_requests`` by
        iterating the last AI message's ``tool_calls`` in order and keeping only
        those matching ``interrupt_on`` (see langchain/agents/middleware/
        human_in_the_loop.py). We reconstruct that positional mapping here.

        Args:
            last_ai_message: The last AIMessage carrying ``tool_calls``.
            action_requests: The interrupt's ``action_requests`` list.

        Returns:
            Ordered list of ``(tool_call_id, action_request)`` pairs.

        Raises:
            AgentError: If the action_requests count/names do not line up with
                the filtered tool_calls.
        """
        tool_calls = getattr(last_ai_message, "tool_calls", []) or []
        pairs: list[tuple[str, dict]] = []
        ar_idx = 0
        for tc in tool_calls:
            if ar_idx >= len(action_requests):
                break
            if tc.get("name") == action_requests[ar_idx].get("name"):
                pairs.append((tc.get("id"), action_requests[ar_idx]))
                ar_idx += 1
        if ar_idx != len(action_requests):
            raise AgentError(
                ErrorMessage.AGENT_HITL_RESUME_ERROR.format(error="action_requests/tool_calls positional mismatch")
            )
        return pairs

    def _build_resume_decisions(
        self,
        pairs: list[tuple[str, dict]],
        decisions: list[HitlDecision],
        last_ai_message,
        thread_id: str,
    ) -> tuple[list[dict], list[ClassifiedEvent]]:
        """Validate decisions against pending interrupts and build the resume payload.

        Args:
            pairs: Ordered ``(tool_call_id, action_request)`` pairs for the
                pending interrupts.
            decisions: Human decisions provided for this resume.
            last_ai_message: The last AIMessage carrying ``tool_calls`` (used to
                resolve tool names for ``edit`` decisions).
            thread_id: Thread id (for error messages).

        Returns:
            Tuple of ``(positional_decisions, leading_events)`` where
            ``positional_decisions`` is the list of dicts to feed to
            ``Command(resume={"decisions": ...})`` and ``leading_events`` is the
            list of HITL_DECISION classified events to emit in the trace.

        Raises:
            AgentError: On unknown tool_call_id or missing decision.
        """
        interrupted_ids = [tc_id for tc_id, _ in pairs]
        by_id = self._decisions_by_id(decisions, interrupted_ids, thread_id)
        tool_name_by_id = self._tool_name_by_id(pairs, last_ai_message)

        positional: list[dict[str, Any]] = []
        leading_events: list[ClassifiedEvent] = []
        for tc_id, _ar in pairs:
            decision = by_id[tc_id]
            positional.append(self._decision_payload(decision, tc_id, tool_name_by_id))
            leading_events.append(
                (
                    TraceEventType.HITL_DECISION,
                    decision.action,
                    decision.reason,
                    {"tool_call_id": tc_id, "edits": decision.edits, "tool_name": _ar.get("name")},
                )
            )
        return positional, leading_events

    @staticmethod
    def _decisions_by_id(
        decisions: list[HitlDecision],
        interrupted_ids: list[str],
        thread_id: str,
    ) -> dict[str, HitlDecision]:
        """Validate the human decisions against the pending gate ids.

        Args:
            decisions: Human decisions provided for this resume.
            interrupted_ids: Tool_call ids of the pending gates.
            thread_id: Thread id (for error messages).

        Returns:
            Decisions keyed by tool_call_id.

        Raises:
            AgentError: On an unknown tool_call_id or a missing decision.
        """
        by_id: dict[str, HitlDecision] = {}
        for decision in decisions:
            if decision.tool_call_id not in interrupted_ids:
                raise AgentError(
                    ErrorMessage.AGENT_HITL_UNKNOWN_TOOL_CALL.format(
                        tool_call_id=decision.tool_call_id, thread_id=thread_id
                    )
                )
            by_id[decision.tool_call_id] = decision
        if len(by_id) < len(interrupted_ids):
            raise AgentError(
                ErrorMessage.AGENT_HITL_MISSING_DECISION.format(
                    pending=len(interrupted_ids),
                    provided=len(by_id),
                    thread_id=thread_id,
                )
            )
        return by_id

    @staticmethod
    def _tool_name_by_id(pairs: list[tuple[str, dict]], last_ai_message) -> dict[str, str]:
        """Resolve tool names for ``edit`` decisions.

        Names come from the last AI message's tool_calls (root-level gates); a
        subagent gate has no root AIMessage — the pairs themselves carry each
        action_request's tool name.
        """
        names: dict[str, str] = {}
        for tc in getattr(last_ai_message, "tool_calls", []) or []:
            tc_id = tc.get("id")
            if tc_id is not None:
                names[tc_id] = tc.get("name") or ""
        names.update({tc_id: ar.get("name") or "" for tc_id, ar in pairs if ar.get("name")})
        return names

    @staticmethod
    def _decision_payload(decision: HitlDecision, tc_id: str, tool_name_by_id: dict[str, str]) -> dict[str, Any]:
        """Build the langchain HITL middleware decision payload for one gate.

        Raises:
            AgentError: On an unsupported decision action.
        """
        match decision.action:
            case "approve":
                return {"type": "approve"}
            case "reject":
                return {"type": "reject", "message": decision.reason or ""}
            case "edit":
                tool_name = tool_name_by_id.get(tc_id, tc_id)
                return {"type": "edit", "edited_action": {"name": tool_name, "args": decision.edits or {}}}
        raise AgentError(ErrorMessage.AGENT_HITL_RESUME_ERROR.format(error=f"unsupported action {decision.action!r}"))

    @staticmethod
    def _pair_decisions_with_requests(
        action_requests: list[dict],
        decisions: list[HitlDecision],
        thread_id: str,
    ) -> list[tuple[str, dict]]:
        """Pair client decisions with a SUBAGENT's action_requests, in order.

        A subagent's gate interrupts the parent thread through the ``task``
        tool: the gated tool_calls live in the paused subgraph state, which the
        root snapshot does not expose. The langchain HITL middleware applies
        resumed decisions POSITIONALLY (one per interrupted tool call, in
        order), so the composable contract here is the same: exactly one
        decision per action_request, paired in the given order.

        Args:
            action_requests: The interrupt's ``action_requests`` list.
            decisions: Human decisions provided for this resume.
            thread_id: Thread id (for error messages).

        Returns:
            Ordered list of ``(tool_call_id, action_request)`` pairs.

        Raises:
            AgentError: If the decision count does not cover every gate.
        """
        if len(decisions) != len(action_requests):
            raise AgentError(
                ErrorMessage.AGENT_HITL_MISSING_DECISION.format(
                    pending=len(action_requests),
                    provided=len(decisions),
                    thread_id=thread_id,
                )
            )
        return [
            (decision.tool_call_id, action_request)
            for decision, action_request in zip(decisions, action_requests, strict=True)
        ]

    async def _prepare_resume_input(
        self, thread_id: str, decisions: list[HitlDecision]
    ) -> tuple[Any, list[ClassifiedEvent], set[str], list[tuple[str, dict]]]:
        """Read the pending interrupt state and build the resume ``Command`` + leading events.

        Returns:
            ``(graph_input, leading_events, resume_decided_ids, pairs)`` where
            ``pairs`` are the ordered ``(tool_call_id, action_request)`` pairs
            of the pending gates (consumed by the reject-finality guard).

        Raises:
            AgentError: When there is no pending interrupt, no AIMessage with
                tool_calls, an unknown tool_call_id, or missing decisions.
        """
        state = await self._aget_state(self._build_config(thread_id))
        interrupts = getattr(state, "interrupts", None) or ()
        if not interrupts:
            logger.warning(LogMessage.HITL_NO_PENDING_INTERRUPT, thread_id)
            raise AgentError(ErrorMessage.AGENT_HITL_NO_PENDING_INTERRUPT.format(thread_id=thread_id))
        values = getattr(state, "values", None) or {}
        messages = values.get("messages", []) or []
        last_ai = self._last_ai_message(messages)
        if last_ai is None:
            raise AgentError(
                ErrorMessage.AGENT_HITL_RESUME_ERROR.format(error="no AIMessage with tool_calls found in state")
            )

        action_requests = self._interrupt_action_requests(interrupts[0], last_ai)
        pairs, names_ai = self._resume_pairs(action_requests, last_ai, decisions, thread_id)
        positional, leading_events = self._build_resume_decisions(pairs, decisions, names_ai, thread_id)
        resume_decided_ids = {tc_id for tc_id, _ in pairs}
        # ``Command``'s TypeVar is bound to Hashable and does not describe the
        # resume payload shape; the graph consumes it untyped (Any).
        graph_input: Any = Command(resume={"decisions": positional})
        return graph_input, leading_events, resume_decided_ids, pairs

    @staticmethod
    def _interrupt_action_requests(interrupt, last_ai) -> list[dict]:
        """The pending interrupt's ``action_requests``.

        Falls back to deriving them from the last AI message's tool_calls
        (each interrupted tool call maps 1:1 to an action request) — keeps the
        contract robust when the interrupt payload is not a plain dict (typed
        objects or test doubles without a dict ``value``).
        """
        hitl_request = getattr(interrupt, "value", None)
        if isinstance(hitl_request, dict) and isinstance(hitl_request.get("action_requests"), list):
            return hitl_request["action_requests"]
        return [{"name": tc.get("name"), "args": tc.get("args", {})} for tc in getattr(last_ai, "tool_calls", []) or []]

    async def pending_gate_names(self, thread_id: str) -> list[str] | None:
        """The gate names the HITL middleware expects decisions for.

        Reads ONLY the checkpoint interrupt state (action_requests of the
        first interrupt): root gates and subagent gates propagated through
        ``task`` both appear there — the middleware's positional resume
        contract consumes exactly these requests.
        """
        try:
            state = await self._aget_state(self._build_config(thread_id))
        except Exception:
            logger.warning(LogMessage.AGENT_PENDING_GATES_STATE_UNREADABLE, thread_id)
            return None
        interrupts = getattr(state, "interrupts", None) or ()
        if not interrupts:
            return []
        values = getattr(state, "values", None) or {}
        messages = values.get("messages", []) or []
        last_ai = self._last_ai_message(messages)
        if last_ai is None:
            return None
        action_requests = self._interrupt_action_requests(interrupts[0], last_ai)
        return [str(request.get("name") or "") for request in action_requests]

    def _resume_pairs(
        self,
        action_requests: list[dict],
        last_ai,
        decisions: list[HitlDecision],
        thread_id: str,
    ) -> tuple[list[tuple[str, dict]], Any]:
        """Pair the pending gates with the ids the resume validates against.

        Root-level gates pair with the root state's last AIMessage (the gated
        tool_calls are its own). A subagent's gate raises through the ``task``
        tool: its gated tool_calls live in the paused subgraph state,
        unreachable from the root snapshot, so the decisions pair with the
        action_requests in order instead.

        Returns:
            Tuple ``(pairs, names_ai)`` — the pairs, and the AIMessage whose
            tool_calls resolve tool names (``None`` for a subagent gate).
        """
        try:
            return self._pair_action_requests(last_ai, action_requests), last_ai
        except AgentError:
            return self._pair_decisions_with_requests(action_requests, decisions, thread_id), None

    async def _build_resume_trace_fallback(
        self,
        thread_id: str,
        turn_id: str,
        config: RunnableConfig,
        leading_events: list[ClassifiedEvent],
        resume_decided_ids: set[str],
    ) -> tuple[Message, list[TraceEvent]]:
        """Build the resume trace when ``astream`` is not an async iterable.

        Used when a non-streaming backend or an unconfigured test double makes
        ``_collect_trace`` unusable. Emits the leading HITL_DECISION events
        then a trailing AI_MESSAGE built from the final ``aget_state``.
        """
        trace: list[TraceEvent] = []
        seq = 0
        for ev_type, ev_name, ev_content, ev_meta in leading_events:
            trace.append(self._make_trace_event(thread_id, turn_id, seq, ev_type, None, ev_name, ev_content, ev_meta))
            seq += 1
        post_state = await self._aget_state(config)
        post_values = getattr(post_state, "values", None) or {}
        result = {
            "messages": post_values.get("messages", []),
            "structured_response": post_values.get("structured_response"),
        }
        final_message = await self._build_response(result, config, None, resume_decided_ids)
        trace.append(
            self._make_trace_event(
                thread_id, turn_id, seq, TraceEventType.AI_MESSAGE, None, None, final_message.model_dump_json(), None
            )
        )
        return final_message, trace

    @staticmethod
    def _effective_ban(
        banned_tools: frozenset[str], pairs: list[tuple[str, dict]], decisions: list[HitlDecision]
    ) -> set[str]:
        """The caller's ban plus this resume's decisions, resolved by tool_call_id.

        ``pairs`` is graph-ordered while ``decisions`` is client-ordered, so
        the decisions are matched by ``tool_call_id`` exactly like the rest of
        the resume validation. A reject extends the ban; an explicit approve
        un-bans (the owner changed their mind about a previously rejected
        operation, e.g. in a mixed park).
        """
        ban = set(banned_tools)
        by_id = {decision.tool_call_id: decision for decision in decisions}
        for tc_id, action_request in pairs:
            decision = by_id.get(tc_id)
            name = action_request.get("name")
            if decision is None or not name:
                continue
            if decision.action == "reject":
                ban.add(name)
            else:
                ban.discard(name)
        return ban

    async def _stream_resume_round(
        self,
        thread_id: str,
        config: RunnableConfig,
        turn_id: str,
        round_input: Any,
        round_leading: list[ClassifiedEvent],
        round_ids: set[str] | None,
        trace: list[TraceEvent],
    ) -> Message | None:
        """Stream ONE resume round, appending its events to ``trace``.

        Returns the round's final Message (from its trailing AI_MESSAGE event,
        or the ainvoke fallback when none was emitted). Returns ``None`` when
        ``astream`` is not an async iterable (non-streaming backend or test
        double) — the caller decides the fallback.
        """
        streamed: Message | None = None
        try:
            async for event in self._collect_trace(thread_id, config, turn_id, round_input, round_leading, round_ids):
                trace.append(event)
                if event.type == TraceEventType.AI_MESSAGE:
                    streamed = Message.from_trace_event(event)
        except TypeError:
            return None
        if streamed is None:
            # Fallback: no AI_MESSAGE emitted; build the response from ainvoke.
            result = await asyncio.wait_for(
                self._graph.ainvoke(round_input, config=config),
                timeout=self._invoke_timeout,
            )
            streamed = await self._build_response(result, config, None, round_ids)
        return streamed

    def _parked_gates(self, state) -> tuple[list[dict], set[str]] | None:
        """The pending interrupt's action requests and their tool names.

        Args:
            state: The graph state snapshot of the resumed thread.

        Returns:
            ``(action_requests, names)``, or ``None`` when nothing is parked
            (no interrupt, no readable last AIMessage, or no named gates).
        """
        interrupts = getattr(state, "interrupts", None) or ()
        if not interrupts:
            return None
        values = getattr(state, "values", None) or {}
        last_ai = self._last_ai_message(values.get("messages", []) or [])
        if last_ai is None:
            return None
        action_requests = self._interrupt_action_requests(interrupts[0], last_ai)
        names = {str(name) for name in (ar.get("name") for ar in action_requests) if name}
        if not names:
            return None
        return action_requests, names

    async def _banned_retry_round(
        self, thread_id: str, config: RunnableConfig, ban: set[str], round_number: int
    ) -> tuple[Any, list[ClassifiedEvent]] | None:
        """Detect a parked retry of a banned tool and build its auto-reject round.

        Returns:
            ``(graph_input, leading_events)`` for the auto-reject round, or
            ``None`` when the parked gate must surface to the owner instead
            (nothing parked, or a NEW tool among the gates).

        Args:
            thread_id: Conversation thread identifier (logging).
            config: LangGraph runnable config of the resumed thread.
            ban: Tool names the owner rejected in this turn chain.
            round_number: The upcoming auto-reject round (drives the
                escalation message and the termination cap).

        Raises:
            AgentError: When the agent re-attempted a banned operation more
                than :data:`HITL_MAX_AUTO_REJECTS` times — the run terminates
                with an explicit error naming the looping tools instead of
                looping forever.
        """
        state = await self._aget_state(config)
        parked = self._parked_gates(state)
        if parked is None:
            return None
        action_requests, names = parked
        if not names.issubset(ban):
            return None  # a NEW gate: surface it to the owner
        if round_number > HITL_MAX_AUTO_REJECTS:
            raise AgentError(
                ErrorMessage.AGENT_HITL_REJECT_LOOP.format(
                    tools=", ".join(sorted(names)),
                    auto_rejects=round_number - 1,
                )
            )
        template = _AUTO_REJECT_MESSAGE if round_number < HITL_MAX_AUTO_REJECTS else _AUTO_REJECT_FINAL_MESSAGE
        logger.info(LogMessage.HITL_AUTO_REJECT, thread_id, round_number, ", ".join(sorted(names)))
        # One positional reject per pending action request (parallel calls may
        # share a tool name).
        graph_input: Any = Command(
            resume={
                "decisions": [
                    {"type": "reject", "message": template.format(name=ar.get("name"))} for ar in action_requests
                ]
            }
        )
        leading_events: list[ClassifiedEvent] = [
            (
                TraceEventType.HITL_DECISION,
                "reject",
                template.format(name=name),
                {"tool_call_id": None, "edits": None, "tool_name": name, "auto": True, "round": round_number},
            )
            for name in sorted(names)
        ]
        return graph_input, leading_events

    @staticmethod
    def _attach_partial_trace(error: AgentError, trace: list[TraceEvent]) -> None:
        """Attach the partial trace to a failed resume's error.

        The partial trace (owner decisions + automatic rejections) outlives
        the failure: the use case persists it so the audit trail and the
        cross-resume ban derivation keep their source.
        """
        if trace:
            error.partial_trace = trace  # type: ignore[attr-defined]

    async def _recover_unstreamable_round(
        self,
        thread_id: str,
        turn_id: str,
        config: RunnableConfig,
        leading_events: list[ClassifiedEvent],
        resume_decided_ids: set[str],
        auto_rounds: int,
        trace: list[TraceEvent],
    ) -> Message:
        """Recover the FIRST round when the graph cannot stream.

        A non-streaming backend or test double only ever affects the first
        round (real graphs always stream). A reject-finality auto round that
        cannot stream fails LOUD instead of silently re-parking the thread on
        the banned gate — the exact bug the finality guard exists for.

        Args:
            thread_id: Conversation thread identifier.
            turn_id: Identifier grouping all events of this turn.
            config: LangGraph runnable config of the resumed thread.
            leading_events: The first round's leading events.
            resume_decided_ids: The first round's decided tool_call ids.
            auto_rounds: Auto-reject rounds completed so far.
            trace: The accumulated trace (the fallback events are appended).

        Raises:
            AgentError: On an unstreamable auto-reject round.
        """
        if auto_rounds > 0:
            raise AgentError(
                ErrorMessage.AGENT_HITL_RESUME_ERROR.format(
                    error="a reject-finality auto-reject round could not stream"
                )
            )
        final_message, fallback_trace = await self._build_resume_trace_fallback(
            thread_id, turn_id, config, leading_events, resume_decided_ids
        )
        trace.extend(fallback_trace)
        return final_message

    async def resume_hitl(
        self,
        thread_id: str,
        decisions: list[HitlDecision],
        turn_id: str,
        banned_tools: frozenset[str] = frozenset(),
    ) -> tuple[Message, list[TraceEvent]]:
        """Resume a paused HITL turn with the human decisions.

        Reads the pending interrupt state, validates the decisions against the
        interrupted tool calls (positional order), builds a
        ``Command(resume={"decisions": ...})``, streams the resume to collect the
        trace, then returns the final Message + the full trace.

        Reject finality: when a resumed run parks again on a gate whose tool
        was already rejected — by this resume's decisions or by
        ``banned_tools`` (tools the owner rejected earlier in this turn
        chain) — the retry is AUTO-REJECTED (the owner is never asked to
        decide the same operation twice in one turn). After
        :data:`HITL_MAX_AUTO_REJECTS` automatic rejections a further
        re-attempt terminates the run with an explicit error. A park on a
        NEW tool still surfaces normally.

        Args:
            thread_id: Conversation thread identifier.
            decisions: One :class:`HitlDecision` per interrupted tool call.
            turn_id: Identifier grouping all events of this turn.
            banned_tools: Tool names the owner rejected earlier in this
                turn chain (see
                :func:`~src.domain.services.chat.hitl_ban`).

        Returns:
            Tuple ``(final_message, trace_events)``.

        Raises:
            AgentError: When there is no pending interrupt, an unknown
                tool_call_id is referenced, decisions are missing, on graph
                failure, or when the agent keeps re-attempting a rejected
                operation past the automatic-rejection cap.
        """
        config = self._build_config(thread_id)
        logger.info(LogMessage.HITL_RESUME, thread_id, len(decisions))
        trace: list[TraceEvent] = []
        try:
            start = time.monotonic()
            graph_input, leading_events, resume_decided_ids, pairs = await self._prepare_resume_input(
                thread_id, decisions
            )
            ban = self._effective_ban(banned_tools, pairs, decisions)

            final_message: Message | None = None
            auto_rounds = 0
            round_input: Any = graph_input
            round_leading: list[ClassifiedEvent] = leading_events
            round_ids: set[str] | None = resume_decided_ids
            while True:
                streamed = await self._stream_resume_round(
                    thread_id, config, turn_id, round_input, round_leading, round_ids, trace
                )
                if streamed is None:
                    # Non-streaming backend / test double: the first round
                    # falls back to ainvoke; a reject-finality auto round
                    # fails LOUD instead of silently re-parking the thread
                    # on the banned gate (the exact bug this guard fixes).
                    final_message = await self._recover_unstreamable_round(
                        thread_id, turn_id, config, leading_events, resume_decided_ids, auto_rounds, trace
                    )
                    break
                final_message = streamed
                if final_message.status != MessageStatus.AWAITING_HITL:
                    break

                # Reject finality guard — see the docstring.
                auto = await self._banned_retry_round(thread_id, config, ban, auto_rounds + 1)
                if auto is None:
                    break
                auto_rounds += 1
                round_input, round_leading = auto
                # Positional auto-decisions carry no client ids; a None set
                # keeps the parked-status derivation conservative (any new
                # interrupt re-enters the guard).
                round_ids = None
            elapsed = time.monotonic() - start
            if final_message is None:
                raise AgentError(ErrorMessage.AGENT_HITL_RESUME_ERROR.format(error="no final message produced"))
            logger.info(LogMessage.HITL_RESUME_COMPLETE, thread_id, elapsed, final_message.status)
            return final_message, trace
        except AgentError as e:
            self._attach_partial_trace(e, trace)
            raise
        except Exception as e:
            logger.exception(LogMessage.HITL_RESUME_ERROR_LOG)
            error = AgentError(ErrorMessage.AGENT_HITL_RESUME_ERROR.format(error=e))
            self._attach_partial_trace(error, trace)
            raise error from e
