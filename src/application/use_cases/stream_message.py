"""StreamMessageUseCase — stream all TraceEvents of a turn and persist each one.

The use case depends on TraceEventRepository + the runner API
``stream(thread_id, message, turn_id) -> AsyncIterator[TraceEvent]`` and
persists each event before yielding it. When a prepared attachment turn is
supplied, the runner receives the multimodal content blocks (REQ-018) and the
temporary documents are cleaned up in the generator's ``finally`` — the whole
execution (thread lookup, runner build, streaming loop) sits inside the
``try``, so ANY failure after preparation cleans the already-uploaded
documents through ``prepared.agent_name`` exactly like the invoke path
(REQ-041/042/045, C1 no-orphan). It covers normal completion AND cancellation
(EC-013), skipped when the last AI message ended in ``AWAITING_HITL``
(REQ-043), and never masks a response already produced (REQ-046).
"""

import logging
import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from src.application.use_cases._attachment_cleanup import (
    resolve_cleanup_agent,
    run_temporary_document_cleanup,
    turn_ended_awaiting_hitl,
)
from src.domain.entities.human_turn import HumanTurnContent
from src.domain.entities.message import Message
from src.domain.entities.prepared_chat_turn import PreparedChatTurn
from src.domain.entities.trace_event import TraceEvent, TraceEventType
from src.domain.errors.attachment import AttachmentValidationError
from src.domain.errors.messages import ErrorMessage
from src.domain.errors.storage import StorageError
from src.domain.logging.messages import LogMessage
from src.domain.ports.agent_registry import AgentRegistry
from src.domain.ports.temporary_document_cleaner import TemporaryDocumentCleaner
from src.domain.ports.thread_repository import ThreadRepository
from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.ports.trace_event_repository import TraceEventRepository
from src.domain.services.trace.slimming import THINKING_CAP_CHARS

if TYPE_CHECKING:
    from src.application.services.chat_attachments_service import ChatAttachmentsService

logger = logging.getLogger(__name__)


class StreamMessageUseCase:
    """Stream all TraceEvents of a turn and persist each one.

    Each event emitted by the runner is persisted via ``trace_repo.add`` before
    being yielded, so the trace is durably stored even if the client disconnects
    mid-stream.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        threads: ThreadRepository,
        trace_repo: TraceEventRepository,
        attachments: "ChatAttachmentsService | None" = None,
        cleaner: TemporaryDocumentCleaner | None = None,
        tool_calls: ToolCallRepository | None = None,
    ) -> None:
        self._registry = registry
        self._threads = threads
        self._trace_repo = trace_repo
        self._attachments = attachments
        self._cleaner = cleaner
        self._tool_calls = tool_calls

    async def execute(
        self,
        thread_id: str,
        message: str,
        prepared: PreparedChatTurn | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncGenerator[TraceEvent, None]:
        """Execute the use case.

        Args:
            thread_id: Conversation thread identifier.
            message: Human message text (legacy string turn).
            prepared: Prepared attachments for this turn (``None`` keeps the
                exact legacy string flow — REQ-003/REQ-017). When set, the
                runner receives the multimodal content blocks (REQ-018) and the
                HUMAN_MESSAGE event carries the attachment metadata (REQ-020).
            reasoning_effort: Optional thinking level for THIS turn
                (``low``/``medium``/``high``; ``None``/absent = thinking off)
                — threaded to the runner's LLM call payload.

        Yields:
            Each :class:`TraceEvent` emitted by the runner (HUMAN_MESSAGE,
            intermediates, then AI_MESSAGE), in turn order.

        Raises:
            ThreadNotFoundError: If the thread does not exist.
            AgentError: On runner failure.
            AttachmentValidationError: When attachments ride along but the
                attachment service is not wired.
            StorageError: If persisting an event fails.
        """
        if self._attachments is None and prepared is not None:
            raise AttachmentValidationError(ErrorMessage.ATTACHMENT_UNAVAILABLE)
        turn_id = str(uuid.uuid4())
        chunk_count = 0
        last_ai_event = None
        thread = None
        runner = None
        streamed: list[TraceEvent] = []
        # SSE thinking aggregation: every fragment is YIELDED (the chat UI
        # renders reasoning live) but only ONE event per block is PERSISTED —
        # the fragment-per-row stream was the trace-storage twin of the
        # 153 MB incident (this is the production UI path).
        thinking_block: TraceEvent | None = None

        def _merge_thinking(event: TraceEvent) -> None:
            nonlocal thinking_block
            if thinking_block is None:
                thinking_block = event
                return
            joined = (thinking_block.content or "") + (event.content or "")
            thinking_block = thinking_block.model_copy(
                update={"content": joined[:THINKING_CAP_CHARS]},
            )

        try:
            thread = await self._threads.get(thread_id)
            runner = await self._registry.get_runner(thread.agent_name, reasoning_effort=reasoning_effort)
            logger.info(LogMessage.CHAT_STREAM_STARTED, thread_id, thread.agent_name)
            turn_input = message if prepared is None else HumanTurnContent.from_prepared(prepared)
            async for event in runner.stream(thread_id, turn_input, turn_id):
                if event.type == TraceEventType.THINKING:
                    _merge_thinking(event)
                    chunk_count += 1
                    streamed.append(event)
                    yield event
                    continue
                try:
                    if thinking_block is not None:
                        await self._trace_repo.add(thread_id, thinking_block)
                        thinking_block = None
                    await self._trace_repo.add(thread_id, event)
                except Exception as exc:
                    logger.exception(LogMessage.CHAT_STREAM_PERSIST_FAILED, thread_id, thread.agent_name)
                    raise StorageError(ErrorMessage.STORAGE_FAILED_PERSIST_STREAM.format(error=exc)) from exc
                if event.type == TraceEventType.AI_MESSAGE:
                    last_ai_event = event
                chunk_count += 1
                streamed.append(event)
                yield event
            # Drain any trailing thinking block (stream ended mid-reasoning).
            if thinking_block is not None:
                try:
                    await self._trace_repo.add(thread_id, thinking_block)
                    thinking_block = None
                except Exception as exc:
                    logger.exception(LogMessage.CHAT_STREAM_PERSIST_FAILED, thread_id, thread.agent_name)
                    raise StorageError(ErrorMessage.STORAGE_FAILED_PERSIST_STREAM.format(error=exc)) from exc
        except Exception:
            logger.exception(
                LogMessage.CHAT_STREAM_ERROR_UC, thread_id, resolve_cleanup_agent(prepared, thread), chunk_count
            )
            raise
        finally:
            await self._project_stream_lifecycle(thread_id, runner, last_ai_event, streamed)
            # C1 no-orphan guarantee, stream twin (REQ-041/042/043/045): the
            # thread lookup and runner build happen INSIDE the try, so a turn
            # that already carries a prepared document is cleaned up on ANY
            # failure — including before the runner exists — using
            # ``prepared.agent_name`` exactly like the invoke path. The
            # generator ``finally`` also fires on client cancellation (EC-013).
            # Skipped only when the turn ended in AWAITING_HITL; never masks a
            # response already produced (REQ-046).
            awaiting = _stream_awaiting_hitl(last_ai_event)
            agent = resolve_cleanup_agent(prepared, thread)
            await run_temporary_document_cleanup(self._cleaner, agent, thread_id, prepared, awaiting_hitl=awaiting)

    async def _project_stream_lifecycle(
        self, thread_id: str, runner, last_ai_event, streamed: list[TraceEvent]
    ) -> None:
        """Project the streamed trace onto the tool_calls rows (feat-hitl-tool-calls).

        The SSE twin of SendMessageUseCase._persist_tool_call_lifecycle: results
        always upsert; parked gates persist when the streamed AI_MESSAGE ended
        AWAITING_HITL, aligned to the interrupt's action_requests (the runner
        is still alive in the `finally`). Best effort: a projection failure
        never breaks the response the client already received.
        """
        if self._tool_calls is None or not streamed:
            return
        from src.domain.services.chat.tool_call_projection import (
            align_pending_gates,
            derive_pending_gates,
            derive_tool_results,
        )

        try:
            results = derive_tool_results(streamed)
            if results:
                await self._tool_calls.upsert_results(thread_id, results)
            awaiting = last_ai_event is not None and _stream_awaiting_hitl(last_ai_event)
            if awaiting:
                gates = derive_pending_gates(streamed)
                gate_names = await runner.pending_gate_names(thread_id) if runner is not None else None
                gates = align_pending_gates(gates, gate_names)
                if gates:
                    await self._tool_calls.sync_pending(thread_id, gates)
        except Exception:  # noqa: BLE001 — projection is best effort
            logger.exception(LogMessage.CHAT_STREAM_LIFECYCLE_PROJECT_FAILED, thread_id)


def _stream_awaiting_hitl(last_ai_event) -> bool:  # noqa: ANN401 (TraceEvent | None)
    """Return True when the stream's last AI_MESSAGE awaits HITL (REQ-043)."""
    if last_ai_event is None or last_ai_event.type != TraceEventType.AI_MESSAGE:
        return False
    try:
        message = Message.model_validate_json(str(last_ai_event.content or "{}"))
    except Exception:  # noqa: BLE001 — malformed payloads are treated as terminal
        return False
    return turn_ended_awaiting_hitl(message.status)
