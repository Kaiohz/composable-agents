"""SendMessageUseCase — send a message or HITL decisions to the agent.

The use case depends on TraceEventRepository + the runner API
``invoke(thread_id, message, turn_id) -> (Message, list[TraceEvent])`` and the
unified HITL resume method
``resume_hitl(thread_id, decisions, turn_id, banned_tools=...) ->
(Message, list[TraceEvent])``.
The full trace is persisted in a single batch via ``trace_repo.add_batch`` for
both the human-message and the HITL resume paths.

The HITL nature is derived from the HITL FIELDS only (``decisions`` /
``tool_call_id``): a message-less turn with prepared attachments is a legal
human turn (REQ-004, EDG-001/EDG-002) and must reach the runner. The whole
execution is wrapped in a ``finally`` so the temporary documents of an
already-prepared turn are cleaned up on ANY failure (runner build, guards,
graph error) — never orphaned, never masking the response/error (REQ-041/042/
045/046). Attachment preparation rides along through the optional ``prepared``
parameter (see :class:`ChatAttachmentsService`); the cleanup is delegated to
the :class:`TemporaryDocumentCleaner` port so the MCP plumbing stays behind
the boundary.
"""

import logging
import time
import uuid
from typing import TYPE_CHECKING, Any

from src.application.use_cases._attachment_cleanup import (
    resolve_cleanup_agent,
    run_temporary_document_cleanup,
)
from src.domain.entities.hitl_decision import HitlDecision
from src.domain.entities.human_turn import HumanTurnContent
from src.domain.entities.message import Message, MessageStatus
from src.domain.entities.prepared_chat_turn import PreparedChatTurn
from src.domain.errors.agent import AgentError
from src.domain.errors.attachment import AttachmentValidationError
from src.domain.errors.hitl import (
    HitlCoverageError,
    HitlGateNotPendingError,
    InvalidHitlActionError,
    PendingGatesNotFoundError,
)
from src.domain.errors.messages import ErrorMessage
from src.domain.logging.messages import LogMessage
from src.domain.ports.agent_registry import AgentRegistry
from src.domain.ports.temporary_document_cleaner import TemporaryDocumentCleaner
from src.domain.ports.thread_repository import ThreadRepository
from src.domain.ports.tool_call_repository import ToolCallRepository
from src.domain.ports.trace_event_repository import TraceEventRepository
from src.domain.services.chat.hitl_ban import banned_tools_since_last_human_message
from src.domain.services.chat.hitl_coverage import uncovered_gate_ids, unmatched_gate_ids
from src.domain.services.chat.tool_call_projection import (
    align_pending_gates,
    derive_pending_gates,
    derive_tool_results,
)
from src.domain.services.trace.slimming import slim_trace_events

if TYPE_CHECKING:
    from src.application.services.chat_attachments_service import ChatAttachmentsService

logger = logging.getLogger(__name__)


def _as_prepared(refs: list) -> PreparedChatTurn | None:  # noqa: ANN401 (TemporaryDocumentRef list)
    """Wrap temp refs in a minimal PreparedChatTurn for the cleanup helper."""
    if not refs:
        return None

    return PreparedChatTurn(temporary_documents=refs)  # type: ignore[arg-type]


def _is_hitl_request(decisions: list[HitlDecision] | None, tool_call_id: str | None) -> bool:
    """Return True when the request carries HITL fields (C1: never message-based)."""
    return decisions is not None or tool_call_id is not None


def _validate_turn_request(
    is_hitl: bool,
    message: str | None,
    action: str | None,
    decisions: list[HitlDecision] | None,
    prepared: PreparedChatTurn | None,
) -> None:
    """Enforce the message/HITL/attachments contract (REQ-004/REQ-005).

    Raises:
        InvalidHitlActionError: On an unsupported legacy HITL action, or when
            the request carries neither a message, HITL fields nor attachments.
    """
    if is_hitl and decisions is None and action not in {"approve", "reject", "edit"}:
        raise InvalidHitlActionError(ErrorMessage.INVALID_HITL_ACTION.format(action=action))
    if is_hitl and decisions is not None and not decisions:
        # The request layer rejects the empty list (REQ chat contract); this
        # guard extends the same rule to every caller (MCP tools included).
        raise InvalidHitlActionError(ErrorMessage.INVALID_HITL_ACTION.format(action="empty-decisions"))
    if not is_hitl and not message and prepared is None:
        # Legacy contract preserved: a turn must carry a message, HITL fields
        # or prepared attachments.
        raise InvalidHitlActionError(ErrorMessage.INVALID_HITL_ACTION.format(action=action))


class SendMessageUseCase:
    """Send a human message or HITL decisions to the agent and return the response.

    For a human message: generates a fresh ``turn_id``, invokes the runner,
    persists the full trace in a batch, and returns the final AI Message.
    When prepared attachments ride along (``prepared``), the runner receives a
    content-block turn (REQ-018) and the temporary documents are deleted after
    the terminal response — skipped when the turn ends in ``AWAITING_HITL``
    (REQ-043), attempted in a ``finally`` even on graph error (REQ-042).

    For HITL decisions (approve/reject/edit, single or multiple): generates a
    fresh ``turn_id``, calls ``runner.resume_hitl`` with the decisions list,
    persists the returned trace in a batch, and returns the final AI Message.
    When the resumed flow reaches a terminal response, the temporary documents
    of the ORIGINAL turn (traced on the thread) are cleaned up (REQ-044).
    The legacy single-decision shape (``action`` + ``tool_call_id`` +
    optional ``reason``/``edits``) is converted into a one-element decisions
    list for backward compatibility.

    Tool-call lifecycle (feat-hitl-tool-calls): the trace batch is projected
    onto the ``tool_calls``/``hitl_decisions`` rows — pending gates are
    persisted when a turn parks, decisions are settled and executed calls
    carry their result. Pre-park validation against the pending rows makes
    the resume contract explicit (one decision per pending gate id).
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
        *,
        message: str | None = None,
        action: str | None = None,
        tool_call_id: str | None = None,
        reason: str | None = None,
        edits: dict[str, Any] | None = None,
        decisions: list[HitlDecision] | None = None,
        prepared: PreparedChatTurn | None = None,
        reasoning_effort: str | None = None,
        source: str = "chat",
    ) -> Message:
        """Dispatch the turn and guarantee the document cleanup (C1 no-orphan).

        Raises:
            InvalidHitlActionError: If ``action`` is not a supported HITL action.
            AttachmentValidationError: When attachments ride along but the
                attachment service is not wired.
            AgentError: On runner failure.
            ThreadNotFoundError: If the thread does not exist.
        """
        is_hitl = _is_hitl_request(decisions, tool_call_id)
        _validate_turn_request(is_hitl, message, action, decisions, prepared)

        final_message: Message | None = None
        thread = None
        try:
            thread = await self._threads.get(thread_id)
            runner = await self._registry.get_runner(thread.agent_name, reasoning_effort=reasoning_effort)

            if not is_hitl:
                final_message = await self._run_human_turn(thread_id, thread, runner, message, prepared)
            else:
                final_message = await self._run_hitl_turn(
                    thread_id, thread, runner, action, tool_call_id, reason, edits, decisions, source
                )
            return final_message
        finally:
            # C1 no-orphan guarantee (REQ-041/042/045): every failure path and
            # the graph path itself fall through here — documents are never
            # stranded, never masking the response (REQ-046).
            await self._cleanup_turn_documents(thread_id, thread, prepared, final_message, is_hitl=is_hitl)

    async def _run_human_turn(
        self, thread_id: str, thread, runner, message: str | None, prepared: PreparedChatTurn | None
    ) -> Message:
        """Run a human turn (message and/or attachments) and return the AI Message.

        ``message`` may legitimately be empty when the attachments carry the
        turn (REQ-004 / EDG-001/EDG-002).
        """
        logger.info(LogMessage.CHAT_SENDING_HUMAN, thread_id, thread.agent_name)
        turn_id = str(uuid.uuid4())
        start = time.monotonic()
        if self._attachments is None and prepared is not None:
            raise AttachmentValidationError(ErrorMessage.ATTACHMENT_UNAVAILABLE)
        turn_input = HumanTurnContent.from_prepared(prepared) if prepared is not None else str(message)
        final_message, trace = await runner.invoke(thread_id, turn_input, turn_id)
        await self._trace_repo.add_batch(thread_id, trace)
        await self._persist_tool_call_lifecycle(thread_id, final_message, trace, runner)
        elapsed = time.monotonic() - start
        logger.info(
            LogMessage.CHAT_INVOKE_COMPLETE,
            thread_id,
            thread.agent_name,
            elapsed,
            final_message.status,
            len(final_message.content or ""),
        )
        return final_message

    async def _run_hitl_turn(
        self,
        thread_id: str,
        thread,
        runner,
        action: str | None,
        tool_call_id: str | None,
        reason: str | None,
        edits: dict[str, Any] | None,
        decisions: list[HitlDecision] | None,
        source: str = "chat",
    ) -> Message:
        """Resume a HITL turn with the decisions and return the AI Message.

        Reject finality: the tools the owner rejected earlier in this turn
        chain (derived from the thread's trace events — see
        :func:`banned_tools_since_last_human_message`) are passed to the
        runner so retries are auto-rejected instead of re-parking the
        thread on the same operation.

        Contract validation (feat-hitl-tool-calls): when the thread carries
        pending gate rows, the decisions must cover every pending tool call
        id (422 with the explicit pending list otherwise) and reference only
        still-pending ids (409 on a concurrent second resume).
        """
        if decisions is None:
            decisions = [HitlDecision(tool_call_id=tool_call_id, action=action, reason=reason, edits=edits)]  # type: ignore[arg-type]

        # Resolve the pending-gate contract; the result drives the settle.
        # None (legacy park / repo hiccup / unwired repo) skips the settle —
        # the runner keeps its own interrupt pairing.
        settle_gates = await self._resolve_pending_gates(thread_id, decisions)
        # Settle the owner's decisions BEFORE the resumed turn (rows + audit):
        # the claim runs while the rows are still pending, so a concurrent
        # resume loses it (409) and the audit row survives whatever the turn
        # does afterwards — deciding after the resume raced the projection
        # writes the turn itself fires (prod audit gap, thread 0ee0561a).
        if settle_gates is not None:
            await self._tool_calls.decide(thread_id, decisions, source=source)  # type: ignore[union-attr]
        logger.info(LogMessage.CHAT_HITL_RECEIVED, thread_id, thread.agent_name, "decisions", len(decisions))
        turn_id = str(uuid.uuid4())
        start = time.monotonic()
        banned_tools = await self._banned_tools(thread_id)
        try:
            final_message, trace = await runner.resume_hitl(thread_id, decisions, turn_id, banned_tools=banned_tools)
        except AgentError as error:
            # A failed resume still produced trace events (the owner's decision
            # and any automatic rejections) — persist them so the audit trail
            # and the cross-resume ban derivation keep their source. Best
            # effort: a persist failure never masks the original error.
            partial_trace = getattr(error, "partial_trace", None)
            if partial_trace:
                slimmed = slim_trace_events(partial_trace)
                await self._persist_partial_trace(thread_id, slimmed)
                await self._persist_tool_call_lifecycle(thread_id, None, slimmed, runner)
            raise
        await self._trace_repo.add_batch(thread_id, trace)
        # Complete the rows of executed calls and mark any new pending gates
        # (the owner's rows were already settled before the resume).
        await self._persist_tool_call_lifecycle(thread_id, final_message, trace, runner)
        elapsed = time.monotonic() - start
        logger.info(LogMessage.CHAT_HITL_COMPLETE, thread_id, thread.agent_name, elapsed, final_message.status)
        return final_message

    async def _resolve_pending_gates(self, thread_id: str, decisions: list[HitlDecision]) -> list | None:
        """Enforce the pending-gate contract; return the gates to settle.

        Returns the pending rows the decisions must claim (contract-governed
        threads), or ``None`` when the settle must be SKIPPED: the repo is not
        wired, a repo failure made validation best-effort, or the park predates
        the projection (legacy parks — the runner keeps its own interrupt-state
        pairing, a failed backfill must not deadlock the owner).

        The caller settles with this result BEFORE invoking the runner: the
        claim runs while the rows are still pending and the audit rows survive
        whatever the turn does afterwards.
        """
        if self._tool_calls is None:
            return None
        try:
            pending = await self._tool_calls.pending(thread_id)
        except Exception:
            # Best effort: a repo failure never blocks the owner's decision.
            logger.exception(LogMessage.CHAT_TOOL_CALL_VALIDATION_FAILED, thread_id)
            return None
        if not pending:
            # No PENDING rows: either every gate is already decided (rows
            # exist → a replay resume is a conflict) or the park predates
            # the projection (legacy checkpoint → None: no settle).
            if await self._tool_calls.has_any(thread_id):
                raise PendingGatesNotFoundError(ErrorMessage.HITL_GATES_NOT_PENDING.format(thread_id=thread_id))
            return None
        pending_ids = [gate.id for gate in pending]
        provided_ids = [decision.tool_call_id for decision in decisions]
        unknown = unmatched_gate_ids(pending_ids, provided_ids)
        if unknown:
            raise HitlGateNotPendingError(
                ErrorMessage.HITL_GATE_NOT_PENDING.format(thread_id=thread_id, tool_call_id=unknown[0])
            )
        missing = uncovered_gate_ids(pending_ids, provided_ids)
        if missing:
            raise HitlCoverageError(
                ErrorMessage.HITL_COVERAGE.format(
                    thread_id=thread_id,
                    pending_ids=", ".join(pending_ids),
                    provided_ids=", ".join(provided_ids),
                    missing_ids=", ".join(missing),
                )
            )
        return pending

    async def _persist_tool_call_lifecycle(self, thread_id: str, final_message, trace, runner) -> None:
        """Project the turn's trace onto the tool_calls + hitl_decisions rows.

        Pending gates: a TOOL_CALL of this trace with no TOOL_RESULT in it was
        interrupted by the park (subagent calls included, ``source`` tags
        intact), aligned to the middleware's action_requests so a non-gated
        wrapper never demands a decision. Results: TOOL_RESULT rows mark
        their call completed/failed. Results are persisted for terminal turns
        AND gates (the calls executed before the interrupt keep their result
        visible). Best effort: a projection failure never fails the turn.
        """
        if self._tool_calls is None:
            return
        try:
            results = derive_tool_results(trace)
            if results:
                await self._tool_calls.upsert_results(thread_id, results)
            if final_message is not None and final_message.status is MessageStatus.AWAITING_HITL:
                gates = derive_pending_gates(trace)
                gate_names = await runner.pending_gate_names(thread_id)
                gates = align_pending_gates(gates, gate_names)
                if gates:
                    await self._tool_calls.sync_pending(thread_id, gates)
                else:
                    # A park that projects NOTHING is legal (legacy checkpoint)
                    # but invisible — surface it so the drift is detectable
                    # (QA-2026-12-01: a stale instance parked silently gateless;
                    # the UI fallback masked it entirely).
                    logger.warning(LogMessage.CHAT_TOOL_CALL_PARK_UNPROJECTED, thread_id)
        except Exception:
            logger.exception(LogMessage.CHAT_TOOL_CALL_PROJECTION_FAILED, thread_id)

    async def _persist_partial_trace(self, thread_id: str, partial_trace: list) -> None:
        """Persist a failed resume's partial trace — best effort, never raises."""
        try:
            await self._trace_repo.add_batch(thread_id, partial_trace)
        except Exception:
            logger.exception(LogMessage.CHAT_HITL_PARTIAL_TRACE_PERSIST_FAILED, thread_id)

    async def _banned_tools(self, thread_id: str) -> frozenset[str]:
        """Tool names the owner rejected since the last human message.

        Reads only HUMAN_MESSAGE + HITL_DECISION events (a long-running
        thread accumulates tens of thousands of events — the full-thread
        scan is not an option per resume). Best-effort: a trace read failure
        degrades to an empty ban (the run behaves as before) rather than
        blocking the owner's decision.
        """
        try:
            events = await self._trace_repo.list_decision_events(thread_id)
        except Exception:
            logger.exception(LogMessage.CHAT_HITL_BAN_DERIVATION_FAILED, thread_id)
            return frozenset()
        return banned_tools_since_last_human_message(events)

    async def _cleanup_turn_documents(
        self,
        thread_id: str,
        thread,
        prepared: PreparedChatTurn | None,
        final_message: Message | None,
        *,
        is_hitl: bool,
    ) -> None:
        """Clean the turn's temporary documents — best-effort, never raises (REQ-046)."""
        if is_hitl:
            if thread is not None and final_message is not None:
                await self._cleanup_after_hitl_terminal(thread_id, thread.agent_name, final_message)
            # A FAILED resume leaves the turn pending (REQ-043): documents stay.
            return
        agent = resolve_cleanup_agent(prepared, thread)
        awaiting = final_message is not None and final_message.status == MessageStatus.AWAITING_HITL
        await run_temporary_document_cleanup(self._cleaner, agent, thread_id, prepared, awaiting_hitl=awaiting)

    async def _cleanup_after_hitl_terminal(
        self, thread_id: str, agent_name: str, final_message: Message | None
    ) -> None:
        """Delete the ORIGINAL turn's temp docs after a TERMINAL HITL resume (REQ-044)."""
        if self._cleaner is None or final_message is None or final_message.status == MessageStatus.AWAITING_HITL:
            # REQ-043: an awaiting turn keeps its documents alive.
            return
        try:
            events = await self._trace_repo.list_by_thread(thread_id)
        except Exception:
            logger.exception(LogMessage.CHAT_TEMP_CLEANUP_FAILED, "(trace scan)", thread_id, "list_by_thread failed")
            return
        refs = self._collect_pending_temporary_refs(events, thread_id)
        await run_temporary_document_cleanup(
            self._cleaner, agent_name, thread_id, _as_prepared(refs), awaiting_hitl=False
        )

    def _collect_pending_temporary_refs(self, events, thread_id: str):  # noqa: ANN001, ANN202
        """Re-derive the ORIGINAL turn's document refs from the trace events.

        chat_tmp Option 2: the relative object path carries NO user segment
        (the identity is the server-side agent scope), so the derivation
        needs ONLY the metadata id + filename — the trace owner is no longer
        a path segment. Only ``kind: document`` entries are derived — images
        live in the LangGraph Store (REQ-025) and are never deleted as temp
        docs.
        """
        from src.domain.entities.attachment import AttachmentKind, project_attachment_entries
        from src.domain.entities.prepared_chat_turn import TemporaryDocumentRef, temporary_object_path
        from src.domain.entities.trace_event import TraceEventType

        refs: dict[str, TemporaryDocumentRef] = {}
        for event in events:
            if event.type != TraceEventType.HUMAN_MESSAGE:
                continue
            for entry in project_attachment_entries((event.metadata or {}).get("attachments")):
                if entry.get("kind") != AttachmentKind.DOCUMENT.value:
                    continue
                try:
                    refs[entry["id"]] = TemporaryDocumentRef(
                        attachment_id=entry["id"],
                        filename=entry["filename"],
                        object_path=temporary_object_path(thread_id, entry["id"], entry["filename"]),
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning(LogMessage.CHAT_TEMP_CLEANUP_FAILED, "(derivation)", thread_id, exc)
        return list(refs.values())
