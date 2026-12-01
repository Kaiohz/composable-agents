"""Chat domain service — project the runtime tool-call state from a trace.

The parked turn's trace events ALREADY carry everything needed (spec
feat-hitl-tool-calls): TOOL_CALL events stream with the real tool_call id,
args and the subagent ``source`` tag; TOOL_RESULT events carry the result
content and match their call by ``metadata.tool_call_id``. Deriving the
pending gates / results from the trace keeps the projection independent of
langgraph state internals (checkpoint snapshots do not expose subgraph tool
calls — the root cause of the 2026-11-30 "mismatch" incident).
"""

import json

from src.domain.entities.tool_call import PendingGate, ToolCall, ToolCallStatus, ToolResultRef
from src.domain.entities.trace_event import TraceEvent, TraceEventType

# Light summaries only: the full payload stays in the trace row.
_RESULT_SUMMARY_CHARS = 500


def _is_interrupted(event: TraceEvent, trace_events: list[TraceEvent]) -> bool:
    """True when a TOOL_CALL event has NO TOOL_RESULT counterpart in the same
    trace — the call was interrupted by the park, not executed."""
    tool_call_id = (event.metadata or {}).get("tool_call_id") or ""
    if not tool_call_id:
        return False
    completed = any(
        other.type is TraceEventType.TOOL_RESULT and (other.metadata or {}).get("tool_call_id") == tool_call_id
        for other in trace_events
    )
    return not completed


def derive_pending_gates(trace_events: list[TraceEvent]) -> list[PendingGate]:
    """The interrupted tool calls of a parked turn, in announcement order.

    A TOOL_CALL event whose ``tool_call_id`` has NO TOOL_RESULT counterpart in
    the same trace (and no completion) was interrupted by the gate — that is
    exactly the set the owner must decide about. Call ids come straight from
    the streamed chunks, subagent calls included (their events carry the
    ``source`` tag). O(n): the completed ids are precomputed once.
    """
    completed_ids = {
        (r.metadata or {}).get("tool_call_id") for r in trace_events if r.type is TraceEventType.TOOL_RESULT
    } | {None}
    interrupted: list[PendingGate] = []
    for event in trace_events:
        if event.type is not TraceEventType.TOOL_CALL:
            continue
        tool_call_id = (event.metadata or {}).get("tool_call_id")
        if not tool_call_id or tool_call_id in completed_ids:
            continue
        try:
            args: dict | None = json.loads(event.content) if event.content else None
        except (TypeError, ValueError):
            args = None
        interrupted.append(
            PendingGate(
                id=tool_call_id,
                name=event.name or "unknown",
                args=args,
                turn_id=event.turn_id,
                source=event.source,
            )
        )
    return interrupted


def align_pending_gates(gates: list[PendingGate], gate_names: list[str] | None) -> list[PendingGate]:
    """Restrict/reorder the trace-derived gates to the middleware's contract.

    The interrupt's ``action_requests`` (root + propagated subagent gates, in
    the middleware's positional order) is authoritative; the trace rows carry
    the ids. A non-gated wrapper call (e.g. ``task`` when the parent does not
    gate it) streams without a result but is NOT a gate — it must NOT demand a
    decision. ``gate_names=None`` (unreadable state) keeps every candidate.

    Args:
        gates: The unresolved TOOL_CALL rows, in announcement order.
        gate_names: The action_requests names (None = unknown, keep all).
    """
    if gate_names is None:
        return gates
    remaining = list(gates)
    aligned: list[PendingGate] = []
    for name in gate_names:
        match = next((g for g in remaining if g.name == name), None)
        if match is None:
            # An announced gate whose announcement chunk was not classified
            # (rare); skip — the middleware pairing keeps its own contract.
            continue
        remaining.remove(match)
        aligned.append(match)
    return aligned


def derive_tool_results(trace_events: list[TraceEvent]) -> list[ToolResultRef]:
    """The TOOL_RESULT events of a turn as upsertable row outcomes.

    A TOOL_RESULT marks its call completed (or the failure reason as failed);
    the <= 500-char summary stays on the row, the full content is referenced
    by ``result_event_id``.
    """
    results: list[ToolResultRef] = []
    for event in trace_events:
        if event.type is not TraceEventType.TOOL_RESULT:
            continue
        tool_call_id = (event.metadata or {}).get("tool_call_id") or ""
        if not tool_call_id:
            continue
        content = event.content or ""
        failed = content.startswith(
            (
                '[{"type": "error"',
                '{"error',
            )
        )
        results.append(
            ToolResultRef(
                tool_call_id=tool_call_id,
                name=event.name,
                turn_id=event.turn_id,
                source=event.source,
                failed=failed,
                error=content if failed else None,
                result_summary=content[:_RESULT_SUMMARY_CHARS] or None,
                result_event_id=event.id,
            )
        )
    # One outcome per tool_call_id (last TOOL_RESULT wins).
    by_id: dict[str, ToolResultRef] = {r.tool_call_id: r for r in results}
    return list(by_id.values())


def decision_status(action: str) -> ToolCallStatus:
    """The row status a HITL decision outcome maps to."""
    mapping: dict[str, ToolCallStatus] = {
        "approve": ToolCallStatus.APPROVED,
        "reject": ToolCallStatus.REJECTED,
        "edit": ToolCallStatus.EDITED,
    }
    return mapping[action]


def derive_recorded_calls(trace_events: list[TraceEvent]) -> list[ToolCall]:
    """The recorded calls of a turn as row-like projections (trace fallback).

    Legacy turns predate the ``tool_calls`` table: the turn's TOOL_CALL
    events plus their TOOL_RESULT counterpart (``metadata.tool_call_id``
    match) rebuild the light rows exactly. Calls WITHOUT a counterpart are
    projected completed: in recorded history a missing result is the
    ungated wrapper call (``task``) or a legacy miss — the authoritative
    pending-gate surface is ``/hitl/pending``, never the drill-down.
    """
    results = {r.tool_call_id: r for r in derive_tool_results(trace_events)}
    calls: list[ToolCall] = []
    for event in trace_events:
        if event.type is not TraceEventType.TOOL_CALL:
            continue
        tool_call_id = (event.metadata or {}).get("tool_call_id") or event.id
        try:
            args: dict | None = json.loads(event.content) if event.content else None
        except (TypeError, ValueError):
            args = None
        outcome = results.get(tool_call_id)
        calls.append(
            ToolCall(
                id=tool_call_id,
                thread_id=event.thread_id,
                turn_id=event.turn_id,
                name=event.name or "unknown",
                args=args,
                status=ToolCallStatus.FAILED if outcome and outcome.failed else ToolCallStatus.COMPLETED,
                source=event.source,
                result_summary=outcome.result_summary if outcome else None,
                result_event_id=outcome.result_event_id if outcome else None,
                error=outcome.error if outcome else None,
                created_at=event.timestamp,
            )
        )
    return calls
