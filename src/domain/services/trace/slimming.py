"""Trace domain service — storage slimming for batch persistence.

A long reasoning run streams thousands of THINKING fragments (~3 words each)
and huge tool payloads. Persisting one row per fragment is the root cause of
the trace bloat (one prospection thread serialized 153 MB). These pure
transformations run ONCE, at batch persistence time:

* THINKING fragments of the same (turn, source) merge into ONE event,
  capped at 32 KB;
* TOOL_RESULT payloads are capped at 64 KB with a ``trace_truncated`` flag;
* everything else passes through unchanged.

The trace stays append-only and audit-complete (fragments merge, nothing is
dropped); readers get one event per reasoning block instead of thousands.

Read-side projections reuse the transformations:

* ``slim_history_events`` — the /history projection strips the TOOL_RESULT
  payloads ENTIRELY (the UI fetches results lazily through the
  /tool-calls/{id}?include_result endpoint) and caps thinking blocks to the
  display size;
* ``cap_message_payload_thinking`` — the message projection trims the
  embedded ``thinking`` field of legacy AI_MESSAGE rows.
"""

import json

from src.domain.entities.trace_event import TraceEvent, TraceEventType

THINKING_CAP_CHARS = 32_000
TOOL_RESULT_CAP_CHARS = 64_000
# The AI_MESSAGE payload embeds the turn's reasoning — heavier than this and
# the thread projection (GET /threads/{id}) bloats (153 MB incident driver).
THINKING_PAYLOAD_CAP = 64_000
# Read-side projection cap (GET /threads/{id} + threads list): the UI renders
# historical reasoning from the aggregated THINKING events, the message field
# is only a fallback — 4 KiB per message keeps 65-message threads < 1 MB.
MESSAGE_PROJECTED_THINKING_CHARS = 4_096
# /history thinking blocks: display-size cap (the collapsed ThinkingBlock).
HISTORY_THINKING_CAP_CHARS = 8_000
# /history merged content runs per (turn, source): the SubagentPanel renders
# the concatenated streamed answer — one merged envelope per run.
HISTORY_CONTENT_CAP_CHARS = 8_000


def slim_trace_events(events: list[TraceEvent]) -> list[TraceEvent]:
    """Aggregate thinking fragments and cap tool-result payloads.

    Args:
        events: The ordered trace events of a turn batch (persistence input).

    Returns:
        The slimmed list, preserving order, ids and non-thinking events.
    """
    slimmed: list[TraceEvent] = []
    # Merge keys carry the LAST emitted thinking event of each (turn, source)
    # group so the following fragment extends the current block (not a fresh
    # one): thinking chunks arrive interleaved with content/tool chunks and a
    # blank between groups means a NEW block.
    last_thinking: dict[tuple[str, str | None], int] = {}
    for event in events:
        if event.type is TraceEventType.THINKING:
            _merge_thinking(slimmed, last_thinking, event)
            continue
        if event.type is TraceEventType.TOOL_RESULT:
            slimmed.append(_cap_result(event))
            continue
        slimmed.append(event)
    return slimmed


def slim_history_events(events: list[TraceEvent]) -> list[TraceEvent]:
    """The /history projection: storage slimming + lazy tool results.

    TOOL_RESULT payloads are STRIPPED (content=None, flagged): the history
    must stay light — the UI fetches any result lazily through the
    /tool-calls/{id}?include_result endpoint, and the collapsed Tools(N)
    group reads the light rows. Thinking blocks are capped to the display
    size (the full reasoning stays on the aggregate events' trace rows).
    """
    slimmed: list[TraceEvent] = []
    last_thinking: dict[tuple[str, str | None], int] = {}
    last_content: dict[tuple[str, str | None], int] = {}
    for event in events:
        if event.type is TraceEventType.THINKING:
            _merge_thinking(slimmed, last_thinking, event, cap=HISTORY_THINKING_CAP_CHARS)
            continue
        if event.type in (TraceEventType.TOOL_CALL, TraceEventType.TOOL_RESULT):
            # The tool state lives in the tool_calls table: the grouped UI
            # reads the per-turn count + the rows (and results lazily) from
            # the /tool-calls endpoints — the 4 000+ envelopes of a long
            # orchestration thread are pure projection weight.
            continue
        if event.type is TraceEventType.CONTENT:
            if not (event.content or "").strip():
                continue
            _merge_thinking(slimmed, last_content, event, cap=HISTORY_CONTENT_CAP_CHARS)
            continue
        slimmed.append(event)
    return slimmed


def cap_message_payload_thinking(event: TraceEvent) -> TraceEvent:
    """Cap the embedded reasoning of a projected AI_MESSAGE event.

    Read-side guard for rows persisted BEFORE the write-side cap: the message
    payload's ``thinking`` field is trimmed to the payload cap so the thread
    projection stays light. Non-AI_MESSAGE events pass through untouched.
    """
    if event.type is not TraceEventType.AI_MESSAGE or not event.content:
        return event
    try:
        payload = json.loads(event.content)
    except (TypeError, ValueError):
        return event
    thinking = payload.get("thinking")
    if not isinstance(thinking, str) or len(thinking) <= MESSAGE_PROJECTED_THINKING_CHARS:
        return event
    payload["thinking"] = thinking[:MESSAGE_PROJECTED_THINKING_CHARS]
    return event.model_copy(update={"content": json.dumps(payload, ensure_ascii=False)})


def _merge_thinking(
    slimmed: list[TraceEvent],
    last_thinking: dict[tuple[str, str | None], int],
    event: TraceEvent,
    cap: int = THINKING_CAP_CHARS,
) -> None:
    """Append or extend the thinking block for the event's (turn, source)."""
    key = (event.turn_id, event.source)
    content = event.content or ""
    if key in last_thinking:
        merged = slimmed[last_thinking[key]]
        joined = (merged.content or "") + content
        if len(joined) > cap:
            # Cap reached: keep the cap and ignore the overflow.
            return
        slimmed[last_thinking[key]] = merged.model_copy(update={"content": joined})
        return
    capped = event if len(content) <= cap else event.model_copy(update={"content": content[:cap]})
    slimmed.append(capped)
    last_thinking[key] = len(slimmed) - 1


def _cap_result(event: TraceEvent) -> TraceEvent:
    """Cap a tool-result payload, flagging the truncation in its metadata."""
    content = event.content
    if content is None or len(content) <= TOOL_RESULT_CAP_CHARS:
        return event
    metadata = dict(event.metadata or {})
    metadata["trace_truncated"] = True
    metadata["trace_original_chars"] = len(content)
    return event.model_copy(
        update={
            "content": content[:TOOL_RESULT_CAP_CHARS],
            "metadata": metadata,
        }
    )
