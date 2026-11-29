"""Reject finality — the tools an owner has banned in the current turn chain.

An owner rejection is a contract: the operation must not run, and the agent
must not circumvent the decision by re-attempting it (a new tool_call id, a
new sub-agent delegation, different arguments). The backend enforces this
by auto-rejecting retries of tools the owner rejected — but only within the
current turn chain: a NEW human message is a fresh mandate that re-enables
everything (the owner may legitimately re-instruct the same operation).

This service derives the banned tool names from a thread's trace events:
every HITL_DECISION since the last HUMAN_MESSAGE, newest decision per tool
name wins (an explicit approve un-bans).
"""

from collections.abc import Iterable

from src.domain.entities.trace_event import TraceEvent, TraceEventType


def banned_tools_since_last_human_message(events: Iterable[TraceEvent]) -> frozenset[str]:
    """Tool names whose latest owner decision since the last human message is a reject.

    The ban is TOOL-NAME scoped (not argument- or call-id-scoped): a rejected
    tool may not re-run under any arguments in this turn chain — the agent
    must not get around the refusal by varying the payload.

    Args:
        events: The thread's trace events (any order — they are sorted by
            timestamp first; ``sequence`` is per-turn and not a meaningful
            cross-turn tiebreaker).

    Returns:
        The banned tool names. Empty when no rejection happened since the
        last human message (or when no human message exists at all).
    """
    ordered = sorted(events, key=lambda e: e.timestamp)
    # NOTE: ``sequence`` is per-turn (it resets every turn), so it is NOT a
    # meaningful tiebreaker across turns — the stable sort preserves the
    # repository's (timestamp, sequence) order for equal timestamps instead.
    banned: set[str] = set()
    for event in ordered:
        if event.type is TraceEventType.HUMAN_MESSAGE:
            # A new human message is a fresh mandate: previous rejections
            # no longer bind this turn chain.
            banned.clear()
        elif event.type is TraceEventType.HITL_DECISION:
            tool_name = (event.metadata or {}).get("tool_name")
            if not tool_name:
                continue
            if event.name == "reject":
                banned.add(tool_name)
            elif event.name == "approve":
                # An explicit approve means the owner changed their mind.
                banned.discard(tool_name)
    return frozenset(banned)
