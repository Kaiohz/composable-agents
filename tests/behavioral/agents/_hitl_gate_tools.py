"""Gated side-effecting tools for the subagent HITL behavioral tests.

Importable by the in-process app through the agent YAML ``tools`` path
(``module:attr``) — the same importlib loading production agents use.
``CALLS`` is the observable side effect: it stays empty while a gate is
pending and must contain exactly one entry after an approve.

``dangerous_other`` is a second gated tool: it lets a scripted run park on a
DIFFERENT operation than the one the owner rejected (the cross-resume ban
derivation), or on a MIXED park (a banned tool plus a new one surfacing
together).
"""

from langchain_core.tools import tool

CALLS: list[str] = []


@tool
def dangerous_action(target: str) -> str:
    """Record the target and report completion. Gated by agent HITL rules."""
    CALLS.append(f"action:{target}")
    return f"acted on {target}"


@tool
def dangerous_other(target: str) -> str:
    """Record the target on the second gated tool. Gated by agent HITL rules."""
    CALLS.append(f"other:{target}")
    return f"other acted on {target}"
