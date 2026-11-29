"""Gated side-effecting tool for the subagent HITL behavioral tests.

Importable by the in-process app through the agent YAML ``tools`` path
(``module:attr``) — the same importlib loading production agents use.
``CALLS`` is the observable side effect: it stays empty while a gate is
pending and must contain exactly one entry after an approve.
"""

from langchain_core.tools import tool

CALLS: list[str] = []


@tool
def dangerous_action(target: str) -> str:
    """Record the target and report completion. Gated by agent HITL rules."""
    CALLS.append(target)
    return f"acted on {target}"
