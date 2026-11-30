"""Tool call domain entities (runtime tool-call lifecycle + HITL gates).

The ``trace_events`` log stays the append-only audit record. These entities
project the RUNTIME state: which calls are pending a decision, which are
decided, which carry a result.
"""

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


class ToolCallStatus(StrEnum):
    """Lifecycle of a tool call the agent announced.

    pending → (owner decision) approved | rejected | edited
    pending → (reject-finality guard) auto_rejected
    declared → (execution) completed | failed
    A decided-but-never-executed call keeps its decided status; an executed
    call is completed with a light result summary (full payload in trace).
    """

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"
    COMPLETED = "completed"
    AUTO_REJECTED = "auto_rejected"
    FAILED = "failed"


class PendingGate(BaseModel, frozen=True):
    """A tool call interrupted by a HITL gate, derived from the turn's trace.

    Attributes:
        id: The langgraph tool_call id (root calls carry real ids; legacy
            parks without an id keep an empty one and are skipped).
        name: The announced tool name (``delete_campaign``, ``task``…).
        args: The announced arguments (parsed from the TOOL_CALL content).
        turn_id: Identifier of the parked turn.
        source: Subagent tag when the gate was raised through the task tool.
    """

    id: str
    name: str
    args: dict | None = None
    turn_id: str
    source: str | None = None


class ToolCall(BaseModel, frozen=True):
    """A persisted tool call row (projection of the DB record)."""

    id: str
    thread_id: str
    turn_id: str
    name: str
    args: dict | None = None
    status: ToolCallStatus
    source: str | None = None
    result_summary: str | None = None
    result_event_id: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    decided_at: datetime | None = None
    user_id: str = ""


class ToolResultRef(BaseModel, frozen=True):
    """A tool result observed in the trace, to persist as a row outcome.

    Also covers calls that never had a gate: a completed non-gated call is
    upserted directly as a ``completed`` row.
    """

    tool_call_id: str
    name: str | None = None
    turn_id: str
    source: str | None = None
    failed: bool = False
    error: str | None = None
    result_summary: str | None = None
    result_event_id: str | None = None


def new_hitl_decision_id() -> str:
    """A fresh hitl_decisions row id (uuid4 string)."""
    return str(uuid4())
