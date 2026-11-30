"""SQLAlchemy ORM model for the tool_calls table (runtime tool-call state).

One row per tool call the agent announced: ``pending`` while a HITL gate keeps
it interrupted, then ``approved``/``rejected``/``edited`` once the owner
decides, and ``completed``/``failed`` when a TOOL_RESULT arrives. Deleting the
parent thread cascades the row (no orphan gates).
"""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.infrastructure.database.models.base import Base

if TYPE_CHECKING:
    from src.infrastructure.database.models.thread import ThreadModel


class ToolCallModel(Base):
    """ORM model for a single tool call lifecycle row."""

    __tablename__ = "tool_calls"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'edited', 'completed', 'auto_rejected', 'failed')",
            name="tool_calls_status_ck",
        ),
        Index("ix_tool_calls_thread_status", "thread_id", "status"),
        Index("ix_tool_calls_user_id", "user_id"),
    )

    # The langgraph tool_call id (e.g. ``call_0c4718...``) — up to 64 chars.
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    thread_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    turn_id: Mapped[str] = mapped_column(String(36), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    args: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    # Subagent tag for gates raised through the task tool (null = root call).
    source: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # Light result projection (<= 500 chars); the FULL payload stays in the
    # trace_events TOOL_RESULT row referenced below.
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_event_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Owner of the row (denormalized for RLS filtering without a JOIN).
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, server_default="", default="")
