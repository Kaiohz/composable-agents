"""SQLAlchemy ORM model for the hitl_decisions table (immutable decision log).

One row per human decision (approve / reject / edit) applied to a parked tool
call, plus the auto-reject outcomes written by the reject-finality guard
(``source='auto'``). Deleting the parent thread cascades the row.
"""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, CheckConstraint, DateTime, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.infrastructure.database.models.base import Base

if TYPE_CHECKING:
    from src.infrastructure.database.models.thread import ThreadModel


class HitlDecisionModel(Base):
    """ORM model for a single HITL decision row."""

    __tablename__ = "hitl_decisions"
    __table_args__ = (
        CheckConstraint("action IN ('approve', 'reject', 'edit')", name="hitl_decisions_action_ck"),
        CheckConstraint("source IN ('chat', 'mcp', 'auto')", name="hitl_decisions_source_ck"),
        Index("ix_hitl_decisions_thread_decided", "thread_id", "decided_at"),
        Index("ix_hitl_decisions_user_id", "user_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    thread_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    tool_call_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("tool_calls.id", ondelete="CASCADE"),
        nullable=False,
    )
    action: Mapped[str] = mapped_column(String(10), nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    edits: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # chat REST decisions, mcp tool decisions, or the automatic rejections
    # written by the reject-finality guard.
    source: Mapped[str] = mapped_column(String(20), nullable=False, server_default="chat", default="chat")
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, server_default="", default="")
