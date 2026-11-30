"""Create the tool_calls + hitl_decisions tables (feat-hitl-tool-calls).

Revision ID: 026
Revises: 025

The trace_events log stays the append-only audit record; runtime HITL state is
now first-class:

* ``tool_calls`` — one row per interrupted/executed tool call (id = the
  langgraph ``tool_call_id``), with its lifecycle status (pending at the park
  gate, then decided/completed/failed) and a light result summary. Deleting a
  thread cascades (no more orphan gates after external cleanup).
* ``hitl_decisions`` — the owner's decisions (approve / reject / edit) with an
  immutable audit trail; ``auto_reject`` outcomes are recorded with
  ``source='auto'``.

Both tables carry the per-user RLS plumbing (user_id + policy), exactly like
``trace_events`` since migration 013.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "026"
down_revision: str | None = "025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("tool_calls", "hitl_decisions")


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE tool_calls (
            id VARCHAR(64) PRIMARY KEY,
            thread_id VARCHAR(36) NOT NULL
                REFERENCES threads(id) ON DELETE CASCADE,
            turn_id VARCHAR(36) NOT NULL,
            name VARCHAR(200) NOT NULL,
            args JSON NULL,
            status VARCHAR(20) NOT NULL,
            source VARCHAR(100) NULL,
            result_summary TEXT NULL,
            result_event_id VARCHAR(36) NULL,
            error TEXT NULL,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL,
            decided_at TIMESTAMP WITH TIME ZONE NULL,
            user_id VARCHAR(255) NOT NULL DEFAULT '',
            CONSTRAINT tool_calls_status_ck CHECK (
                status IN (
                    'pending', 'approved', 'rejected', 'edited',
                    'completed', 'auto_rejected', 'failed'
                )
            )
        );
        """
    )
    op.execute("CREATE INDEX ix_tool_calls_thread_status ON tool_calls (thread_id, status);")
    op.execute("CREATE INDEX ix_tool_calls_user_id ON tool_calls (user_id);")

    op.execute(
        """
        CREATE TABLE hitl_decisions (
            id VARCHAR(36) PRIMARY KEY,
            thread_id VARCHAR(36) NOT NULL
                REFERENCES threads(id) ON DELETE CASCADE,
            tool_call_id VARCHAR(64) NOT NULL
                REFERENCES tool_calls(id) ON DELETE CASCADE,
            action VARCHAR(10) NOT NULL,
            reason TEXT NULL,
            edits JSON NULL,
            source VARCHAR(20) NOT NULL DEFAULT 'chat',
            decided_at TIMESTAMP WITH TIME ZONE NOT NULL,
            user_id VARCHAR(255) NOT NULL DEFAULT '',
            CONSTRAINT hitl_decisions_action_ck CHECK (action IN ('approve', 'reject', 'edit')),
            CONSTRAINT hitl_decisions_source_ck CHECK (source IN ('chat', 'mcp', 'auto'))
        );
        """
    )
    op.execute("CREATE INDEX ix_hitl_decisions_thread_decided ON hitl_decisions (thread_id, decided_at DESC);")
    op.execute("CREATE INDEX ix_hitl_decisions_user_id ON hitl_decisions (user_id);")

    for table in _TABLES:
        # Same per-user isolation the per-user tables have carried since 013.
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;")
        op.execute(
            f"""
            CREATE POLICY {table}_user_isolation
            ON {table}
            USING (user_id = current_setting('app.user_id', true))
            WITH CHECK (user_id = current_setting('app.user_id', true));
            """
        )


def downgrade() -> None:
    for table in _TABLES:
        op.execute(f"DROP POLICY IF EXISTS {table}_user_isolation ON {table};")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY;")
    op.execute("DROP TABLE IF EXISTS hitl_decisions;")
    op.execute("DROP TABLE IF EXISTS tool_calls;")
