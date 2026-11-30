"""Behavioral tests — the startup backfill (feat-hitl-tool-calls).

A thread parked ``awaiting_hitl`` whose tool_calls rows were removed (the
legacy-park simulation: parks created before migration 026) gets its pending
rows re-projected by ``backfill_tool_calls_after_upgrade`` — through the REAL
lifespan consumer path (the function the lifespan calls), real repos, real
runner.
"""

import pytest

from tests.behavioral.composable_mcp.conftest import assistant_text, assistant_tool_call
from tests.behavioral.conftest import configure_llm_credentials, create_thread
from tests.behavioral.tool_calls.conftest import GateHelpers

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _strip_rows(thread_id: str) -> None:
    """Simulate a legacy park: remove the projected tool_calls rows."""
    import os

    import asyncpg

    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    try:
        await conn.execute("DELETE FROM hitl_decisions WHERE thread_id::text = $1", thread_id)
        await conn.execute("DELETE FROM tool_calls WHERE thread_id::text = $1", thread_id)
    finally:
        await conn.close()


class TestStartupBackfill:
    async def test_legacy_park_is_backfilled(self, client, users, stub_llm, stack):
        """The backfill re-projects a legacy park aligned to the middleware
        contract — the pending endpoint then exposes the gate with its exact
        id (the resume contract governs legacy threads too)."""
        headers = users["a"]["headers"]
        agent = await GateHelpers.import_root_gated_agent(client, headers)
        await configure_llm_credentials(client, headers)
        stub_llm.script(
            assistant_tool_call("dangerous_action", {"target": "legacy"}, call_id="call_legacy_1"),
            assistant_text("Executed."),
        )
        created = await create_thread(client, headers, agent)
        thread_id = created.json()["id"]
        response = await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "run"})
        assert response.status_code == 200, response.text

        await _strip_rows(thread_id)
        empty = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
        assert empty.json() == [], "the legacy simulation must start from no rows"

        from src.application.use_cases.backfill_tool_calls import backfill_tool_calls_after_upgrade

        backfilled = await backfill_tool_calls_after_upgrade()
        assert backfilled >= 1, "at least the simulated legacy gate must be backfilled"

        pending = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
        assert pending.status_code == 200, pending.text
        gates = pending.json()
        assert len(gates) == 1, f"exactly the backfilled gate is expected: {gates}"
        assert gates[0].get("id") == "call_legacy_1", gates

        # The resume contract now works for the legacy thread too.
        resume = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=headers,
            json={"decisions": [{"tool_call_id": "call_legacy_1", "action": "approve"}]},
        )
        assert resume.status_code == 200, resume.text
        after = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
        assert after.json() == [], after.text

    async def test_non_parked_threads_contribute_zero(self, client, users, stub_llm):
        """A completed (non-parked) thread adds nothing to the backfill count."""
        headers = users["a"]["headers"]
        agent = await GateHelpers.import_non_gated_reasoning_agent(client, headers)
        await configure_llm_credentials(client, headers)
        created = await create_thread(client, headers, agent)
        thread_id = created.json()["id"]
        await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "hello"})

        from src.application.use_cases.backfill_tool_calls import backfill_tool_calls_after_upgrade

        before = backfilled = await backfill_tool_calls_after_upgrade()
        assert backfilled == 0, f"a non-parked thread must not be backfilled: {before}"
