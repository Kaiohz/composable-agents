"""Behavioral tests — thread deletion cascades the tool_calls rows.

Acceptance criterion AC4 (spec R1): deleting a thread removes its tool_calls
and hitl_decisions rows (FK ON DELETE CASCADE — no orphan gates).
Entry point: the REAL DELETE /threads/{id} route, side effects asserted in the
REAL testcontainer Postgres.
"""

import asyncio

import pytest
import pytest_asyncio
from tests.behavioral.composable_mcp.conftest import assistant_text, assistant_tool_call
from tests.behavioral.conftest import configure_llm_credentials, create_thread
from tests.behavioral.tool_calls.conftest import GateHelpers

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture
async def parked_gate_thread(client, users, stub_llm):
    headers = users["a"]["headers"]
    agent = await GateHelpers.import_root_gated_agent(client, headers)
    await configure_llm_credentials(client, headers)
    stub_llm.script(
        assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id="call_cascade_1"),
        assistant_text("Executed."),
    )
    thread = await create_thread(client, headers, agent)
    thread_id = thread.json()["id"]
    response = await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "run"})
    assert response.status_code == 200, response.text
    assert response.json().get("status") == "awaiting_hitl", response.json()
    return thread_id


async def _count_rows(table: str, thread_id: str) -> int:
    import asyncpg
    import os

    dsn = os.environ["DATABASE_URL"]
    conn = await asyncpg.connect(dsn)
    try:
        return await conn.fetchval(f"SELECT COUNT(*) FROM {table} WHERE thread_id::text = $1", thread_id)
    finally:
        await conn.close()


class TestThreadDeleteCascadesToolCalls:
    async def test_delete_removes_tool_call_rows(self, client, users, parked_gate_thread):
        """AC4 — after DELETE, zero orphan rows remain in tool_calls."""
        thread_id = parked_gate_thread
        response = await client.delete(f"/api/v1/threads/{thread_id}", headers=users["a"]["headers"])
        assert response.status_code == 204, response.text
        count = await _count_rows("tool_calls", thread_id)
        assert count == 0, f"orphan tool_calls rows after thread delete: {count}"

    async def test_pending_endpoint_404_after_delete(self, client, users, parked_gate_thread):
        headers = users["a"]["headers"]
        thread_id = parked_gate_thread
        await client.delete(f"/api/v1/threads/{thread_id}", headers=headers)
        response = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
        assert response.status_code == 404, response.text
