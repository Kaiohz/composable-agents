"""Behavioral tests — the SSE stream path projects the tool-call lifecycle.

The chat UI resumes through POST /chat/{id}/stream: the SSE twin of the
invoke path must persist the SAME runtime state (pending gates aligned to
the interrupt action_requests, tool results). Entry point: the REAL stream
route.
"""

import json

import pytest
from tests.behavioral.composable_mcp.conftest import assistant_tool_call, assistant_text
from tests.behavioral.conftest import configure_llm_credentials, create_thread
from tests.behavioral.tool_calls.conftest import GateHelpers

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _post_stream_and_close(client, headers, thread_id: str) -> list:
    """POST the stream route, consume the SSE body, return the frames."""
    response = await client.post(
        f"/api/v1/chat/{thread_id}/stream", headers=headers, json={"message": "run"}
    )
    assert response.status_code == 200, response.text
    return response.text.split("\n\n")


class TestStreamLifecycleProjection:
    async def test_ungated_completed_call_upserts_result_row(self, client, users, stub_llm):
        """AC9 via SSE — an executed non-gated call becomes a completed row."""
        headers = users["a"]["headers"]
        agent = await GateHelpers.import_ungated_tool_agent(client, headers)
        await configure_llm_credentials(client, headers)
        stub_llm.script(
            assistant_tool_call("dangerous_action", {"target": "sse-target"}, call_id="call_sse_1"),
            assistant_text("Executed."),
        )
        created = await create_thread(client, headers, agent)
        thread_id = created.json()["id"]
        await _post_stream_and_close(client, headers, thread_id)

        calls = await client.get(f"/api/v1/threads/{thread_id}/tool-calls", headers=headers)
        assert calls.status_code == 200, calls.text
        gated = [c for c in calls.json() if c.get("name") == "dangerous_action"]
        assert gated, f"the streamed executed call must be listed: {calls.json()}"
        assert gated[0].get("status") == "completed", gated[0]
        assert gated[0].get("result_summary"), gated[0]

    async def test_parked_gate_creates_pending_row(self, client, users, stub_llm):
        """AC1 via SSE — a root gate parked while streaming is a pending row."""
        headers = users["a"]["headers"]
        agent = await GateHelpers.import_root_gated_agent(client, headers)
        await configure_llm_credentials(client, headers)
        stub_llm.script(
            assistant_tool_call("dangerous_action", {"target": "sse-park"}, call_id="call_sse_park"),
            assistant_text("Executed."),
        )
        created = await create_thread(client, headers, agent)
        thread_id = created.json()["id"]
        await _post_stream_and_close(client, headers, thread_id)

        pending = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
        assert pending.status_code == 200, pending.text
        gates = pending.json()
        assert len(gates) == 1, f"exactly one pending gate is expected: {gates}"
        assert gates[0].get("id") == "call_sse_park", gates
        assert gates[0].get("status") == "pending", gates
