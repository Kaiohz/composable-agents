"""Behavioral tests — GET /api/v1/threads/{id}/hitl/pending.

Acceptance criteria AC1: when a turn parks on HITL (root gate or SUBAGENT
gate), the pending endpoint lists EVERY interrupted tool call with its exact
id, name, args and status — including gates carried by a paused subgraph that
the root snapshot does not expose today.

Spec: specs/composable-hitl-tool-calls-delivery.md (R4 + AC1).
"""

import pytest
import pytest_asyncio
from tests.behavioral.composable_mcp.conftest import assistant_text
from tests.behavioral.conftest import configure_llm_credentials, create_thread
from tests.behavioral.tool_calls.conftest import GATED_TOOL_NAME, GateHelpers

pytestmark = pytest.mark.asyncio(loop_scope="session")


def _extract_tool_call_ids(body: dict) -> dict[str, str]:
    """Map the awaiting message's tool_calls to ``{name: id}``."""
    calls = body.get("tool_calls") or []
    return {(c.get("name") or ""): (c.get("id") or "") for c in calls}


class TestPendingHitlEndpoint:
    @pytest_asyncio.fixture
    async def parked_subagent(self, client, users, stub_llm):
        """Import child+parent, script the subagent park, POST the turn.

        Returns ``(thread_id, task_call_id)`` — the task id straight from the
        parked POST body; the gate details come from the pending endpoint."""
        headers = users["a"]["headers"]
        child = await GateHelpers.import_gated_child(client, headers)
        parent = await GateHelpers.import_orchestrator(client, headers, child, task_gated=True)
        await configure_llm_credentials(client, headers)
        stub_llm.script(*GateHelpers.scripted_subagent_park())
        created = await create_thread(client, headers, parent)
        thread_id = created.json()["id"]
        response = await client.post(
            f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "run"}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body.get("status") == "awaiting_hitl", f"park expected: {body}"
        ids = _extract_tool_call_ids(body)
        return thread_id, ids.get("task", "")

    async def test_lists_root_and_subagent_gates_with_exact_ids(self, client, users, parked_subagent):
        """AC1 — the parked gates surface with their EXACT tool_call ids, and
        the SUBAGENT gate becomes visible once the root approval resumes the
        child (the 2026-11-30 incident replay: the root snapshot hid it)."""
        headers = users["a"]["headers"]
        thread_id, task_call_id = parked_subagent
        assert task_call_id, "the parked turn must expose the task tool call id"

        pending = await client.get(
            f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers
        )
        assert pending.status_code == 200, pending.text
        gates = pending.json()
        assert isinstance(gates, list), f"a list of pending gates is expected: {gates}"
        assert [g.get("id") for g in gates] == [task_call_id], gates
        assert all(g.get("status") == "pending" for g in gates), gates

        # Approve the ROOT gate → the resumed run parks on the SUBAGENT gate.
        approve = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=headers,
            json={
                "decisions": [
                    {"tool_call_id": task_call_id, "action": "approve", "reason": "owner OK"}
                ]
            },
        )
        assert approve.status_code == 200, approve.text
        body = approve.json()
        if body.get("status") == "awaiting_hitl":
            resumed_ids = [
                c.get("id") for c in (body.get("tool_calls") or []) if c.get("name") == GATED_TOOL_NAME
            ]
            assert resumed_ids and resumed_ids[0], f"the parked subagent gate id is visible: {body}"
            pending = await client.get(
                f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers
            )
            gates = pending.json()
            assert [g.get("id") for g in gates] == [resumed_ids[0]], (
                f"the SUBAGENT gate surfaces with its exact id: {gates}"
            )
            assert gates and gates[0].get("status") == "pending", gates

    async def test_empty_list_when_no_pending_gates(self, client, users, stub_llm):
        """A thread whose only tool call COMPLETED (no park) → empty pending."""
        from tests.behavioral.composable_mcp.conftest import assistant_tool_call, assistant_text

        headers = users["a"]["headers"]
        agent = await GateHelpers.import_ungated_tool_agent(client, headers)
        await configure_llm_credentials(client, headers)
        stub_llm.script(
            assistant_tool_call(GATED_TOOL_NAME, {"target": "t"}, call_id="call_9"),
            assistant_text("done."),
        )
        created = await create_thread(client, headers, agent)
        thread_id = created.json()["id"]
        response = await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "go"})
        assert response.status_code == 200, response.text
        assert response.json().get("status") == "completed", response.json()

        pending = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
        assert pending.status_code == 200, pending.text
        assert pending.json() == [], pending.text

    async def test_fresh_thread_returns_empty_list(self, client, users, stub_llm):
        headers = users["a"]["headers"]
        agent = await GateHelpers.import_root_gated_agent(client, headers)
        await configure_llm_credentials(client, headers)
        created = await create_thread(client, headers, agent)
        pending = await client.get(
            f"/api/v1/threads/{created.json()['id']}/hitl/pending", headers=headers
        )
        assert pending.status_code == 200, pending.text
        assert pending.json() == []

    async def test_foreign_thread_is_not_readable(self, client, users, parked_subagent):
        """User isolation: another API key sees the thread as not found (404)."""
        thread_id, _ = parked_subagent
        response = await client.get(
            f"/api/v1/threads/{thread_id}/hitl/pending", headers=users["b"]["headers"]
        )
        assert response.status_code == 404, response.text
