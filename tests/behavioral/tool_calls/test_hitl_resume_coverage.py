"""Behavioral tests — HITL resume validation against the pending rows.

Acceptance criteria AC2 / AC3 / AC6 (spec R3):
- a resume whose decisions do not cover EVERY pending gate is rejected with an
  explicit list of the pending ids (422);
- a complete resume updates the tool_calls rows + records hitl_decisions;
- a second resume after BOTH gates were decided is a 409 conflict.
Entry point: the REAL chat chain (POST /chat with decisions).
"""

import pytest
import pytest_asyncio
from tests.behavioral.composable_mcp.conftest import assistant_text, assistant_tool_call
from tests.behavioral.conftest import configure_llm_credentials, create_thread
from tests.behavioral.tool_calls.conftest import GateHelpers

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture
async def parked_root_gate(client, users, stub_llm):
    """A ROOT-level gate parked on ``dangerous_action`` (single pending row)."""
    headers = users["a"]["headers"]
    agent = await GateHelpers.import_root_gated_agent(client, headers)
    await configure_llm_credentials(client, headers)
    from tests.behavioral.composable_mcp.conftest import assistant_tool_call, assistant_text

    stub_llm.script(
        assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id="call_root_1"),
        assistant_text("Executed."),
    )
    thread = await create_thread(client, headers, agent)
    thread_id = thread.json()["id"]
    response = await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "run"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("status") == "awaiting_hitl", body
    gated = [c for c in (body.get("tool_calls") or []) if c.get("name") == "dangerous_action"]
    assert gated, body
    return thread_id, gated[0].get("id")


async def _fetch_pending(client, headers, thread_id: str) -> list:
    response = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


class TestResumeCoverageValidation:
    async def test_decision_covering_all_pending_gates_resumes(self, client, users, stub_llm, parked_root_gate):
        """AC3 — a complete resume: row marked + decision recorded + no more
        pending gates."""
        headers = users["a"]["headers"]
        thread_id, call_id = parked_root_gate
        response = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=headers,
            json={
                "decisions": [{"tool_call_id": call_id, "action": "approve", "reason": "owner OK"}]
            },
        )
        assert response.status_code == 200, response.text
        pending = await _fetch_pending(client, headers, thread_id)
        assert pending == [], pending

        calls = await client.get(f"/api/v1/threads/{thread_id}/tool-calls", headers=headers)
        assert calls.status_code == 200, calls.text
        row = next((r for r in calls.json() if (r.get("tool_call_id") or r.get("id")) == call_id), None)
        assert row is not None, calls.json()
        # approve then execute: the row settles as completed (result upsert)
        assert row.get("status") in ("approved", "completed"), row
        assert (row.get("decided_at") or row.get("result_summary")), row

    async def test_partial_coverage_lists_missing_pending_ids(self, client, users, stub_llm, parked_subagent_two):
        """AC2 — a resume with ONE decision when TWO gates are pending is
        rejected with the explicit pending id list (no positional wording)."""
        headers = users["a"]["headers"]
        thread_id, pending_ids = parked_subagent_two
        response = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=headers,
            json={
                "decisions": [
                    {"tool_call_id": pending_ids[0], "action": "approve", "reason": "one of two"}
                ]
            },
        )
        assert response.status_code == 422, (response.status_code, response.text)
        detail = response.json()
        text = str(detail)
        assert pending_ids[0] in text, f"the provided id must appear: {text}"
        assert pending_ids[1] in text, f"the MISSING pending id must be listed: {text}"
        assert "missing" in text.lower() or "pending" in text.lower(), text


@pytest_asyncio.fixture
async def parked_subagent_two(client, users, stub_llm):
    """A MIXED park: TWO gated calls interrupted by one root message.

    The TWO ids come from the pending endpoint (exact ids, park order)."""
    headers = users["a"]["headers"]
    from tests.behavioral.composable_mcp.conftest import assistant_tool_calls

    agent = await GateHelpers.import_mixed_gated_agent(client, headers)
    await configure_llm_credentials(client, headers)
    stub_llm.script(
        assistant_tool_calls(
            ("dangerous_action", {"target": "alpha"}, "call_a"),
            ("dangerous_other", {"target": "beta"}, "call_b"),
        ),
        assistant_text("Both done."),
    )
    thread = await create_thread(client, headers, agent)
    thread_id = thread.json()["id"]
    response = await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "run"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("status") == "awaiting_hitl", body
    pending = await client.get(f"/api/v1/threads/{thread_id}/hitl/pending", headers=headers)
    assert pending.status_code == 200, pending.text
    ids = sorted(g.get("id") or "" for g in pending.json())
    ids = [i for i in ids if i]
    assert len(ids) >= 2, f"two pending tool calls expected: pending={pending.json()}"
    return thread_id, ids


class TestResumeConflict:
    async def test_second_resume_on_decided_gate_is_conflict(self, client, users, stub_llm, parked_root_gate):
        """AC6 — after a complete resume, replaying the same decision hits the
        no-pending-gates conflict (explicit 409)."""
        headers = users["a"]["headers"]
        thread_id, call_id = parked_root_gate
        first = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=headers,
            json={"decisions": [{"tool_call_id": call_id, "action": "approve"}]},
        )
        assert first.status_code == 200, first.text
        second = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=headers,
            json={"decisions": [{"tool_call_id": call_id, "action": "approve"}]},
        )
        assert second.status_code == 409, (second.status_code, second.text)
        text = str(second.json())
        assert "pending" in text.lower(), text
