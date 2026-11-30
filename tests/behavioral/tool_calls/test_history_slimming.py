"""Behavioral tests — trace slimming (R6) and thread payload size (AC5).

A reasoning run that streams MANY thinking fragments must persist ONE
aggregated THINKING event per turn (32 KB cap), and GET /threads/{id} stays
under 1 MB — instead of one DB row per ~3-word chunk (the 153 MB incident).
Entry point: the REAL chat chain with scripted reasoning deltas + the REAL
/history and /threads/{id} endpoints.
"""

import pytest
from tests.behavioral.composable_mcp.conftest import assistant_thinking
from tests.behavioral.conftest import configure_llm_credentials, create_thread
from tests.behavioral.tool_calls.conftest import GateHelpers

pytestmark = pytest.mark.asyncio(loop_scope="session")

# 5 000 fragments of ~30 chars = ~150 KB of reasoning streamed as 5 000 deltas.
THINKING_FRAGMENTS = 5_000
FRAGMENT_TEXT = "analyzing the target surface; "


async def _run_reasoning_turn(client, users, stub_llm) -> str:
    """One completed turn streaming thousands of reasoning deltas."""
    headers = users["a"]["headers"]
    agent_name = await GateHelpers.import_non_gated_reasoning_agent(client, headers)
    await configure_llm_credentials(client, headers)
    stub_llm.script(assistant_thinking(FRAGMENT_TEXT * THINKING_FRAGMENTS, "Done."))
    created = await create_thread(client, headers, agent_name)
    thread_id = created.json()["id"]
    response = await client.post(f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "think"})
    assert response.status_code == 200, response.text
    return thread_id


class TestThinkingSlimming:
    async def test_many_thinking_deltas_persist_one_event_per_turn(self, client, users, stub_llm):
        thread_id = await _run_reasoning_turn(client, users, stub_llm)
        headers = users["a"]["headers"]
        history = await client.get(f"/api/v1/threads/{thread_id}/history", headers=headers)
        assert history.status_code == 200, history.text
        turns = history.json().get("turns") or []
        assert turns, "one turn is expected"
        thinking = [
            e
            for turn in turns
            for e in (turn.get("events") or [])
            if e.get("type") == "thinking"
        ]
        assert len(thinking) == 1, (
            f"exactly ONE aggregated THINKING event is expected per turn: got {len(thinking)}"
        )
        content = thinking[0].get("content") or ""
        assert len(content) <= 33_000, f"the aggregated thinking event must be capped: {len(content)}"

    async def test_thread_get_payload_stays_under_one_megabyte(self, client, users, stub_llm):
        """AC5 — GET /threads/{id} with thousands of thinking deltas stays
        under 1 MB (today it serializes every event)."""
        thread_id = await _run_reasoning_turn(client, users, stub_llm)
        headers = users["a"]["headers"]
        thread_get = await client.get(f"/api/v1/threads/{thread_id}", headers=headers)
        assert thread_get.status_code == 200, thread_get.text
        assert len(thread_get.content) < 1_000_000, (
            f"GET /threads/{thread_id} must stay under 1 MB — got {len(thread_get.content)} bytes"
        )
