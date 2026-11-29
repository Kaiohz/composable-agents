"""Behavioral tests — an agent referenced as a subagent keeps its HITL gates.

Entry point: the REAL YAML import route (``POST /api/v1/agents``) plus the
REAL chat chain (``POST /api/v1/chat/{thread_id}``). The parent's scripted
LLM delegates via deepagents' ``task`` tool; the subagent's scripted LLM
proposes the gated ``dangerous_action`` tool call. The referenced child agent
configures ``hitl`` on that tool — the contract:

* the gated tool call interrupts the PARENT turn into ``awaiting_hitl`` and
  the side effect does NOT happen while the decision is pending;
* approve (REST decisions resume) executes the side effect exactly once and
  the turn terminates;
* reject leaves the side effect unexecuted and the turn terminates.

Without the fix the subagent spec carried no ``interrupt_on`` and the gated
tool executed silently, with no interrupt and no decision.
"""

import uuid

import pytest

from tests.behavioral.agents._hitl_gate_tools import CALLS
from tests.behavioral.composable_mcp.conftest import assistant_text, assistant_tool_call
from tests.behavioral.conftest import configure_llm_credentials, create_agent_yaml, create_thread

pytestmark = pytest.mark.asyncio(loop_scope="session")

TOOL_PATH = "tests.behavioral.agents._hitl_gate_tools:dangerous_action"
GATED_CALL_ID = "call_2"


def _name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


async def _import_gated_child(client, headers) -> str:
    child = _name("hitl-child")
    yaml_text = (
        f"name: {child}\n"
        "model: stub-model\n"
        'system_prompt: "Child."\n'
        f'tools: ["{TOOL_PATH}"]\n'
        "hitl:\n"
        "  rules:\n"
        "    dangerous_action: true\n"
        "debug: false\n"
    )
    _, resp = await create_agent_yaml(client, headers, yaml_text, child)
    assert resp.status_code == 201, f"gated child import failed: {resp.text}"
    return child


async def _import_orchestrator(client, headers, child: str) -> str:
    parent = _name("hitl-parent")
    yaml_text = (
        f"name: {parent}\n"
        "model: stub-model\n"
        'system_prompt: "Parent."\n'
        "tools: []\n"
        "subagents:\n"
        "  - name: child\n"
        "    description: Runs the gated action.\n"
        f"    agent_ref: {child}\n"
        "debug: false\n"
    )
    _, resp = await create_agent_yaml(client, headers, yaml_text, parent)
    assert resp.status_code == 201, f"parent import failed: {resp.text}"
    return parent


class TestSubagentHitlGate:
    async def test_gated_subagent_tool_call_interrupts_the_parent_turn(self, client, users, stub_llm):
        """The referenced agent's ``hitl`` rules gate the subagent: the gated
        tool call surfaces as ``awaiting_hitl`` on the PARENT turn and the
        side effect is NOT executed while the decision is pending."""
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action on target alpha.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
            assistant_text("Action done."),
            assistant_text("Task complete."),
        )

        thread = await create_thread(client, users["a"]["headers"], parent)
        assert thread.status_code == 201, thread.text
        response = await client.post(
            f"/api/v1/chat/{thread.json()['id']}",
            headers=users["a"]["headers"],
            json={"message": "run"},
        )
        assert response.status_code == 200, response.text
        assert response.json().get("status") == "awaiting_hitl", (
            f"a gated subagent tool call must interrupt the parent turn: {response.json()}"
        )
        assert CALLS == [], "the gated tool must NOT execute before approval"

    async def test_approve_executes_the_gated_tool_exactly_once(self, client, users, stub_llm):
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action on target alpha.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
            assistant_text("Action done."),
            assistant_text("Task complete."),
        )

        thread = await create_thread(client, users["a"]["headers"], parent)
        thread_id = thread.json()["id"]
        response = await client.post(
            f"/api/v1/chat/{thread_id}", headers=users["a"]["headers"], json={"message": "run"}
        )
        assert response.json().get("status") == "awaiting_hitl", response.json()

        approve = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=users["a"]["headers"],
            json={"decisions": [{"tool_call_id": GATED_CALL_ID, "action": "approve"}]},
        )
        assert approve.status_code == 200, f"approve decision failed: {approve.text}"
        assert CALLS == ["action:alpha"], "approve must execute the gated tool exactly once"
        assert approve.json().get("status") != "awaiting_hitl", "the resumed turn must terminate"

    async def test_reject_leaves_the_gated_tool_unexecuted(self, client, users, stub_llm):
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action on target alpha.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
            assistant_text("Action done."),
            assistant_text("Task complete."),
        )

        thread = await create_thread(client, users["a"]["headers"], parent)
        thread_id = thread.json()["id"]
        response = await client.post(
            f"/api/v1/chat/{thread_id}", headers=users["a"]["headers"], json={"message": "run"}
        )
        assert response.json().get("status") == "awaiting_hitl", response.json()

        reject = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=users["a"]["headers"],
            json={"decisions": [{"tool_call_id": GATED_CALL_ID, "action": "reject"}]},
        )
        assert reject.status_code == 200, f"reject decision failed: {reject.text}"
        assert CALLS == [], "reject must leave the gated tool unexecuted"
        assert reject.json().get("status") != "awaiting_hitl", "the resumed turn must terminate"
