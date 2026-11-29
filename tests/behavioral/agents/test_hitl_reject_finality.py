"""Behavioral tests — an owner rejection is FINAL for the conversation turn.

Entry point: the REAL chat chain (``POST /api/v1/chat/{thread_id}``). The
parent's scripted LLM delegates via deepagents' ``task`` tool; the
subagent's scripted LLM proposes the gated ``dangerous_action`` tool call.
The referenced child agent configures ``hitl`` on that tool.

The contract under test (reject finality):

* when the owner REJECTS a gate and the parent re-delegates the same gated
  operation, the retry is AUTO-REJECTED by the backend (the owner is never
  asked to decide the same operation twice in one turn) and the turn ends;
* after two automatic rejections, a further re-attempt TERMINATES the run
  with an explicit error instead of looping forever;
* a NEW human message lifts the ban — the owner can re-enable the
  operation with fresh instructions and the gate surfaces again.

Without the fix each rejection only killed one child attempt: the parent
kept re-delegating (new tool_call ids), re-parking the thread on the same
gated operation and demanding a new owner decision every round.
"""

import uuid

import pytest

from tests.behavioral.agents._hitl_gate_tools import CALLS
from tests.behavioral.composable_mcp.conftest import (
    assistant_text,
    assistant_tool_call,
    assistant_tool_calls,
)
from tests.behavioral.conftest import configure_llm_credentials, create_agent_yaml, create_thread

pytestmark = pytest.mark.asyncio(loop_scope="session")

TOOL_PATH = "tests.behavioral.agents._hitl_gate_tools:dangerous_action"
OTHER_TOOL_PATH = "tests.behavioral.agents._hitl_gate_tools:dangerous_other"
GATED_CALL_ID = "call_2"


def _name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


async def _import_gated_child(client, headers) -> str:
    child = _name("reject-child")
    yaml_text = (
        f"name: {child}\n"
        "model: stub-model\n"
        'system_prompt: "Child."\n'
        f'tools: ["{TOOL_PATH}", "{OTHER_TOOL_PATH}"]\n'
        "hitl:\n"
        "  rules:\n"
        "    dangerous_action: true\n"
        "    dangerous_other: true\n"
        "debug: false\n"
    )
    _, resp = await create_agent_yaml(client, headers, yaml_text, child)
    assert resp.status_code == 201, f"gated child import failed: {resp.text}"
    return child


async def _import_orchestrator(client, headers, child: str) -> str:
    parent = _name("reject-parent")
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


async def _start_gated_thread(client, headers, parent: str) -> str:
    """Run one human turn that parks on the child's gated tool call."""
    thread = await create_thread(client, headers, parent)
    assert thread.status_code == 201, thread.text
    thread_id = thread.json()["id"]
    response = await client.post(
        f"/api/v1/chat/{thread_id}", headers=headers, json={"message": "run"}
    )
    assert response.status_code == 200, response.text
    assert response.json().get("status") == "awaiting_hitl", response.json()
    return thread_id


async def _reject(client, headers, thread_id: str, call_id: str):
    return await client.post(
        f"/api/v1/chat/{thread_id}",
        headers=headers,
        json={"decisions": [{"tool_call_id": call_id, "action": "reject"}]},
    )


async def _trace_events(client, headers, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/threads/{thread_id}/trace", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    return body if isinstance(body, list) else body.get("events", [])


class TestHitlRejectFinality:
    async def test_rejected_tool_retry_is_auto_rejected_and_never_resurfaces(
        self, client, users, stub_llm
    ):
        """The owner rejects the gate; the parent re-delegates the SAME gated
        operation; the retry must be auto-rejected without a new owner
        decision and the turn must complete."""
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            # turn 1: parent delegates, child proposes the gated call
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action on target alpha.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
            # after the owner reject: the child stops, the parent re-delegates
            assistant_text("Rejected by the owner — stopping."),
            assistant_tool_call(
                "task",
                {"description": "Retry dangerous_action on target beta.", "subagent_type": "child"},
                call_id="call_3",
            ),
            assistant_tool_call("dangerous_action", {"target": "beta"}, call_id="call_4"),
            # after the AUTO-reject: the child gives up, the parent closes the turn
            assistant_text("Refused again — giving up."),
            assistant_text("Task complete."),
        )

        thread_id = await _start_gated_thread(client, users["a"]["headers"], parent)
        reject = await _reject(client, users["a"]["headers"], thread_id, GATED_CALL_ID)
        assert reject.status_code == 200, f"reject decision failed: {reject.text}"
        assert reject.json().get("status") != "awaiting_hitl", (
            "a retry of a rejected operation must NOT surface a new gate "
            f"to the owner: {reject.json()}"
        )
        assert CALLS == [], "neither the rejected call nor the retried call may execute"

        events = await _trace_events(client, users["a"]["headers"], thread_id)
        decisions = [e for e in events if e.get("type") == "hitl_decision"]
        owner_rejects = [e for e in decisions if e.get("name") == "reject" and not (e.get("metadata") or {}).get("auto")]
        auto_rejects = [e for e in decisions if (e.get("metadata") or {}).get("auto")]
        assert owner_rejects, "the owner reject decision must be recorded in the trace"
        assert (owner_rejects[-1].get("metadata") or {}).get("tool_name") == "dangerous_action", (
            "hitl_decision events must record the gated tool name"
        )
        assert auto_rejects, "the automatic rejection of the retry must be recorded in the trace"
        assert (auto_rejects[-1].get("metadata") or {}).get("tool_name") == "dangerous_action"

    async def test_repeated_retries_terminate_the_run(self, client, users, stub_llm):
        """If the parent keeps re-attempting the rejected operation past two
        automatic rejections, the run TERMINATES with an explicit error
        instead of looping forever or re-parking for the owner."""
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
            assistant_text("No."),
            assistant_tool_call(
                "task",
                {"description": "Retry #1.", "subagent_type": "child"},
                call_id="call_3",
            ),
            assistant_tool_call("dangerous_action", {"target": "beta"}, call_id="call_4"),
            assistant_text("No."),
            assistant_tool_call(
                "task",
                {"description": "Retry #2.", "subagent_type": "child"},
                call_id="call_5",
            ),
            assistant_tool_call("dangerous_action", {"target": "gamma"}, call_id="call_6"),
            assistant_text("No."),
            assistant_tool_call(
                "task",
                {"description": "Retry #3.", "subagent_type": "child"},
                call_id="call_7",
            ),
            assistant_tool_call("dangerous_action", {"target": "delta"}, call_id="call_8"),
        )

        thread_id = await _start_gated_thread(client, users["a"]["headers"], parent)
        reject = await _reject(client, users["a"]["headers"], thread_id, GATED_CALL_ID)
        assert reject.status_code == 502, (
            f"the third attempt at a rejected operation must terminate the run with an "
            f"agent error, got {reject.status_code}: {reject.text}"
        )
        assert "reject" in reject.json().get("detail", "").lower(), (
            f"the termination error must explain the rejection loop: {reject.text}"
        )
        assert CALLS == [], "no rejected operation may ever execute"

    async def test_new_human_message_lifts_the_rejection_ban(self, client, users, stub_llm):
        """A NEW human message re-enables the operation: the gated tool call
        surfaces again for a fresh owner decision."""
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
            assistant_text("Rejected — stopping."),
            assistant_tool_call(
                "task",
                {"description": "Retry.", "subagent_type": "child"},
                call_id="call_3",
            ),
            assistant_tool_call("dangerous_action", {"target": "beta"}, call_id="call_4"),
            assistant_text("Refused — giving up."),
            assistant_text("Task complete."),
        )

        thread_id = await _start_gated_thread(client, users["a"]["headers"], parent)
        reject = await _reject(client, users["a"]["headers"], thread_id, GATED_CALL_ID)
        assert reject.status_code == 200, reject.text
        assert reject.json().get("status") != "awaiting_hitl", reject.json()

        # The owner changes their mind with fresh instructions: the gate must
        # surface again (the ban was scoped to the previous turn chain).
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Owner re-enabled the action — run it.", "subagent_type": "child"},
                call_id="call_9",
            ),
            assistant_tool_call("dangerous_action", {"target": "epsilon"}, call_id="call_10"),
            assistant_text("Action done."),
            assistant_text("Task complete."),
        )
        response = await client.post(
            f"/api/v1/chat/{thread_id}", headers=users["a"]["headers"], json={"message": "run it now"}
        )
        assert response.status_code == 200, response.text
        assert response.json().get("status") == "awaiting_hitl", (
            f"a new human message must lift the rejection ban and surface the gate "
            f"again: {response.json()}"
        )
        assert CALLS == [], "the gate must still hold before the new decision"

    async def test_cross_resume_ban_derives_from_the_persisted_trace(self, client, users, stub_llm):
        """A tool rejected in a PREVIOUS resume stays banned for later ones.

        The ban is derived from the persisted trace events (not from the
        current decisions): resume 1 rejects `dangerous_action`, the run
        parks on `dangerous_other` (a NEW gate — it must surface to the
        owner); resume 2 approves `dangerous_other`, executes it, and the
        agent's re-attempt at `dangerous_action` is auto-rejected from the
        trace-derived ban."""
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
        )
        thread_id = await _start_gated_thread(client, users["a"]["headers"], parent)

        # Resume 1 — reject dangerous_action; the parent re-delegates and the
        # child parks on the OTHER gated tool (a NEW gate: must surface).
        stub_llm.script(
            assistant_text("Rejected — stopping."),
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_other.", "subagent_type": "child"},
                call_id="call_3",
            ),
            assistant_tool_call("dangerous_other", {"target": "beta"}, call_id="call_4"),
        )
        reject = await _reject(client, users["a"]["headers"], thread_id, GATED_CALL_ID)
        assert reject.status_code == 200, reject.text
        assert reject.json().get("status") == "awaiting_hitl", (
            f"a park on a NEW tool must surface to the owner: {reject.json()}"
        )

        # Resume 2 — approve dangerous_other; the re-attempt at the
        # TRACE-banned dangerous_action must be auto-rejected.
        stub_llm.script(
            assistant_text("Other done."),
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action again.", "subagent_type": "child"},
                call_id="call_5",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id="call_6"),
            assistant_text("Refused again — giving up."),
            assistant_text("Task complete."),
        )
        approve = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=users["a"]["headers"],
            json={"decisions": [{"tool_call_id": "call_4", "action": "approve"}]},
        )
        assert approve.status_code == 200, approve.text
        assert approve.json().get("status") != "awaiting_hitl", (
            f"the re-attempt at the trace-banned tool must be auto-rejected without "
            f"a new owner decision: {approve.json()}"
        )
        assert CALLS == ["other:beta"], (
            f"only the newly approved tool may execute: {CALLS}"
        )

    async def test_approving_a_previously_rejected_tool_un_bans_it(self, client, users, stub_llm):
        """In a MIXED park (a banned tool + a new one) the owner may approve
        both — the explicit approve un-bans the previously rejected tool and
        it executes."""
        CALLS.clear()
        child = await _import_gated_child(client, users["a"]["headers"])
        parent = await _import_orchestrator(client, users["a"]["headers"], child)
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call("dangerous_action", {"target": "alpha"}, call_id=GATED_CALL_ID),
        )
        thread_id = await _start_gated_thread(client, users["a"]["headers"], parent)

        # Resume 1 — reject dangerous_action; the parent re-delegates and the
        # child proposes BOTH tools in one message (mixed park).
        stub_llm.script(
            assistant_text("Rejected — stopping."),
            assistant_tool_call(
                "task",
                {"description": "Run both actions.", "subagent_type": "child"},
                call_id="call_3",
            ),
            assistant_tool_calls(
                ("dangerous_action", {"target": "alpha"}, "call_4"),
                ("dangerous_other", {"target": "beta"}, "call_5"),
            ),
        )
        reject = await _reject(client, users["a"]["headers"], thread_id, GATED_CALL_ID)
        assert reject.status_code == 200, reject.text
        assert reject.json().get("status") == "awaiting_hitl", (
            f"a mixed park (banned + new tool) must surface to the owner: {reject.json()}"
        )

        # Resume 2 — the owner approves BOTH: the previously rejected
        # dangerous_action is un-banned and executes alongside the new one.
        stub_llm.script(
            assistant_text("Both done."),
            assistant_text("Task complete."),
        )
        approve = await client.post(
            f"/api/v1/chat/{thread_id}",
            headers=users["a"]["headers"],
            json={
                "decisions": [
                    {"tool_call_id": "call_4", "action": "approve"},
                    {"tool_call_id": "call_5", "action": "approve"},
                ]
            },
        )
        assert approve.status_code == 200, approve.text
        assert approve.json().get("status") != "awaiting_hitl", approve.json()
        assert sorted(CALLS) == ["action:alpha", "other:beta"], (
            f"an explicit approve must un-ban the previously rejected tool: {CALLS}"
        )
