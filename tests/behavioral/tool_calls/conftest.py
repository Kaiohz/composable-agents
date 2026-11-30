"""Behavioral fixtures for the tool_calls / hitl_decisions suite.

Reuses the shared ``client`` / ``users`` / ``stub_llm`` fixtures of
``tests/behavioral/conftest.py`` (REAL app + testcontainers Postgres + MinIO +
stubbed LLM HTTP boundary). Helpers import the gated tool module shared with
the agents suite.
"""

import uuid

from tests.behavioral.composable_mcp.conftest import assistant_text, assistant_tool_call
from tests.behavioral.conftest import create_agent_yaml, create_thread

GATED_TOOL_PATH = "tests.behavioral.agents._hitl_gate_tools:dangerous_action"
GATED_TOOL_NAME = "dangerous_action"


def _unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


class GateHelpers:
    """Shared import + park helpers for the gated-tool suites."""

    @staticmethod
    async def import_mixed_gated_agent(client, headers) -> str:
        """An agent with BOTH gated tools (mixed park: 2 parallel calls)."""
        name = _unique("gate-mixed")
        yaml_text = (
            f"name: {name}\n"
            "model: stub-model\n"
            'system_prompt: "Mixed gated agent."\n'
            'tools: ["tests.behavioral.agents._hitl_gate_tools:dangerous_action",'
            ' "tests.behavioral.agents._hitl_gate_tools:dangerous_other"]\n'
            "hitl:\n"
            "  rules:\n"
            f"    {GATED_TOOL_NAME}: true\n"
            "    dangerous_other: true\n"
            "debug: false\n"
        )
        _, resp = await create_agent_yaml(client, headers, yaml_text, name)
        assert resp.status_code == 201, f"mixed gated agent import failed: {resp.text}"
        return name

    @staticmethod
    async def import_ungated_tool_agent(client, headers) -> str:
        """An agent WITH the tool (execution happens, no HITL park)."""
        name = _unique("tools-nogate")
        yaml_text = (
            f"name: {name}\n"
            "model: stub-model\n"
            'system_prompt: "Ungated tool agent."\n'
            f'tools: ["{GATED_TOOL_PATH}"]\n'
            "hitl:\n"
            "  rules:\n"
            f"    {GATED_TOOL_NAME}: false\n"
            "debug: false\n"
        )
        _, resp = await create_agent_yaml(client, headers, yaml_text, name)
        assert resp.status_code == 201, f"ungated tool agent import failed: {resp.text}"
        return name

    @staticmethod
    async def import_non_gated_reasoning_agent(client, headers) -> str:
        """An agent WITHOUT HITL gates (for reasoning/slimming runs)."""
        name = _unique("reasoning")
        yaml_text = (
            f"name: {name}\n"
            "model: stub-model\n"
            'system_prompt: "Reasoning agent without gates."\n'
            "tools: []\n"
            "debug: false\n"
        )
        _, resp = await create_agent_yaml(client, headers, yaml_text, name)
        assert resp.status_code == 201, f"reasoning agent import failed: {resp.text}"
        return name

    @staticmethod
    async def import_root_gated_agent(client, headers) -> str:
        """An agent whose own ``dangerous_action`` tool is HITL-gated."""
        name = _unique("gate-root")
        yaml_text = (
            f"name: {name}\n"
            "model: stub-model\n"
            'system_prompt: "Root gated agent."\n'
            f'tools: ["{GATED_TOOL_PATH}"]\n'
            "hitl:\n"
            "  rules:\n"
            f"    {GATED_TOOL_NAME}: true\n"
            "debug: false\n"
        )
        _, resp = await create_agent_yaml(client, headers, yaml_text, name)
        assert resp.status_code == 201, f"root gated agent import failed: {resp.text}"
        return name

    @staticmethod
    async def import_gated_child(client, headers) -> str:
        child = _unique("gate-child")
        yaml_text = (
            f"name: {child}\n"
            "model: stub-model\n"
            'system_prompt: "Child."\n'
            f'tools: ["{GATED_TOOL_PATH}"]\n'
            "hitl:\n"
            "  rules:\n"
            f"    {GATED_TOOL_NAME}: true\n"
            "debug: false\n"
        )
        _, resp = await create_agent_yaml(client, headers, yaml_text, child)
        assert resp.status_code == 201, f"gated child import failed: {resp.text}"
        return child

    @staticmethod
    async def import_orchestrator(client, headers, child: str, task_gated: bool = False) -> str:
        parent = _unique("gate-parent")
        rules = f"    {GATED_TOOL_NAME}: true\n    task: {str(task_gated).lower()}\n"
        yaml_text = (
            f"name: {parent}\n"
            "model: stub-model\n"
            'system_prompt: "Parent."\n'
            "tools: []\n"
            "subagents:\n"
            "  - name: child\n"
            "    description: Runs the gated action.\n"
            f"    agent_ref: {child}\n"
            "hitl:\n"
            "  rules:\n"
            + rules
            + "debug: false\n"
        )
        _, resp = await create_agent_yaml(client, headers, yaml_text, parent)
        assert resp.status_code == 201, f"parent import failed: {resp.text}"
        return parent

    @staticmethod
    def scripted_subagent_park(call_id: str = "call_2") -> list[dict]:
        """The scripted LLM sequence that parks on the SUBAGENT gate."""
        return [
            assistant_tool_call(
                "task",
                {"description": "Run dangerous_action on target alpha.", "subagent_type": "child"},
                call_id="call_1",
            ),
            assistant_tool_call(GATED_TOOL_NAME, {"target": "alpha"}, call_id=call_id),
            assistant_text("Action done."),
            assistant_text("Task complete."),
        ]
