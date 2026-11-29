"""Unit tests — a referenced subagent inherits the referenced agent's HITL rules.

deepagents supports a per-subagent ``interrupt_on`` spec
(deepagents/middleware/subagents.py: ``interrupt_on`` on each subagent spec
wires a HumanInTheLoopMiddleware into that subagent). The factory resolved
the main agent's ``hitl`` rules (``_resolve_interrupt_on``) but dropped the
referenced agent's rules when building a subagent spec: the gates fired only
when the agent ran standalone, and were silently lost when it ran as a
subagent. The referenced subagent spec must carry ``interrupt_on``.
"""

from unittest.mock import AsyncMock

from src.domain.entities.agent_config import AgentConfig, HITLConfig, InterruptRule, SubAgentConfig
from src.infrastructure.deepagent.factory import _resolve_referenced_subagent


def _config_resolver(ref: AgentConfig):
    async def resolve(_name: str) -> AgentConfig:
        return ref

    return resolve


class TestReferencedSubagentInterruptOn:
    async def test_referenced_agent_hitl_rules_become_the_spec_interrupt_on(self):
        ref = AgentConfig(
            name="child",
            hitl=HITLConfig(
                rules={
                    "delete_campaign": True,
                    "create_campaign": InterruptRule(allowed_decisions=["approve", "reject"]),
                }
            ),
        )

        spec = await _resolve_referenced_subagent(
            SubAgentConfig(name="sub", description="child", agent_ref="child"),
            AsyncMock(),
            _config_resolver(ref),
        )

        assert spec["interrupt_on"] == {
            "delete_campaign": True,
            "create_campaign": {"allowed_decisions": ["approve", "reject"]},
        }, "the referenced agent's HITL rules must gate the subagent spec"

    async def test_referenced_agent_without_hitl_leaves_the_spec_ungated(self):
        ref = AgentConfig(name="child")

        spec = await _resolve_referenced_subagent(
            SubAgentConfig(name="sub", description="child", agent_ref="child"),
            AsyncMock(),
            _config_resolver(ref),
        )

        assert "interrupt_on" not in spec, "no rules on the referenced agent means no gate to wire"
