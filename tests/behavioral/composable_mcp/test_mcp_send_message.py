"""Behavioral tests — the MCP ``composable_threads_send_message`` tool.

Entry point: authenticated ``tools/call`` against the REAL mounted
streamable-HTTP MCP server. Pinned behavior:

* Sending a message to an OWNED thread continues the existing conversation
  (the same thread, a new turn, the checkpointed graph state restored) and
  returns that turn's final AI Message.
* Ownership follows the per-user thread repository (RLS): a foreign user's
  thread is not found.
* An empty message is rejected (the turn contract: message, HITL fields or
  attachments).
"""

import pytest

from tests.behavioral.composable_mcp.conftest import assistant_text, call_mcp_tool
from tests.behavioral.conftest import configure_llm_credentials

pytestmark = pytest.mark.asyncio(loop_scope="session")

BUILTIN_NAME = "composable-ai-assistant"


class TestMcpSendMessage:
    async def test_send_message_continues_the_same_thread(self, mcp_base_url, client, users, stub_llm):
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(assistant_text("First reply."))

        first = await call_mcp_tool(
            mcp_base_url,
            users["a"]["headers"],
            "composable_agents_run",
            {"agent_name": BUILTIN_NAME, "message": "hello"},
        )
        assert first["ok"], f"one-shot run failed: {first}"
        thread_id = first["result"]["thread_id"]

        stub_llm.script(assistant_text("Second reply."))
        second = await call_mcp_tool(
            mcp_base_url,
            users["a"]["headers"],
            "composable_threads_send_message",
            {"thread_id": thread_id, "message": "follow up"},
        )
        assert second["ok"], f"MCP send failed: {second}"
        payload = second["result"]
        assert payload.get("thread_id") == thread_id, "the continuation must stay on the same thread"
        assert payload.get("message", {}).get("content") == "Second reply.", (
            f"the continued turn must reach the second scripted reply: {payload}"
        )

    async def test_foreign_thread_send_is_not_authorized(self, mcp_base_url, client, users, stub_llm):
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(assistant_text("First reply."))

        first = await call_mcp_tool(
            mcp_base_url,
            users["a"]["headers"],
            "composable_agents_run",
            {"agent_name": BUILTIN_NAME, "message": "hello"},
        )
        thread_id = first["result"]["thread_id"]

        foreign = await call_mcp_tool(
            mcp_base_url,
            users["b"]["headers"],
            "composable_threads_send_message",
            {"thread_id": thread_id, "message": "intrude"},
        )
        assert not foreign["ok"], "a foreign user must not send to another user's thread"

    async def test_empty_message_is_rejected(self, mcp_base_url, client, users, stub_llm):
        await configure_llm_credentials(client, users["a"]["headers"])
        stub_llm.script(assistant_text("First reply."))

        first = await call_mcp_tool(
            mcp_base_url,
            users["a"]["headers"],
            "composable_agents_run",
            {"agent_name": BUILTIN_NAME, "message": "hello"},
        )
        thread_id = first["result"]["thread_id"]

        empty = await call_mcp_tool(
            mcp_base_url,
            users["a"]["headers"],
            "composable_threads_send_message",
            {"thread_id": thread_id, "message": ""},
        )
        assert not empty["ok"], "an empty message must be rejected, never a silent no-op turn"
