"""Behavioral tests — GET /api/v1/threads/{id}/tool-calls (+ detail endpoint).

Acceptance criteria AC7 / AC9 (spec R4): executed tool calls surface as
lightweight rows with a result summary; the detail endpoint returns the full
result lazily via ``include_result=true``.
Entry point: the REAL chat chain (POST /chat) + the REAL threads routes.
"""

import pytest
import pytest_asyncio

from tests.behavioral.composable_mcp.conftest import assistant_text, assistant_tool_call
from tests.behavioral.conftest import (
    configure_llm_credentials,
    create_agent_yaml,
    create_thread,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


class _RunContext:
    """Import helper bundle for a completed (non-gated) run."""

    def __init__(self) -> None:
        self.client = None
        self.headers = None
        self.agent: str | None = None
        self.thread_id: str | None = None


@pytest_asyncio.fixture
async def completed_run(client, users, stub_llm) -> _RunContext:
    """A NON-gated tool call executed to completion, then queried via the
    tool-calls list/detail endpoints."""
    ctx = _RunContext()
    ctx.client = client
    ctx.headers = users["a"]["headers"]
    agent_name = f"tools-nongated-{__import__('uuid').uuid4().hex[:8]}"
    yaml_text = (
        f"name: {agent_name}\n"
        "model: stub-model\n"
        'system_prompt: "Completed run."\n'
        'tools: ["tests.behavioral.agents._hitl_gate_tools:dangerous_action"]\n'
        "hitl:\n"
        "  rules:\n"
        "    dangerous_action: false\n"
        "debug: false\n"
    )
    _, resp = await create_agent_yaml(client, ctx.headers, yaml_text, agent_name)
    assert resp.status_code == 201, resp.text
    ctx.agent = agent_name
    await configure_llm_credentials(client, ctx.headers)
    stub_llm.script(
        assistant_tool_call("dangerous_action", {"target": "beta"}, call_id="call_complete_1"),
        assistant_text("Executed."),
    )
    created = await create_thread(client, ctx.headers, agent_name)
    ctx.thread_id = created.json()["id"]
    response = await client.post(f"/api/v1/chat/{ctx.thread_id}", headers=ctx.headers, json={"message": "go"})
    assert response.status_code == 200, response.text
    return ctx


class TestToolCallsListEndpoint:
    async def test_completed_call_appears_with_result_summary(self, completed_run):
        """AC9 — a non-gated executed tool call is persisted as a completed
        row carrying name, args and a non-empty result summary."""
        ctx = completed_run
        response = await ctx.client.get(f"/api/v1/threads/{ctx.thread_id}/tool-calls", headers=ctx.headers)
        assert response.status_code == 200, response.text
        calls = response.json()
        assert isinstance(calls, list), calls
        gated = [c for c in calls if c.get("name") == "dangerous_action"]
        assert gated, f"the executed tool call must be listed: {calls}"
        row = gated[0]
        assert row.get("status") == "completed", row
        assert row.get("result_summary"), f"a result summary is expected: {row}"
        assert "tool_call_id" in row or "id" in row, row

    async def test_status_filter(self, completed_run):
        ctx = completed_run
        response = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls",
            headers=ctx.headers,
            params={"status": "completed"},
        )
        assert response.status_code == 200, response.text
        assert response.json(), "at least one completed call is expected"
        for row in response.json():
            assert row.get("status") == "completed", row

    async def test_limit_filter(self, completed_run):
        ctx = completed_run
        response = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls",
            headers=ctx.headers,
            params={"limit": 1},
        )
        assert response.status_code == 200, response.text
        assert len(response.json()) <= 1, response.json()

    async def test_unknown_thread_is_404(self, client, users):
        response = await client.get(
            "/api/v1/threads/00000000-0000-0000-0000-000000000000/tool-calls",
            headers=users["a"]["headers"],
        )
        assert response.status_code == 404, response.text

    async def test_foreign_thread_is_not_readable(self, completed_run, users):
        ctx = completed_run
        foreign = await ctx.client.get(f"/api/v1/threads/{ctx.thread_id}/tool-calls", headers=users["b"]["headers"])
        assert foreign.status_code == 404, foreign.text


class TestToolCallDetailEndpoint:
    async def test_include_result_returns_full_payload(self, completed_run):
        """AC7 — the detail endpoint with include_result=true carries the FULL
        result payload (the list endpoint only carries the summary)."""
        ctx = completed_run
        listing = await ctx.client.get(f"/api/v1/threads/{ctx.thread_id}/tool-calls", headers=ctx.headers)
        rows = [r for r in listing.json() if r.get("name") == "dangerous_action"]
        assert rows, listing.json()
        call_id = rows[0].get("tool_call_id") or rows[0].get("id")
        detail = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls/{call_id}",
            headers=ctx.headers,
            params={"include_result": "true"},
        )
        assert detail.status_code == 200, detail.text
        body = detail.json()
        assert body.get("result") is not None, f"include_result=true must carry the full result: {body}"
        summary = rows[0].get("result_summary") or ""
        result_text = body.get("result") if isinstance(body.get("result"), str) else str(body.get("result"))
        assert len(result_text) >= len(summary), (
            f"detail result {result_text!r} is shorter than its summary {summary!r}"
        )

    async def test_unknown_call_id_is_404(self, completed_run):
        ctx = completed_run
        response = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls/call_does_not_exist",
            headers=ctx.headers,
        )
        assert response.status_code == 404, response.text


class TestToolCallLegacyResultFallback:
    async def test_legacy_row_without_pointer_still_returns_result(self, completed_run):
        """AC7 fallback — a row predating the projection (no result_event_id)
        resolves its FULL result through the targeted turn scan."""
        import os

        import asyncpg

        ctx = completed_run
        listing = await ctx.client.get(f"/api/v1/threads/{ctx.thread_id}/tool-calls", headers=ctx.headers)
        rows = [r for r in listing.json() if r.get("name") == "dangerous_action"]
        call_id = rows[0]["tool_call_id"] if "tool_call_id" in rows[0] else rows[0]["id"]

        conn = await asyncpg.connect(os.environ["DATABASE_URL"])
        try:
            await conn.execute("UPDATE tool_calls SET result_event_id = NULL WHERE id::text = $1", call_id)
        finally:
            await conn.close()

        detail = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls/{call_id}",
            headers=ctx.headers,
            params={"include_result": "true"},
        )
        assert detail.status_code == 200, detail.text
        assert detail.json().get("result"), detail.json()


class TestToolCallLegacyTurnFallback:
    """Turns predating the tool_calls projection carry their calls in the
    trace ONLY: the drill-down list and its detail click must both resolve
    through lazy trace reads (never a 404 / empty drill-down)."""

    @pytest_asyncio.fixture
    async def legacy_turn(self, completed_run) -> _RunContext:
        """Delete the tool_calls rows of a completed run: its turn now reads
        as a legacy one (history predating the projection)."""
        import os

        import asyncpg

        ctx = completed_run
        listing = await ctx.client.get(f"/api/v1/threads/{ctx.thread_id}/tool-calls", headers=ctx.headers)
        rows = listing.json()
        assert rows, listing.json()
        ctx.turn_id = rows[0]["turn_id"]
        ctx.call_id = rows[0]["tool_call_id"] if "tool_call_id" in rows[0] else rows[0]["id"]
        conn = await asyncpg.connect(os.environ["DATABASE_URL"])
        try:
            await conn.execute("DELETE FROM tool_calls WHERE thread_id::text = $1", ctx.thread_id)
        finally:
            await conn.close()
        return ctx

    async def test_turn_scoped_list_derives_rows_from_trace(self, legacy_turn):
        ctx = legacy_turn
        response = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls",
            headers=ctx.headers,
            params={"turn_id": ctx.turn_id},
        )
        assert response.status_code == 200, response.text
        rows = response.json()
        assert rows, "the legacy turn must expose its calls through the trace fallback"
        row = next(r for r in rows if r["name"] == "dangerous_action")
        assert row["status"] == "completed"
        assert row["args"] == {"target": "beta"}, row
        assert row["result_summary"], row

    async def test_detail_click_on_legacy_call_returns_full_result(self, legacy_turn):
        ctx = legacy_turn
        detail = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls/{ctx.call_id}",
            headers=ctx.headers,
            params={"include_result": "true"},
        )
        assert detail.status_code == 200, detail.text
        body = detail.json()
        assert body.get("result"), f"the legacy detail must carry the full result: {body}"
        assert body.get("name") == "dangerous_action", body

    async def test_unknown_legacy_call_id_still_404(self, legacy_turn):
        ctx = legacy_turn
        response = await ctx.client.get(
            f"/api/v1/threads/{ctx.thread_id}/tool-calls/call_does_not_exist",
            headers=ctx.headers,
        )
        assert response.status_code == 404, response.text
