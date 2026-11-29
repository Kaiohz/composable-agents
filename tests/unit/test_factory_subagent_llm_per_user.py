"""Tests for per-user LLM credentials on SUB-AGENT models in the factory.

Regression suite for the sub-agent spawn failure: ``_resolve_subagents``
passed the sub-agent's legacy model STRING to deepagents, which then built the
chat model without the user's credentials and raised
``TypeError("Could not resolve authentication method...")`` at spawn time.
Sub-agent models must now go through the SAME per-user credential path as the
top-level agent (spec §C RUNTIME-003/004).

The deepagents ``create_deep_agent`` boundary is mocked so no real LLM is
built.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_openai import ChatOpenAI

from src.domain.entities.agent_config import AgentConfig, SubAgentConfig
from src.domain.entities.model_metadata import ModelMetadata
from src.domain.errors.llm import LlmNotConfiguredError
from src.infrastructure.database.rls_context import current_user_id
from src.infrastructure.deepagent.factory import (
    _resolve_referenced_subagent,
    _resolve_subagent_model,
    create_agent_from_config,
)


def _captured_subagents(mock_create: MagicMock) -> Any:
    """Return the ``subagents`` kwarg passed to ``create_deep_agent``."""
    return mock_create.call_args.kwargs["subagents"]


def _model_resolver(provider_model: str = "z-ai/glm-5.3-flash:nitro") -> AsyncMock:
    async def resolve(_model_ref: Any) -> ModelMetadata:
        return ModelMetadata(name="Sub model", provider_model=provider_model)

    return resolve


def _ref_config(model_ref: str | None = None, model: str | None = None) -> AgentConfig:
    """A referenced agent config: catalog identity or legacy string."""
    update: dict[str, Any] = {"name": "child"}
    if model_ref is not None:
        update["model_ref"] = model_ref
    if model is not None:
        update["model"] = model
    return AgentConfig(**update)


class TestReferencedSubagentModel:
    """``agent_ref`` sub-agents resolve per-user ChatOpenAI instances."""

    async def test_ref_model_ref_resolves_catalog_identity_with_credentials(self):
        ref = _ref_config(model_ref="99e95866-46c0-4721-81dd-f059ad62480f")

        async def config_resolver(_name: str) -> AgentConfig:
            return ref

        token = current_user_id.set("u1")
        try:
            resolver = AsyncMock(return_value=("https://litellm.example/v1", "sk-sub"))
            spec = await _resolve_referenced_subagent(
                SubAgentConfig(name="sub", description="child", agent_ref="child"),
                None,
                config_resolver,
                None,
                resolver,
                _model_resolver(),
            )
            model = spec["model"]
            assert isinstance(model, ChatOpenAI)
            assert model.model == "z-ai/glm-5.3-flash:nitro"
            assert model.openai_api_base == "https://litellm.example/v1"
            assert model.openai_api_key.get_secret_value() == "sk-sub"
        finally:
            current_user_id.reset(token)

    async def test_sa_model_string_overrides_ref_identity(self):
        ref = _ref_config(model_ref="99e95866-46c0-4721-81dd-f059ad62480f")

        async def config_resolver(_name: str) -> AgentConfig:
            return ref

        token = current_user_id.set("u1")
        try:
            resolver = AsyncMock(return_value=("https://litellm.example/v1", "sk-sub"))
            spec = await _resolve_referenced_subagent(
                SubAgentConfig(name="sub", description="child", agent_ref="child", model="openai:gpt-4o"),
                None,
                config_resolver,
                None,
                resolver,
                _model_resolver(),
            )
            assert isinstance(spec["model"], ChatOpenAI)
            assert spec["model"].model == "openai:gpt-4o"
        finally:
            current_user_id.reset(token)

    async def test_ref_legacy_model_string_used_when_no_model_ref(self):
        ref = _ref_config(model="legacy-model-string")

        async def config_resolver(_name: str) -> AgentConfig:
            return ref

        token = current_user_id.set("u1")
        try:
            resolver = AsyncMock(return_value=("https://litellm.example/v1", "sk-sub"))
            spec = await _resolve_referenced_subagent(
                SubAgentConfig(name="sub", description="child", agent_ref="child"),
                None,
                config_resolver,
                None,
                resolver,
                None,
            )
            assert isinstance(spec["model"], ChatOpenAI)
            assert spec["model"].model == "legacy-model-string"
        finally:
            current_user_id.reset(token)


class TestInlineSubagentModel:
    """Inline (non-referenced) sub-agents resolve per-user instances too."""

    async def test_inline_sa_model_builds_instance(self):
        sa = SubAgentConfig(name="sub", description="child", model="openai:gpt-4o-mini")
        token = current_user_id.set("u1")
        try:
            resolver = AsyncMock(return_value=("https://litellm.example/v1", "sk-sub"))
            model = await _resolve_subagent_model(sa, None, resolver, None)
            assert isinstance(model, ChatOpenAI)
            assert model.model == "openai:gpt-4o-mini"
            assert model.streaming is True
            assert model.stream_usage is True
        finally:
            current_user_id.reset(token)


class TestSubagentEnvFallback:
    """Without user context or resolver, the identity string is kept."""

    async def test_no_user_contextvar_keeps_ref_legacy_string(self):
        ref = _ref_config(model="legacy-model-string")

        model = await _resolve_subagent_model(SubAgentConfig(name="sub", description="child"), ref, AsyncMock(), None)
        assert model == "legacy-model-string"

    async def test_no_resolver_keeps_identity_string(self):
        ref = _ref_config(model_ref="99e95866-46c0-4721-81dd-f059ad62480f")
        token = current_user_id.set("u1")
        try:
            model = await _resolve_subagent_model(
                SubAgentConfig(name="sub", description="child"), ref, None, _model_resolver()
            )
            assert model == "z-ai/glm-5.3-flash:nitro"
        finally:
            current_user_id.reset(token)

    async def test_no_model_anywhere_returns_none(self):
        model = await _resolve_subagent_model(SubAgentConfig(name="sub", description="child"), None, AsyncMock(), None)
        assert model is None


class TestSubagentLlmNotConfigured:
    """A set user without configured LLM settings fails fast."""

    async def test_resolver_returns_none_raises_llm_not_configured(self):
        sa = SubAgentConfig(name="sub", description="child", model="openai:gpt-4o")
        token = current_user_id.set("u1")
        try:
            resolver = AsyncMock(return_value=None)
            with pytest.raises(LlmNotConfiguredError):
                await _resolve_subagent_model(sa, None, resolver, None)
        finally:
            current_user_id.reset(token)


class TestFactorySubagentWiring:
    """End-to-end through ``create_agent_from_config``: the sub-agent spec
    carries a per-user instance, never a bare string."""

    @patch("src.infrastructure.deepagent.factory.create_deep_agent")
    async def test_referenced_subagent_gets_instance_not_string(self, mock_create):
        mock_create.return_value = MagicMock()
        ref = _ref_config(model_ref="99e95866-46c0-4721-81dd-f059ad62480f")

        async def config_resolver(_name: str) -> AgentConfig:
            return ref

        config = AgentConfig(
            name="orchestrator",
            subagents=[SubAgentConfig(name="signal-scout", description="Scout", agent_ref="child")],
        )
        token = current_user_id.set("u1")
        try:
            resolver = AsyncMock(return_value=("https://litellm.example/v1", "sk-sub"))
            await create_agent_from_config(
                config,
                config_resolver=config_resolver,
                llm_credentials_resolver=resolver,
                model_resolver=_model_resolver(),
            )

            subagents = _captured_subagents(mock_create)
            assert len(subagents) == 1
            model = subagents[0]["model"]
            assert isinstance(model, ChatOpenAI)
            assert model.model == "z-ai/glm-5.3-flash:nitro"
            assert model.openai_api_key.get_secret_value() == "sk-sub"
        finally:
            current_user_id.reset(token)
