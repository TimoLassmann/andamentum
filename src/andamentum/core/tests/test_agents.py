"""Tests for core agent runner with PromptedOutput fallback."""

import pytest
from pydantic import BaseModel, Field

from andamentum.core.agents import AgentDefinition, AgentRunner


class SimpleOutput(BaseModel):
    """Test output model."""

    answer: str = Field(description="The answer")
    confidence: float = Field(description="0-1 confidence")


TEST_DEFN = AgentDefinition(
    name="test_agent",
    prompt="You are a test agent. Answer concisely.",
    output_model=SimpleOutput,
    retries=1,
    output_retries=1,
)


class TestAgentDefinition:
    def test_frozen(self):
        """AgentDefinition is immutable."""
        with pytest.raises(AttributeError):
            TEST_DEFN.name = "changed"  # type: ignore[misc]

    def test_fields(self):
        """All fields are accessible."""
        assert TEST_DEFN.name == "test_agent"
        assert TEST_DEFN.output_model is SimpleOutput
        assert TEST_DEFN.retries == 1
        assert TEST_DEFN.output_retries == 1

    def test_defaults(self):
        """Default retries are 3 and 5."""
        defn = AgentDefinition(
            name="default_test",
            prompt="test",
            output_model=SimpleOutput,
        )
        assert defn.retries == 3
        assert defn.output_retries == 5


class TestAgentRunner:
    def test_init_with_string_model(self):
        """Runner accepts a model string."""
        runner = AgentRunner(model="openai:gpt-4o")
        assert runner.model == "openai:gpt-4o"  # passthrough

    def test_init_resolves_model(self):
        """Runner resolves ollama: prefix."""
        runner = AgentRunner(model="ollama:llama3")
        assert not isinstance(runner.model, str)

    def test_cache_starts_empty(self):
        """Cache is empty on init."""
        runner = AgentRunner(model="openai:gpt-4o")
        assert len(runner._cache) == 0

    def test_clear_cache(self):
        """clear_cache empties the cache."""
        runner = AgentRunner(model="openai:gpt-4o")
        runner._cache["test"] = "value"
        runner.clear_cache()
        assert len(runner._cache) == 0

    def test_is_local_true_for_ollama_string(self):
        runner = AgentRunner(model="ollama:llama3")
        assert runner.is_local is True

    def test_is_local_false_for_openai_string(self):
        runner = AgentRunner(model="openai:gpt-4o")
        assert runner.is_local is False

    def test_is_local_false_for_anthropic_string(self):
        runner = AgentRunner(model="anthropic:claude-haiku-4-5")
        assert runner.is_local is False


async def test_run_agent_with_usage_returns_output_and_real_usage():
    """Runs a real pydantic-ai Agent on its built-in test model (no network)."""
    from pydantic_ai.models.test import TestModel

    from andamentum.core.agents import run_agent_with_fallback, run_agent_with_usage

    output, usage = await run_agent_with_usage(
        TestModel(),
        instructions="Answer.",
        output_type=SimpleOutput,
        user_message="Question?",
    )
    assert isinstance(output, SimpleOutput)
    assert usage.requests >= 1 and usage.input_tokens > 0 and usage.output_tokens > 0
    plain = await run_agent_with_fallback(
        TestModel(),
        instructions="Answer.",
        output_type=SimpleOutput,
        user_message="Question?",
    )
    assert isinstance(plain, SimpleOutput)


def _ollama_model(name: str, *, answer: str, sent: list[dict]):
    """An OllamaModel whose server is a stub that records each request body."""
    import json

    import httpx
    from openai import AsyncOpenAI
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.providers.ollama import OllamaProvider

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": name,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 7,
                    "total_tokens": 12,
                },
            },
        )

    client = AsyncOpenAI(
        base_url="http://localhost:11434/v1",
        api_key="x",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    )
    return OllamaModel(model_name=name, provider=OllamaProvider(openai_client=client))


class TestTemperatureSettings:
    def test_a_server_that_refuses_sampling_settings_gets_none(self):
        from types import SimpleNamespace

        from andamentum.core.agents import temperature_settings

        refuses = SimpleNamespace(
            profile={"anthropic_disallows_sampling_settings": True}
        )
        accepts = SimpleNamespace(profile={})
        assert temperature_settings(0.0, model=refuses) == {}
        assert temperature_settings(0.0, model=accepts) == {"temperature": 0.0}
        assert temperature_settings(0.7, model="openai:gpt-5.4-nano") == {
            "temperature": 0.7
        }
        assert temperature_settings(None, model=accepts) == {}


class TestStructuredOutput:
    async def test_self_hosted_ollama_gets_a_server_enforced_schema_in_one_request(
        self, monkeypatch
    ):
        from andamentum.core.agents import run_agent_with_usage

        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        sent: list[dict] = []
        model = _ollama_model(
            "apollo", answer='{"answer": "eight", "confidence": 0.9}', sent=sent
        )
        output, usage = await run_agent_with_usage(
            model,
            instructions="Answer.",
            output_type=SimpleOutput,
            user_message="How many legs does a spider have?",
        )
        assert output == SimpleOutput(answer="eight", confidence=0.9)
        assert len(sent) == 1 and usage.requests == 1
        assert sent[0]["response_format"]["type"] == "json_schema"
        assert "tools" not in sent[0]

    def test_other_models_keep_the_tool_call(self, monkeypatch):
        from andamentum.core.agents import structured_output

        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        assert structured_output("openai:gpt-5.4-nano", SimpleOutput) is SimpleOutput
        assert (
            structured_output("ollama:gemma4:31b-cloud", SimpleOutput) is SimpleOutput
        )
        assert structured_output("ollama:apollo:cloud", SimpleOutput) is SimpleOutput
        native = structured_output("ollama:apollo", SimpleOutput)
        assert type(native).__name__ == "NativeOutput"

    def test_a_server_that_enforces_a_schema_gets_the_schema(self, monkeypatch):
        """The profile decides for a server that is not Ollama, not the name."""
        from types import SimpleNamespace

        from andamentum.core.agents import structured_output

        enforcing = SimpleNamespace(profile={"supports_json_schema_output": True})
        plain = SimpleNamespace(profile={"supports_json_schema_output": False})
        no_profile = SimpleNamespace()
        assert (
            type(structured_output(enforcing, SimpleOutput)).__name__ == "NativeOutput"
        )
        assert structured_output(plain, SimpleOutput) is SimpleOutput
        assert structured_output(no_profile, SimpleOutput) is SimpleOutput

    def test_claude_on_bedrock_gets_the_schema(self, monkeypatch):
        """Sonnet 5.5 refuses a forced tool call; the schema is the way in."""
        from andamentum.core.agents import structured_output

        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        native = structured_output("bedrock:anthropic.claude-sonnet-5-5", SimpleOutput)
        assert type(native).__name__ == "NativeOutput"

    def test_every_claude_on_bedrock_gets_the_schema_no_temperature_and_a_long_timeout(
        self, monkeypatch
    ):
        """The library table is wrong for Opus 5.5 and Haiku 5.5; the server
        was measured. A whole-document call outlasts the botocore default."""
        from andamentum.core.agents import structured_output, temperature_settings
        from typing import Any

        from andamentum.core.models import BEDROCK_READ_TIMEOUT, resolve_model

        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        for name in ("opus-5-5", "haiku-5-5", "sonnet-5-5"):
            model: Any = resolve_model(f"bedrock:anthropic.claude-{name}")
            for tools in (False, True):
                out = structured_output(model, SimpleOutput, function_tools=tools)
                assert type(out).__name__ == "NativeOutput", name
            assert temperature_settings(0.0, model=model) == {}, name
            assert model.client.meta.config.read_timeout == BEDROCK_READ_TIMEOUT

    def test_self_hosted_ollama_with_function_tools_keeps_the_tool_call(
        self, monkeypatch
    ):
        from andamentum.core.agents import structured_output

        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        model = _ollama_model("apollo", answer="{}", sent=[])
        assert type(structured_output(model, SimpleOutput)).__name__ == "NativeOutput"
        assert (
            structured_output(model, SimpleOutput, function_tools=True) is SimpleOutput
        )


# ── run_text: the one plain-text call ────────────────────────────────────


class TestRunText:
    async def test_returns_the_text_and_the_usage(self):
        from andamentum.core.agents import TextResult, run_text
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(lambda instructions, prompt: "  Apollo landed.\n")
        result = await run_text(
            "What did Apollo do?", model=stub.model, instructions="Answer briefly."
        )
        assert isinstance(result, TextResult)
        assert result.text == "  Apollo landed.\n"  # as the model wrote it
        assert result.requests == 1
        assert result.input_tokens > 0 and result.output_tokens > 0
        assert result.seconds >= 0
        assert stub.calls == [("Answer briefly.", "What did Apollo do?")]
        assert not (stub.settings[0] or {}).get("max_tokens")

    async def test_max_tokens_is_sent_to_the_model(self):
        from andamentum.core.agents import run_text
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(lambda instructions, prompt: "ok")
        await run_text("q", model=stub.model, instructions="i", max_tokens=321)
        assert (stub.settings[0] or {}).get("max_tokens") == 321

    async def test_the_thinking_level_is_sent_with_the_output_limit(self, monkeypatch):
        from andamentum.core import agents
        from andamentum.core.tests._text_stub import TextStub

        # The stub is not an Ollama or OpenAI model; stand in for one that reads it.
        monkeypatch.setattr(
            agents,
            "thinking_settings",
            lambda level, *, model: {"openai_reasoning_effort": level} if level else {},
        )
        stub = TextStub(lambda instructions, prompt: "ok")
        await agents.run_text(
            "q", model=stub.model, instructions="i", max_tokens=321, thinking="none"
        )
        await agents.run_text("q", model=stub.model, instructions="i", thinking="low")
        await agents.run_text("q", model=stub.model, instructions="i")
        assert stub.settings[0] == {"openai_reasoning_effort": "none", "max_tokens": 321}
        assert stub.settings[1] == {"openai_reasoning_effort": "low"}
        assert not stub.settings[2]

    async def test_a_model_that_does_not_read_a_thinking_level_gets_none(self):
        from andamentum.core.agents import run_text
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(lambda instructions, prompt: "ok")
        await run_text("q", model=stub.model, instructions="i", thinking="none")
        assert not stub.settings[0]

    async def test_an_answer_cut_at_the_output_limit_raises(self):
        from andamentum.core import CoreError
        from andamentum.core.agents import TextCutError, run_text
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(
            lambda instructions, prompt: "SaltLog is a", finish_reason="length"
        )
        with pytest.raises(TextCutError, match="50 tokens") as caught:
            await run_text("q", model=stub.model, instructions="i", max_tokens=50)
        assert isinstance(caught.value, CoreError)
        assert len(stub.calls) == 1  # no second request

    async def test_a_cut_before_any_text_raises_the_same_error(self):
        from andamentum.core.agents import TextCutError, run_text
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(lambda instructions, prompt: "", finish_reason="length")
        with pytest.raises(TextCutError, match="before it wrote any text"):
            await run_text("q", model=stub.model, instructions="i")
        assert len(stub.calls) == 1

    async def test_an_empty_answer_that_was_not_cut_is_another_error(self):
        from pydantic_ai.exceptions import UnexpectedModelBehavior

        from andamentum.core.agents import TextCutError, run_text
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(lambda instructions, prompt: "")
        with pytest.raises(UnexpectedModelBehavior) as caught:
            await run_text("q", model=stub.model, instructions="i")
        assert not isinstance(caught.value, TextCutError)
        assert len(stub.calls) == 1  # no retry

    async def test_an_error_of_the_model_is_raised_as_it_is(self):
        from andamentum.core.agents import run_text
        from andamentum.core.tests._text_stub import TextStub

        def boom(instructions: str, prompt: str) -> str:
            raise RuntimeError("server gone")

        with pytest.raises(RuntimeError, match="server gone"):
            await run_text("q", model=TextStub(boom).model, instructions="i")

    async def test_a_model_id_is_resolved_once(self, monkeypatch):
        from andamentum.core import agents, models
        from andamentum.core.tests._text_stub import TextStub

        stub = TextStub(lambda instructions, prompt: "ok")
        resolved: list[str] = []

        def fake_resolve(model: str):
            resolved.append(model)
            return stub.model

        monkeypatch.setattr(models, "resolve_model", fake_resolve)
        monkeypatch.setattr(agents, "_TEXT_MODELS", {})
        for _ in range(3):
            result = await agents.run_text("q", model="stub:apollo", instructions="i")
            assert result.text == "ok"
        await agents.run_text("q", model="stub:saltlog", instructions="i")
        assert resolved == ["stub:apollo", "stub:saltlog"]
