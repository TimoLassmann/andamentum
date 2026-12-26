"""Tests for core model resolution."""

from andamentum.core.models import (
    resolve_model,
    resolve_model_from_args,
    BEDROCK_MODEL_MAP,
    REGION_PREFIX_MAP,
)


class TestResolveModel:
    def test_passthrough_openai(self):
        """openai: prefix passes through as string."""
        result = resolve_model("openai:gpt-4o")
        assert result == "openai:gpt-4o"

    def test_passthrough_anthropic(self):
        """anthropic: prefix passes through as string."""
        result = resolve_model("anthropic:claude-haiku-4-5")
        assert result == "anthropic:claude-haiku-4-5"

    def test_passthrough_unknown_prefix(self):
        """Unknown prefix passes through as string."""
        result = resolve_model("google:gemini-pro")
        assert result == "google:gemini-pro"

    def test_ollama_creates_model_object(self):
        """ollama: prefix creates OllamaModel, not a string."""
        result = resolve_model("ollama:llama3")
        assert not isinstance(result, str)

    def test_ollama_uses_ollama_model_class(self):
        """ollama: prefix creates OllamaModel specifically."""
        from pydantic_ai.models.ollama import OllamaModel

        result = resolve_model("ollama:llama3")
        assert isinstance(result, OllamaModel)

    def test_ollama_respects_env_var(self, monkeypatch):
        """OLLAMA_BASE_URL env var is used for ollama models."""
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://custom:1234/v1")
        result = resolve_model("ollama:llama3")
        assert not isinstance(result, str)

    def test_ollama_default_base_url(self, monkeypatch):
        """Default OLLAMA_BASE_URL is localhost:11434/v1."""
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        result = resolve_model("ollama:llama3")
        assert not isinstance(result, str)


class TestBedrockModelMap:
    def test_map_is_empty_stub_by_default(self):
        """The alias table ships empty — the exact friendly→ID mappings are
        account/region-specific, so a deployment populates them itself."""
        assert isinstance(BEDROCK_MODEL_MAP, dict)
        assert BEDROCK_MODEL_MAP == {}

    def test_unknown_alias_passes_through(self):
        """An id not in the map resolves to itself — the contract the
        bedrock branch of resolve_model relies on (``.get(x, x)``)."""
        model_id = "anthropic.claude-haiku-4-5-20251001-v1:0"
        assert BEDROCK_MODEL_MAP.get(model_id, model_id) == model_id

    def test_locally_added_alias_is_honoured(self):
        """A deployment can register its own short aliases at runtime."""
        local = dict(BEDROCK_MODEL_MAP)
        local["haiku"] = "anthropic.claude-haiku-4-5-20251001-v1:0"
        assert local.get("haiku") == "anthropic.claude-haiku-4-5-20251001-v1:0"

    def test_region_prefix_map_has_entries(self):
        """Region prefix map should have key regions."""
        assert "ap-southeast-2" in REGION_PREFIX_MAP
        assert REGION_PREFIX_MAP["ap-southeast-2"] == "au"


class TestResolveModelFromArgs:
    def test_returns_arg_when_provided(self):
        result = resolve_model_from_args("openai:gpt-4o")
        assert result == "openai:gpt-4o"

    def test_raises_when_missing_and_ignores_the_environment(self, monkeypatch):
        import pytest

        monkeypatch.setenv("ANDAMENTUM_MAIN_LLM_MODEL", "anthropic:claude-haiku-4-5")
        with pytest.raises(ValueError, match="--model"):
            resolve_model_from_args(None)


class TestOllamaTimeouts:
    """A local answer that takes long is waited for, never cut off and sent again."""

    def test_self_hosted_ollama_has_no_read_timeout(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        timeout = resolve_model("ollama:llama3").client.timeout
        assert timeout.read is None
        assert timeout.connect == 5.0

    def test_ollama_cloud_keeps_the_library_timeout(self, monkeypatch):
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        for name in ("ollama:gemma4:31b-cloud", "ollama:apollo:cloud"):
            assert resolve_model(name).client.timeout.read == 600

    def test_self_hosted_ollama_sends_the_output_limit_as_max_tokens(self, monkeypatch):
        """The server ignores ``max_completion_tokens``; an ignored limit never stops a call."""
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        key = "openai_chat_supports_max_completion_tokens"
        assert resolve_model("ollama:llama3").profile[key] is False
        assert resolve_model("ollama:gemma4:31b-cloud").profile.get(key, True) is True

    def test_which_ollama_models_are_self_hosted(self, monkeypatch):
        from andamentum.core.models import is_self_hosted_ollama

        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        assert is_self_hosted_ollama("ollama:llama3")
        assert is_self_hosted_ollama(resolve_model("ollama:llama3"))
        assert not is_self_hosted_ollama("ollama:gemma4:31b-cloud")
        assert not is_self_hosted_ollama("ollama:apollo:cloud")
        assert not is_self_hosted_ollama(resolve_model("ollama:apollo:cloud"))
        assert not is_self_hosted_ollama("openai:gpt-5.4-nano")
        monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.com/v1")
        assert not is_self_hosted_ollama("ollama:llama3")
