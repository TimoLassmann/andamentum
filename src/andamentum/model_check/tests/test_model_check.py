"""model_check against a stub Ollama server: no model runs."""

from __future__ import annotations

import json

import httpx
import pytest

from andamentum.model_check import check_model
from andamentum.model_check import cli


def _stub(monkeypatch, *, content: str, reasoning: str = "", sent: list[dict]):
    from openai import AsyncOpenAI
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.providers.ollama import OllamaProvider

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning"] = reasoning
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "apollo",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59},
            },
        )

    def resolve(model: str):
        client = AsyncOpenAI(
            base_url="http://localhost:11434/v1",
            api_key="x",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
        )
        return OllamaModel(model_name="apollo", provider=OllamaProvider(openai_client=client))

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setattr("andamentum.core.models.resolve_model", resolve)


async def test_a_model_that_behaves_has_no_problems(monkeypatch):
    sent: list[dict] = []
    _stub(monkeypatch, content='{"sentences": [2, 5]}', sent=sent)
    result = await check_model("ollama:apollo")
    assert result.problems == []
    assert result.output_mode == "schema enforced by the server"
    assert [(m.thinking, m.requests, m.correct) for m in result.modes] == [
        ("default", 1, True),
        ("off", 1, True),
    ]
    assert "reasoning_effort" not in sent[0]
    assert sent[1]["reasoning_effort"] == "none"


async def test_a_wrong_answer_and_ignored_thinking_off_are_problems(monkeypatch):
    sent: list[dict] = []
    _stub(monkeypatch, content='{"sentences": [2]}', reasoning="Let me think.", sent=sent)
    result = await check_model("ollama:apollo")
    assert any("wrong answer" in p for p in result.problems)
    assert any("thinking off is not obeyed" in p for p in result.problems)


def test_the_command_exits_1_on_problems_and_writes_only_to_out(monkeypatch, tmp_path):
    _stub(monkeypatch, content='{"sentences": [1]}', sent=[])
    out = tmp_path / "check.json"
    assert cli.main(["--model", "ollama:apollo", "--json", "-o", str(out)]) == 1
    assert json.loads(out.read_text())["problems"]


def test_the_command_needs_a_model():
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
