"""One small job with a known answer, sent the way andamentum sends every call."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel

INSTRUCTIONS = (
    "You are given numbered sentences. Return the numbers of the sentences that "
    "report a measured number, in order."
)
JOB = "\n".join(
    [
        "1. Apollo Labs studies salt in river water.",
        "2. The mean salinity at the SaltLog site was 4.2 grams per litre.",
        "3. Jane Doe planned the sampling.",
        "4. The team thinks the river changes with the seasons.",
        "5. Readings rose by 12% after the storm.",
        "6. The report describes the method in full.",
    ]
)
EXPECTED = [2, 5]

#: Model id prefixes that read a thinking level (sent as ``reasoning_effort``).
THINKING_PREFIXES = ("ollama:", "openai:")


class ModelCheckError(Exception):
    """Base error of model_check."""


class Found(BaseModel):
    sentences: list[int]


class ModeResult(BaseModel):
    thinking: str  # "default" or "off"
    seconds: float
    requests: int
    output_tokens: int
    thinking_chars: int  # thinking text the server returned
    answer: list[int] | None
    correct: bool
    error: str | None = None


class ModelCheck(BaseModel):
    model: str
    output_mode: str  # "schema enforced by the server" or "tool call"
    modes: list[ModeResult]
    problems: list[str]

    def summary_lines(self) -> list[str]:
        lines = [f"model: {self.model}", f"structured answers: {self.output_mode}"]
        for m in self.modes:
            if m.error:
                lines.append(f"thinking {m.thinking}: failed: {m.error}")
                continue
            lines.append(
                f"thinking {m.thinking}: {m.seconds:.1f} s, {m.requests} request(s), "
                f"{m.output_tokens} output tokens, {m.thinking_chars} characters of "
                f"thinking, answer {m.answer} ({'right' if m.correct else 'wrong'})"
            )
        lines += [f"problem: {p}" for p in self.problems] or ["no problems found"]
        return lines


async def _one(model: Any, *, label: str, settings: dict[str, str] | None) -> ModeResult:
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelResponse, ThinkingPart

    from andamentum.core.agents import structured_output

    agent = Agent(
        model, instructions=INSTRUCTIONS, output_type=structured_output(model, Found)
    )
    start = time.monotonic()
    try:
        result = await agent.run(JOB, model_settings=settings)  # type: ignore[arg-type]
    except Exception as exc:  # reported as a finding, never hidden
        return ModeResult(
            thinking=label,
            seconds=time.monotonic() - start,
            requests=0,
            output_tokens=0,
            thinking_chars=0,
            answer=None,
            correct=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    thinking_chars = sum(
        len(part.content)
        for message in result.all_messages()
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ThinkingPart)
    )
    usage = result.usage
    return ModeResult(
        thinking=label,
        seconds=round(time.monotonic() - start, 1),
        requests=usage.requests,
        output_tokens=usage.output_tokens or 0,
        thinking_chars=thinking_chars,
        answer=result.output.sentences,
        correct=result.output.sentences == EXPECTED,
    )


async def check_model(model: str) -> ModelCheck:
    """Run the job at default thinking and, where the model reads it, thinking off.

    Calls are sequential. The job goes through the primary path only, with no
    fallback, so a model that needs the fallback shows up as a problem.
    """
    from andamentum.core.agents import structured_output
    from andamentum.core.models import resolve_model

    if not model:
        raise ModelCheckError("a model is required")
    resolved = resolve_model(model)
    native = structured_output(resolved, Found) is not Found
    modes = [await _one(resolved, label="default", settings=None)]
    if model.startswith(THINKING_PREFIXES):
        modes.append(
            await _one(resolved, label="off", settings={"openai_reasoning_effort": "none"})
        )
    problems: list[str] = []
    for m in modes:
        if m.error:
            problems.append(f"thinking {m.thinking}: the call failed ({m.error})")
            continue
        if m.requests > 1:
            problems.append(
                f"thinking {m.thinking}: {m.requests} requests for one structured answer"
            )
        if not m.correct:
            problems.append(f"thinking {m.thinking}: wrong answer {m.answer}, expected {EXPECTED}")
        if m.thinking == "off" and m.thinking_chars:
            problems.append("thinking off is not obeyed: the server returned thinking text")
    return ModelCheck(
        model=model,
        output_mode="schema enforced by the server" if native else "tool call",
        modes=modes,
        problems=problems,
    )
