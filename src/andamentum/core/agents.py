"""Agent definition and execution with structured output fallback.

Provides:
- AgentDefinition: frozen dataclass describing an agent's config
- AgentRunner: executes agents with caching and PromptedOutput fallback
- run_agent_with_fallback: one-shot agent execution with fallback
- run_agent_with_usage: the same, returning (output, token usage)
- run_text: one plain-text call (no schema, no tools), returning a TextResult;
  raises TextCutError when the answer stopped at the output limit

How a structured answer is asked for (:func:`structured_output`, one rule for
every helper here): a server that enforces a JSON schema while it generates is
asked for that schema (``NativeOutput``), so the answer is valid in one request
whatever the model; any other server is asked for a tool call, which depends
on the model obeying it. The rule depends on the server, never on the model name.

The PromptedOutput fallback catches both UnexpectedModelBehavior (model
ignores tool definitions) and ModelHTTPError (model returns invalid
responses that cause HTTP errors on retry, e.g. Ollama/Gemma4 sending
content:null after reasoning-only responses). It retries by injecting
the JSON schema directly into the system prompt. Essential for small
models (Ollama locals, nano-tier APIs) that don't reliably support
tool-based structured output.

Architecture: shared infrastructure, lazy pydantic-ai imports
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Literal, TypeVar, cast

from pydantic import BaseModel

from .errors import CoreError

logger = logging.getLogger(__name__)

T = TypeVar("T")


# Global concurrency caps for in-flight LLM calls per AgentRunner.
# Local models (Ollama) serialise inference per-process anyway — sending
# concurrent requests just queues them upstream and risks timeout
# cascades; the conservative default of 1 forces strict serial execution
# matching the upstream behaviour. Cloud models can sustain real
# concurrency, so the default is higher. A caller that needs another width
# passes ``concurrency=`` to ``AgentRunner`` or ``gather_llm``.
_DEFAULT_LOCAL_CONCURRENCY = 1
_DEFAULT_CLOUD_CONCURRENCY = 8


def is_local_model(model: Any) -> bool:
    """True if ``model`` (an ``ollama:`` id or a resolved model object) runs locally.

    Currently identifies Ollama models.
    """
    # String form: "ollama:llama3" etc.
    if isinstance(model, str):
        return model.startswith("ollama:")
    # Resolved-object form: check the class name to avoid hard-importing
    # pydantic-ai's optional Ollama provider.
    return type(model).__name__.lower().startswith("ollama")


def structured_output(
    model: Any, output_type: Any, *, function_tools: bool = False
) -> Any:
    """The ``output_type`` to give pydantic-ai for *model*.

    One rule, which depends on the server and never on the model name: when
    the server enforces a JSON schema, the answer is asked for as that schema
    (``NativeOutput``); when it does not, as a tool call. With the schema the
    answer is valid in one request and no model has to obey a tool call. A
    forced tool call is not an option on every model: Claude Sonnet 5.5
    refuses it with HTTP 400.

    Whether the server enforces a schema is read from the model's pydantic-ai
    profile. An Ollama model is the exception: the profile does not know every
    Ollama Cloud name, so ``is_self_hosted_ollama`` decides (a self-hosted
    server enforces a schema, Ollama Cloud does not). An id that
    ``resolve_model`` passes through unresolved (``openai:...``) has no
    profile here and keeps the tool call.

    *function_tools* is true for an agent that also has function tools. A
    self-hosted Ollama model then keeps the tool call: with the schema
    enforced it cannot call a tool (two local models made no tool call and
    answered wrong). Every other server takes the schema and the tools together.
    """
    from pydantic_ai.output import NativeOutput

    from .models import is_self_hosted_ollama, resolve_model

    resolved = resolve_model(model) if isinstance(model, str) else model
    if type(resolved).__name__ == "OllamaModel":
        enforced = is_self_hosted_ollama(resolved) and not function_tools
    else:
        profile = getattr(resolved, "profile", None)
        enforced = bool(profile and profile.get("supports_json_schema_output", False))
    return NativeOutput(output_type) if enforced else output_type


#: Thinking levels a model may be given. ``none`` turns thinking off where the
#: model can; a model that always thinks (gpt-oss) treats it as unknown.
ThinkingLevel = Literal["none", "low", "medium", "high"]


def thinking_settings(level: ThinkingLevel | None, *, model: Any) -> dict[str, str]:
    """The ``model_settings`` that ask *model* for a thinking level.

    The level goes in ``openai_reasoning_effort``, which an Ollama or OpenAI
    model sends as ``reasoning_effort``; pydantic-ai's unified ``thinking``
    setting is dropped for an Ollama model whose profile does not declare
    thinking. Any other provider, and ``level=None``, gets no setting, so its
    own default applies. ``andamentum-model-check`` shows whether a model obeys.
    """
    if level is None:
        return {}
    if isinstance(model, str):
        reads = model.startswith(("ollama:", "openai:"))
    else:
        from pydantic_ai.models.openai import OpenAIChatModel

        reads = isinstance(model, OpenAIChatModel)
    return {"openai_reasoning_effort": level} if reads else {}


def temperature_settings(temperature: float | None, *, model: Any) -> dict[str, float]:
    """The ``model_settings`` that ask *model* for a sampling temperature.

    A server that refuses sampling settings gets none, so its own sampling
    applies: the current Claude models answer ``temperature`` with HTTP 400.
    Read from the model's pydantic-ai profile, never from its name.
    ``temperature=None`` gives no setting.
    """
    if temperature is None:
        return {}
    from .models import resolve_model

    resolved = resolve_model(model) if isinstance(model, str) else model
    profile = getattr(resolved, "profile", None)
    if profile and profile.get("anthropic_disallows_sampling_settings", False):
        return {}
    return {"temperature": temperature}


def llm_concurrency(model: Any) -> int:
    """Maximum in-flight LLM calls for ``model``: 1 if local, else 8.

    The one place the rule lives. ``AgentRunner`` sizes its semaphore with it,
    and code that fans out over LLM calls itself (``deep_research``, ``forge``)
    bounds its fan-out with it via :func:`gather_llm`.
    """
    return (
        _DEFAULT_LOCAL_CONCURRENCY
        if is_local_model(model)
        else _DEFAULT_CLOUD_CONCURRENCY
    )


async def gather_llm(calls: Iterable[Awaitable[T]], *, concurrency: int) -> list[T]:
    """``asyncio.gather`` with at most ``concurrency`` of ``calls`` in flight.

    Results keep the order of ``calls``. ``concurrency=1`` runs them strictly one
    after another. A call that raises propagates, as with ``asyncio.gather``.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def bounded(call: Awaitable[T]) -> T:
        async with semaphore:
            return await call

    return list(await asyncio.gather(*(bounded(c) for c in calls)))


@dataclass(frozen=True)
class AgentDefinition:
    """Configuration for a pydantic-ai agent.

    Each definition maps to a pydantic-ai Agent with a system prompt
    (via the instructions parameter) and structured output model.

    ``output_model`` may be ``None`` for agents whose output schema is
    determined at runtime (e.g. custom-criteria reviewers). Such agents
    must be executed with an explicitly-provided output type.
    """

    name: str
    prompt: str
    output_model: type[BaseModel] | None
    retries: int = 3
    output_retries: int = 5
    has_tools: bool = False


class AgentRunner:
    """Executes agents with caching and PromptedOutput fallback.

    Usage::

        runner = AgentRunner(model="openai:gpt-4o")
        result = await runner.run(defn, key="value")
    """

    def __init__(self, *, model: Any, concurrency: int | None = None):
        from .models import resolve_model

        self._model_input = model  # original spec, kept for introspection
        self.model = resolve_model(model) if isinstance(model, str) else model
        self._cache: dict[str, Any] = {}

        # Global semaphore bounding in-flight LLM calls, sized by
        # ``llm_concurrency`` (local 1, cloud 8) unless the caller passes ``concurrency``.
        concurrency = (
            max(1, concurrency) if concurrency is not None else llm_concurrency(model)
        )
        self._concurrency = concurrency
        self._semaphore = asyncio.Semaphore(concurrency)
        logger.info(
            "AgentRunner initialised with concurrency=%d (model=%s, local=%s)",
            concurrency,
            self._model_input,
            self.is_local,
        )

    @property
    def concurrency(self) -> int:
        """Maximum in-flight LLM calls. Read-only."""
        return self._concurrency

    @property
    def is_local(self) -> bool:
        """True if the underlying model runs locally and serialises requests.

        Currently identifies Ollama models. Local models can't actually
        execute parallel requests against the same weights — they queue
        them — so callers should run their agent fan-outs sequentially
        to avoid timeout cascades.
        """
        return is_local_model(self._model_input)

    async def run(
        self,
        defn: AgentDefinition,
        *,
        validators: list[Callable[..., Any]] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run an agent with PromptedOutput fallback.

        Args:
            defn: Agent definition with prompt and output model
            validators: Optional output validator callables
            **kwargs: Passed as "key: value" lines in the user message

        Returns:
            The agent's structured output (instance of defn.output_model)
        """
        from pydantic_ai import Agent
        from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior

        # Guard: output_model must be concrete for direct execution.
        # Dynamic-schema agents (output_model=None) are run with an explicit
        # output type instead — via run_agent_with_fallback(output_type=...)
        # or build_pydantic_ai_agent — not through AgentRunner.run.
        if defn.output_model is None:
            raise ValueError(
                f"Agent {defn.name}: output_model is None. Dynamic-schema "
                "agents must be run with an explicit output type — e.g. "
                "run_agent_with_fallback(output_type=...) or "
                "build_pydantic_ai_agent — not via AgentRunner.run."
            )

        user_message = "\n".join(f"{k}: {v}" for k, v in kwargs.items())

        if defn.name not in self._cache:
            agent = Agent(
                self.model,
                instructions=defn.prompt,
                output_type=structured_output(self.model, defn.output_model),
                retries={"tools": defn.retries, "output": defn.output_retries},
            )
            if validators:
                for v in validators:
                    agent.output_validator(v)
            self._cache[defn.name] = agent

        async with self._semaphore:
            try:
                result = await self._cache[defn.name].run(user_message)
                return result.output
            except (UnexpectedModelBehavior, ModelHTTPError):
                logger.info(
                    "Agent %s: tool-based output failed, falling back to PromptedOutput",
                    defn.name,
                )
                return await self._run_prompted_fallback(defn, user_message, validators)

    async def _run_prompted_fallback(
        self,
        defn: AgentDefinition,
        user_message: str,
        validators: list[Callable[..., Any]] | None = None,
    ) -> Any:
        """Retry with PromptedOutput (schema in prompt, not tools).

        Assumes defn.output_model is not None (enforced by run()).
        """
        from pydantic_ai import Agent
        from pydantic_ai.output import PromptedOutput

        # Guard: output_model must be concrete (enforced by run() before fallback).
        if defn.output_model is None:
            raise ValueError(
                f"Agent {defn.name}: output_model is None in fallback. This should never happen; check run()."
            )

        cache_key = f"{defn.name}__prompted"
        if cache_key not in self._cache:
            agent = Agent(
                self.model,
                instructions=defn.prompt,
                output_type=PromptedOutput(defn.output_model),
                retries={"tools": defn.retries, "output": defn.output_retries},
            )
            if validators:
                for v in validators:
                    agent.output_validator(v)
            self._cache[cache_key] = agent

        result = await self._cache[cache_key].run(user_message)
        return result.output

    def clear_cache(self) -> None:
        """Clear the agent cache."""
        self._cache.clear()


def build_pydantic_ai_agent(
    defn: AgentDefinition, model: Any, *, prompted: bool = False
) -> Any:
    """Build a pydantic-ai ``Agent`` from an ``AgentDefinition`` + model.

    Used by sub-modules whose graph nodes need direct access to the agent
    (for ``deps=``, custom ``RunContext``, tools, etc.) — places where
    ``AgentRunner.run`` doesn't fit because the node manages the call
    itself. This helper centralises the (instructions, output_type, retries)
    shape so every node-based caller agrees on the construction recipe.

    Callers are responsible for resolving the model upstream (typically via
    ``core.models.resolve_model``) so this stays a pure shape adapter.

    ``prompted=True`` builds the PromptedOutput fallback agent instead: the
    schema goes in the prompt and the answer comes back as text, with no tool
    call. A node that catches the tool-based run's failure retries with it,
    as :class:`AgentRunner` does.

    Raises:
        ValueError: If ``defn.output_model`` is None — node-based agents
            must declare a concrete output type.
    """
    from pydantic_ai import Agent
    from pydantic_ai.output import PromptedOutput

    if defn.output_model is None:
        raise ValueError(
            f"Agent {defn.name}: output_model is None. "
            "build_pydantic_ai_agent only supports agents with a concrete output_type."
        )
    return Agent(
        model,
        instructions=defn.prompt,
        output_type=(
            PromptedOutput(defn.output_model)
            if prompted
            else structured_output(model, defn.output_model)
        ),
        retries={"tools": defn.retries, "output": defn.output_retries},
    )


async def run_agent_with_usage(
    model: Any,
    *,
    instructions: str,
    output_type: type[BaseModel],
    user_message: str,
    retries: int = 3,
    output_retries: int = 5,
    validators: list[Callable[..., Any]] | None = None,
    model_settings: Mapping[str, Any] | None = None,
) -> tuple[Any, Any]:
    """One-shot agent execution with PromptedOutput fallback, plus token usage.

    Same behaviour and arguments as :func:`run_agent_with_fallback`; returns
    ``(output, usage)`` where ``usage`` is pydantic-ai's ``RunUsage`` for the
    run that produced the output (when the tool-based attempt failed and the
    PromptedOutput retry answered, only the retry's usage is counted).

    For callsites that don't need a persistent runner (e.g., document_store
    extraction, query planning). Creates a fresh agent each call.

    Args:
        model: Model string or resolved model object
        instructions: System prompt
        output_type: Pydantic BaseModel class for structured output
        user_message: The user prompt
        retries: Max retries for the agent
        output_retries: Max retries for output validation
        validators: Optional output validator callables
        model_settings: Optional pydantic-ai ``ModelSettings`` for the run
            (e.g. ``{"temperature": 0.0, "seed": 0}``); ``None`` sends none,
            so the provider's defaults apply

    Returns:
        ``(instance of output_type, RunUsage)``
    """
    from pydantic_ai import Agent
    from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
    from pydantic_ai.output import PromptedOutput

    from .models import resolve_model

    resolved = resolve_model(model) if isinstance(model, str) else model

    agent = Agent(
        resolved,
        instructions=instructions,
        output_type=structured_output(resolved, output_type),
        retries={"tools": retries, "output": output_retries},
    )
    if validators:
        for v in validators:
            agent.output_validator(v)

    settings = cast(Any, dict(model_settings)) if model_settings else None
    try:
        result = await agent.run(user_message, model_settings=settings)
        return result.output, result.usage
    except (UnexpectedModelBehavior, ModelHTTPError):
        logger.info("One-shot agent: falling back to PromptedOutput")
        fallback = Agent(
            resolved,
            instructions=instructions,
            output_type=PromptedOutput(output_type),
            retries={"tools": retries, "output": output_retries},
        )
        if validators:
            for v in validators:
                fallback.output_validator(v)
        result = await fallback.run(user_message, model_settings=settings)
        return result.output, result.usage


async def run_agent_with_fallback(
    model: Any,
    *,
    instructions: str,
    output_type: type[BaseModel],
    user_message: str,
    retries: int = 3,
    output_retries: int = 5,
    validators: list[Callable[..., Any]] | None = None,
    model_settings: Mapping[str, Any] | None = None,
) -> Any:
    """One-shot agent execution with PromptedOutput fallback.

    Returns the instance of ``output_type``; see :func:`run_agent_with_usage`
    for the arguments and for a variant that also returns token usage.
    """
    output, _usage = await run_agent_with_usage(
        model,
        instructions=instructions,
        output_type=output_type,
        user_message=user_message,
        retries=retries,
        output_retries=output_retries,
        validators=validators,
        model_settings=model_settings,
    )
    return output


# ── The plain-text call ──────────────────────────────────────────────────


@dataclass(frozen=True)
class TextResult:
    """The answer of one :func:`run_text` call, with what it cost."""

    text: str
    input_tokens: int
    output_tokens: int
    requests: int
    seconds: float


class TextCutError(CoreError):
    """The model stopped at its output limit, so the text is not whole."""


#: Resolved models by id. ``resolve_model`` builds a new client on every call
#: (for ``bedrock:`` a boto3 session and client), so one is kept per id.
_TEXT_MODELS: dict[str, Any] = {}


def _resolved_for_text(model: Any) -> Any:
    if not isinstance(model, str):
        return model
    if model not in _TEXT_MODELS:
        from .models import resolve_model

        _TEXT_MODELS[model] = resolve_model(model)
    return _TEXT_MODELS[model]


async def run_text(
    prompt: str,
    *,
    model: Any,
    instructions: str,
    max_tokens: int | None = None,
    thinking: ThinkingLevel | None = None,
) -> TextResult:
    """One model call that returns plain text: no schema, no tools, no retry.

    *model* is a model id or a pydantic-ai model object. *max_tokens* is the
    output limit sent to the server; ``None`` sends none, so the server's own
    limit applies. *thinking* is the thinking level asked of the model
    (``thinking_settings``); ``None`` asks for none, so the model's own default
    applies. The text is returned as the model wrote it.

    Raises :class:`TextCutError` when the last response stopped at the output
    limit (pydantic-ai's ``finish_reason == "length"``), whether some text
    came back or none: a cut document must never pass as a whole one. Any
    other error of the call is raised as it is.
    """
    from pydantic_ai import Agent, capture_run_messages
    from pydantic_ai.exceptions import UnexpectedModelBehavior
    from pydantic_ai.messages import ModelResponse

    resolved = _resolved_for_text(model)
    agent = Agent(
        resolved,
        instructions=instructions,
        output_type=str,
        retries=0,
    )
    asked: dict[str, Any] = dict(thinking_settings(thinking, model=resolved))
    if max_tokens is not None:
        asked["max_tokens"] = max_tokens
    settings = cast(Any, asked) if asked else None
    limit = (
        "the server's output limit" if max_tokens is None else f"{max_tokens} tokens"
    )
    start = time.monotonic()
    with capture_run_messages() as messages:
        try:
            result = await agent.run(prompt, model_settings=settings)
        except UnexpectedModelBehavior as exc:
            # pydantic-ai raises this itself when the limit was reached before
            # any text was written (for example while the model was thinking)
            last = next(
                (m for m in reversed(messages) if isinstance(m, ModelResponse)), None
            )
            if last is not None and last.finish_reason == "length":
                raise TextCutError(
                    f"the model stopped at {limit} before it wrote any text"
                ) from exc
            raise
    usage = result.usage
    if result.response.finish_reason == "length":
        raise TextCutError(
            f"the model stopped at {limit} after {usage.output_tokens} output "
            f"tokens ({len(result.output)} characters); the text is not whole"
        )
    return TextResult(
        text=result.output,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        requests=usage.requests,
        seconds=round(time.monotonic() - start, 1),
    )
