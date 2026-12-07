"""An offline stand-in for a model that answers in plain text.

``TextStub`` is a pydantic-ai ``FunctionModel`` whose answer a test writes as
a function of the instructions and the prompt. Pass ``stub.model`` as
``model=`` to ``core.agents.run_text`` or to code built on it. Nothing here
touches the network or a real model.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai.messages import (
    FinishReason,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings

Respond = Callable[[str, str], str]


class TextStub:
    """A model that answers with ``respond(instructions, prompt)``.

    ``calls`` records every ``(instructions, prompt)`` and ``settings`` the
    model settings of each call. *finish_reason* is what the stub reports for
    each answer: ``"length"`` stands for an answer cut at the output limit.
    An empty answer is sent as a response with no part, as a server does when
    the limit is reached before any text.
    """

    def __init__(self, respond: Respond, *, finish_reason: FinishReason = "stop"):
        self.respond = respond
        self.finish_reason: FinishReason = finish_reason
        self.calls: list[tuple[str, str]] = []
        self.settings: list[ModelSettings | None] = []
        self.model = FunctionModel(self._answer)

    async def _answer(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        instructions = ""
        prompt = ""
        for message in messages:
            if isinstance(message, ModelRequest):
                instructions = message.instructions or instructions
                for part in message.parts:
                    if isinstance(part, UserPromptPart) and not prompt:
                        prompt = str(part.content)
        self.calls.append((instructions, prompt))
        self.settings.append(info.model_settings)
        text = self.respond(instructions, prompt)
        return ModelResponse(
            parts=[TextPart(content=text)] if text else [],
            finish_reason=self.finish_reason,
        )
