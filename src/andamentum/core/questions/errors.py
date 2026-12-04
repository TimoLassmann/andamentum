"""Errors of ``core.questions``: one base, ``QuestionError``."""

from __future__ import annotations

from ..errors import CoreError


class QuestionError(CoreError):
    """Any error raised by ``andamentum.core.questions``."""


class LLMStepFailed(QuestionError):
    """The LLM step raised; the original error is the cause."""


class NoModelForQuestion(QuestionError):
    """An item reached the LLM step and no ``model`` was given."""
