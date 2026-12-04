"""The data of a question: ``Question``, ``Gate``, ``Rule`` and ``Answered``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from ..decisions import api as _decisions_api
from .errors import QuestionError

Kind = Literal["yes_no", "choice"]
Step = Literal["rule", "decision", "llm"]
Escalation = Literal["band", "never_accept", "too_large", "no_decision_model"]

# A rule is deterministic code over the state. It returns the answer (a bool
# for yes_no, an option for choice) or None: "I cannot settle this".
Rule = Callable[[object], "bool | str | None"]


@dataclass(frozen=True)
class Question:
    """One closed question, put to each step in the same words.

    ``text`` is what the decision model is asked (the condition for yes_no,
    the question for choice); ``instructions`` is the system prompt of the LLM
    step and must ask the same thing. ``options`` (choice only) maps each
    option to its description.
    """

    name: str
    kind: Kind
    text: str
    options: Mapping[str, str] | None = None
    instructions: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a question needs a name")
        if not self.text:
            raise ValueError(f"question {self.name!r} needs text")
        if not self.instructions:
            raise ValueError(f"question {self.name!r} needs instructions for the LLM")
        if self.kind == "yes_no":
            if self.options is not None:
                raise ValueError(f"yes_no question {self.name!r} takes no options")
        elif self.kind == "choice":
            if not self.options:
                raise ValueError(f"choice question {self.name!r} needs options")
            if not (
                _decisions_api.MIN_OPTIONS
                <= len(self.options)
                <= _decisions_api.MAX_CHOICE_OPTIONS
            ):
                raise ValueError(
                    f"choice question {self.name!r} takes "
                    f"{_decisions_api.MIN_OPTIONS} to "
                    f"{_decisions_api.MAX_CHOICE_OPTIONS} options"
                )
            object.__setattr__(self, "options", dict(self.options))
        else:
            raise ValueError(f"unknown question kind {self.kind!r}")


def _unit(value: float | None, label: str) -> None:
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must be within [0, 1], got {value!r}")


@dataclass(frozen=True)
class Gate:
    """When a decision-model answer is accepted. Every field is explicit.

    yes_no: accept "yes" when ``p_true >= accept_yes``, "no" when
    ``p_true <= accept_no``; ``None`` never accepts that side. choice: the top
    option's probability must reach ``accept_at`` and lead the runner-up by
    ``margin``; an option in ``never_accept`` always escalates, as top or as
    runner-up. The bounds must come from a measurement, not a guess.
    """

    accept_yes: float | None
    accept_no: float | None
    accept_at: float | None
    margin: float
    never_accept: frozenset[str]

    def __post_init__(self) -> None:
        _unit(self.accept_yes, "accept_yes")
        _unit(self.accept_no, "accept_no")
        _unit(self.accept_at, "accept_at")
        _unit(self.margin, "margin")
        if (
            self.accept_yes is not None
            and self.accept_no is not None
            and not self.accept_no < self.accept_yes
        ):
            raise ValueError(
                f"accept_no ({self.accept_no}) must be below accept_yes "
                f"({self.accept_yes})"
            )
        if not isinstance(self.never_accept, frozenset):
            raise ValueError("never_accept must be a frozenset of option names")

    @classmethod
    def shadow(cls) -> Gate:
        """Accepts nothing: the decision model is asked and recorded, the
        next step decides."""
        return cls(
            accept_yes=None,
            accept_no=None,
            accept_at=None,
            margin=0.0,
            never_accept=frozenset(),
        )

    @property
    def is_shadow(self) -> bool:
        return (
            self.accept_yes is None
            and self.accept_no is None
            and self.accept_at is None
        )

    def bounds(self) -> dict[str, object]:
        return {
            "accept_yes": self.accept_yes,
            "accept_no": self.accept_no,
            "accept_at": self.accept_at,
            "margin": self.margin,
            "never_accept": sorted(self.never_accept),
        }


@dataclass(frozen=True)
class Answered:
    """An answer and the step that gave it.

    ``p_true`` (yes_no) or ``probabilities`` (choice) is what the decision
    model said, set whenever it was asked, accepted or not. ``escalation`` is
    why the answer did not stay at the decision step; ``None`` when it came
    from the rule or was accepted.
    """

    value: bool | str
    step: Step
    p_true: float | None = None
    probabilities: Mapping[str, float] | None = None
    escalation: Escalation | None = None


def check_value(question: Question, value: object, *, source: str) -> bool | str:
    """The value as an answer to ``question``, or a loud error."""
    if question.kind == "yes_no":
        if not isinstance(value, bool):
            raise QuestionError(
                f"{source} gave {value!r} for yes_no question {question.name!r}; "
                "a bool is needed"
            )
        return value
    if not isinstance(value, str) or value not in (question.options or {}):
        raise QuestionError(
            f"{source} gave {value!r} for choice question {question.name!r}; "
            f"one of {list(question.options or {})} is needed"
        )
    return value
