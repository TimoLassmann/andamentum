"""``ask`` and ``ask_many``: rule, then decision model, then LLM.

An item goes up only when the step below cannot settle it. With no decision
model every item that no rule settles goes to the LLM: one code path.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, create_model

from ..decisions import (
    Answer,
    DecisionModel,
    DecisionRequestTooLarge,
)
from ..decisions import Question as DecisionQuestion
from .errors import LLMStepFailed, NoModelForQuestion, QuestionError
from .record import Record, input_hash
from .types import Answered, Escalation, Gate, Question, Rule, check_value


def _decision_question(question: Question) -> DecisionQuestion:
    if question.kind == "yes_no":
        return DecisionQuestion(type="noul", instructions=question.text)
    return DecisionQuestion(
        type="choice", instructions=question.text, options=dict(question.options or {})
    )


def _judge_yes_no(p_true: float, gate: Gate) -> tuple[bool | None, Escalation | None]:
    """Gate on the raw probability, never the model's own confidence."""
    if gate.accept_yes is not None and p_true >= gate.accept_yes:
        return True, None
    if gate.accept_no is not None and p_true <= gate.accept_no:
        return False, None
    return None, "band"


def _judge_choice(
    probabilities: dict[str, float], gate: Gate
) -> tuple[str | None, Escalation | None]:
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top, top_p = ranked[0]
    runner_up, runner_p = ranked[1]
    if top in gate.never_accept or runner_up in gate.never_accept:
        return None, "never_accept"
    if gate.accept_at is None or top_p < gate.accept_at:
        return None, "band"
    if top_p - runner_p < gate.margin:
        return None, "band"
    return top, None


def _flat_schema(question: Question) -> type[BaseModel]:
    """One bool for yes_no, one Literal of the options for choice."""
    if question.kind == "yes_no":
        return create_model("YesNoAnswer", answer=(bool, ...))
    literal: Any = Literal[tuple(question.options or {})]  # type: ignore[valid-type]
    return create_model("ChoiceAnswer", answer=(literal, ...))


def _llm_instructions(question: Question) -> str:
    if question.kind == "yes_no":
        return question.instructions
    listing = "\n".join(f"- {o}: {d}" for o, d in (question.options or {}).items())
    return f"{question.instructions}\n\nOptions:\n{listing}"


def _state_text(state: object) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, sort_keys=True, ensure_ascii=False, indent=2)


async def _ask_llm(
    question: Question,
    state: object,
    *,
    model: object,
    model_settings: Mapping[str, Any] | None,
) -> bool | str:
    # Imported here so the package is model-free at import time.
    from ..agents import run_agent_with_fallback

    try:
        output = await run_agent_with_fallback(
            model,
            instructions=_llm_instructions(question),
            output_type=_flat_schema(question),
            user_message=_state_text(state),
            model_settings=model_settings,
        )
    except Exception as exc:
        raise LLMStepFailed(
            f"the LLM step failed for question {question.name!r}: {exc}"
        ) from exc
    return check_value(question, output.answer, source="the LLM")


def _validate(question: Question, gate: Gate) -> None:
    unknown = gate.never_accept - set(question.options or {})
    if question.kind == "choice" and unknown:
        raise QuestionError(
            f"gate never_accept names {sorted(unknown)}, not options of "
            f"question {question.name!r}"
        )


def _entry(
    question: Question,
    digest: str,
    *,
    gate: Gate,
    decision_model: DecisionModel | None,
    step: str | None,
    value: bool | str | None,
    p_true: float | None,
    probabilities: Mapping[str, float] | None,
    escalation: str | None,
    llm_model: str | None,
    model_settings: Mapping[str, Any] | None,
) -> dict[str, object]:
    """One record line: the fields every answer carries."""
    return {
        "question": question.name,
        "input_hash": digest,
        "step": step,
        "value": value,
        "p_true": p_true,
        "probabilities": dict(probabilities) if probabilities else None,
        "gate": gate.bounds(),
        "shadow": gate.is_shadow,
        "escalation": escalation,
        "decision_model": decision_model.name if decision_model else None,
        "decision_model_digest": decision_model.digest if decision_model else None,
        "llm_model": llm_model,
        "model_settings": dict(model_settings) if model_settings else None,
    }


async def ask(
    question: Question,
    state: object,
    *,
    gate: Gate,
    rule: Rule | None = None,
    decision_model: DecisionModel | None = None,
    model: object | None = None,
    model_settings: Mapping[str, Any] | None = None,
    record: Record | None = None,
) -> Answered:
    """Answer ``question`` about ``state`` with the lowest step that settles it.

    Order: ``rule`` (None means "cannot settle"), then ``decision_model``
    through ``gate``, then the LLM ``model``. Raises ``QuestionError``
    subclasses for a bad rule value or an item that needs the LLM when
    ``model`` is None; every decision-model error except
    ``DecisionRequestTooLarge`` (which escalates) propagates.
    ``model_settings`` (pydantic-ai ``ModelSettings``; ``None`` is the
    provider's defaults) goes to the LLM step only and is written into the
    record of an answer the LLM gave.
    """
    _validate(question, gate)
    digest = input_hash(state)

    def emit(answered: Answered, *, decision_value: bool | str | None) -> None:
        if record is None:
            return
        entry = _entry(
            question,
            digest,
            gate=gate,
            decision_model=decision_model,
            step=answered.step,
            value=answered.value,
            p_true=answered.p_true,
            probabilities=answered.probabilities,
            escalation=answered.escalation,
            llm_model=None if answered.step != "llm" else _model_id(model),
            model_settings=(
                dict(model_settings)
                if answered.step == "llm" and model_settings
                else None
            ),
        )
        if gate.is_shadow and decision_model is not None:
            entry["decision_value"] = decision_value
        record(entry)

    if rule is not None:
        settled = rule(state)
        if settled is not None:
            answered = Answered(
                value=check_value(question, settled, source="the rule"), step="rule"
            )
            emit(answered, decision_value=None)
            return answered

    p_true: float | None = None
    probabilities: dict[str, float] | None = None
    decision_value: bool | str | None = None
    escalation: Escalation
    if decision_model is None:
        escalation = "no_decision_model"
    else:
        try:
            answer: Answer = (
                await decision_model.decide(
                    state if isinstance(state, str) else _as_state(state),
                    {question.name: _decision_question(question)},
                )
            )[question.name]
        except DecisionRequestTooLarge:
            escalation = "too_large"
        else:
            if question.kind == "yes_no":
                if answer.p_true is None:
                    raise QuestionError("the decision model gave no p_true")
                p_true = answer.p_true
                decision_value = p_true >= 0.5
                accepted, why = _judge_yes_no(p_true, gate)
            else:
                probabilities = dict(answer.probabilities)
                accepted, why = _judge_choice(probabilities, gate)
                decision_value = answer.choice
            if why is None and accepted is not None:
                answered = Answered(
                    value=accepted,
                    step="decision",
                    p_true=p_true,
                    probabilities=probabilities,
                )
                emit(answered, decision_value=decision_value)
                return answered
            escalation = why or "band"

    if model is None:
        raise NoModelForQuestion(
            f"question {question.name!r} reached the LLM step "
            f"({escalation}) and no model was given"
        )
    value = await _ask_llm(question, state, model=model, model_settings=model_settings)
    answered = Answered(
        value=value,
        step="llm",
        p_true=p_true,
        probabilities=probabilities,
        escalation=escalation,
    )
    emit(answered, decision_value=decision_value)
    return answered


def _as_state(state: object) -> dict[str, object]:
    if not isinstance(state, dict):
        raise QuestionError(
            f"the state must be a str or a dict, got {type(state).__name__}"
        )
    return state


def _model_id(model: object) -> str:
    return model if isinstance(model, str) else repr(model)


async def ask_many(
    question: Question,
    states: Sequence[object],
    *,
    gate: Gate,
    rule: Rule | None = None,
    decision_model: DecisionModel | None = None,
    model: object | None = None,
    model_settings: Mapping[str, Any] | None = None,
    record: Record | None = None,
) -> list[Answered]:
    """``ask`` over many states: in order, one at a time (local models are
    never called concurrently)."""
    return [
        await ask(
            question,
            state,
            gate=gate,
            rule=rule,
            decision_model=decision_model,
            model=model,
            model_settings=model_settings,
            record=record,
        )
        for state in states
    ]


@dataclass(frozen=True)
class ShadowAnswer:
    """What the decision model said in ``ask_shadow``; nothing is decided.

    ``escalation`` is ``"too_large"`` when the request was too large to put
    (then the other fields are ``None``), else ``"band"``, as in ``ask`` with
    ``Gate.shadow()``.
    """

    p_true: float | None
    probabilities: Mapping[str, float] | None
    decision_value: bool | str | None
    escalation: Escalation


async def ask_shadow(
    question: Question,
    state: object,
    *,
    decision_model: DecisionModel,
    record: Record,
    value: bool | str | None = None,
    llm_model: str | None = None,
) -> ShadowAnswer:
    """Ask the decision step only, record its answer beside ``value``, decide nothing.

    ``value`` is the answer another step already gave to the same ``state``
    (its step is recorded as ``"llm"`` and ``llm_model`` names it): a paired
    record. With no ``value`` the record is unpaired (``"paired": false``,
    ``step`` and ``value`` null). No rule and no LLM is called, and the
    request is one decision request. A too-large request is recorded with
    escalation ``too_large``; every other decision-model error propagates.
    """
    if value is None and llm_model is not None:
        raise QuestionError("llm_model names the step that gave value; give value too")
    if value is not None:
        value = check_value(question, value, source="the paired value")
    digest = input_hash(state)
    p_true: float | None = None
    probabilities: dict[str, float] | None = None
    decision_value: bool | str | None = None
    escalation: Escalation = "band"
    try:
        answer: Answer = (
            await decision_model.decide(
                state if isinstance(state, str) else _as_state(state),
                {question.name: _decision_question(question)},
            )
        )[question.name]
    except DecisionRequestTooLarge:
        escalation = "too_large"
    else:
        if question.kind == "yes_no":
            if answer.p_true is None:
                raise QuestionError("the decision model gave no p_true")
            p_true = answer.p_true
            decision_value = p_true >= 0.5
        else:
            probabilities = dict(answer.probabilities)
            decision_value = answer.choice
    entry = _entry(
        question,
        digest,
        gate=Gate.shadow(),
        decision_model=decision_model,
        step=None if value is None else "llm",
        value=value,
        p_true=p_true,
        probabilities=probabilities,
        escalation=escalation,
        llm_model=llm_model,
        model_settings=None,
    )
    entry["decision_value"] = decision_value
    entry["paired"] = value is not None
    record(entry)
    return ShadowAnswer(p_true, probabilities, decision_value, escalation)
