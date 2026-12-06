"""core.questions: rule -> decision model -> LLM, the gate, the records."""

from __future__ import annotations

import asyncio
import json

import pytest

from andamentum.core.decisions import DecisionResponseError
from andamentum.core.decisions.testing import StubDecisions, choice_answer, noul_answer
from andamentum.core.questions import (
    Gate,
    NoModelForQuestion,
    Question,
    QuestionError,
    ask,
    ask_many,
    ask_shadow,
    jsonl_recorder,
)

YES_NO = Question(
    name="needs_citation",
    kind="yes_no",
    text="The sentence states a fact that needs a citation.",
    instructions="Does the sentence state a fact that needs a citation?",
)
CHOICE = Question(
    name="kind",
    kind="choice",
    text="What kind of claim is this?",
    options={"result": "own data", "method": "what was done", "other": "anything else"},
    instructions="What kind of claim is this sentence?",
)
GATE = Gate(
    accept_yes=0.9,
    accept_no=0.1,
    accept_at=0.8,
    margin=0.3,
    never_accept=frozenset({"other"}),
)


def decision_stub(p: float) -> StubDecisions:
    return StubDecisions(lambda state, qs: {k: noul_answer(p) for k in qs})


def choice_stub(options: dict[str, float]) -> StubDecisions:
    names = list(options)

    def respond(state, qs):
        out = {}
        for k in qs:
            top = max(options, key=lambda o: options[o])
            ans = choice_answer(names, top, options[top])
            ans = ans.model_copy(update={"probabilities": dict(options)})
            out[k] = ans
        return out

    return StubDecisions(respond)


@pytest.fixture
def llm(monkeypatch):
    """Stub the LLM step; calls collects (instructions, output_type, message)."""
    calls: list[tuple[str, type, str]] = []
    reply: dict[str, object] = {}

    async def fake(model, *, instructions, output_type, user_message, **kw):
        calls.append((instructions, output_type, user_message))
        default = True if output_type.__name__ == "YesNoAnswer" else "method"
        return output_type(answer=reply.get("answer", default))

    monkeypatch.setattr("andamentum.core.agents.run_agent_with_fallback", fake)
    return calls, reply


async def test_rule_settles_and_no_model_is_called(llm):
    calls, _ = llm
    server = decision_stub(0.5)
    answered = await ask(
        YES_NO,
        "x",
        gate=GATE,
        rule=lambda s: True,
        decision_model=server.model(),
        model="m",
    )
    assert (answered.value, answered.step) == (True, "rule")
    assert server.calls == [] and calls == []


async def test_rule_none_passes_up(llm):
    server = decision_stub(0.95)
    answered = await ask(
        YES_NO, "x", gate=GATE, rule=lambda s: None, decision_model=server.model()
    )
    assert answered.step == "decision"


async def test_rule_wrong_type_raises():
    with pytest.raises(QuestionError, match="bool is needed"):
        await ask(YES_NO, "x", gate=GATE, rule=lambda s: "yes")


async def test_yes_accepted():
    answered = await ask(
        YES_NO, "x", gate=GATE, decision_model=decision_stub(0.93).model()
    )
    assert (answered.value, answered.step, answered.p_true) == (True, "decision", 0.93)
    assert answered.escalation is None


async def test_no_accepted():
    answered = await ask(
        YES_NO, "x", gate=GATE, decision_model=decision_stub(0.05).model()
    )
    assert (answered.value, answered.step) == (False, "decision")


async def test_band_escalates(llm):
    calls, reply = llm
    reply["answer"] = False
    answered = await ask(
        YES_NO, "x", gate=GATE, decision_model=decision_stub(0.5).model(), model="m"
    )
    assert (answered.value, answered.step, answered.escalation) == (
        False,
        "llm",
        "band",
    )
    assert answered.p_true == 0.5
    assert len(calls) == 1


async def test_none_bound_never_accepts_that_side(llm):
    gate = Gate(
        accept_yes=None,
        accept_no=0.1,
        accept_at=None,
        margin=0.0,
        never_accept=frozenset(),
    )
    high = await ask(
        YES_NO, "x", gate=gate, decision_model=decision_stub(0.99).model(), model="m"
    )
    assert high.step == "llm"
    low = await ask(
        YES_NO, "x", gate=gate, decision_model=decision_stub(0.02).model(), model="m"
    )
    assert low.step == "decision"
    gate = Gate(
        accept_yes=0.9,
        accept_no=None,
        accept_at=None,
        margin=0.0,
        never_accept=frozenset(),
    )
    low = await ask(
        YES_NO, "x", gate=gate, decision_model=decision_stub(0.02).model(), model="m"
    )
    assert low.step == "llm"


async def test_gate_uses_probability_not_confidence():
    # p_true 0.05 has confidence 0.95; the gate bound is on p_true only.
    gate = Gate(
        accept_yes=0.9,
        accept_no=0.01,
        accept_at=None,
        margin=0.0,
        never_accept=frozenset(),
    )
    with pytest.raises(NoModelForQuestion):
        await ask(YES_NO, "x", gate=gate, decision_model=decision_stub(0.05).model())


async def test_choice_accept_at_and_margin(llm):
    ok = await ask(
        CHOICE,
        "x",
        gate=GATE,
        decision_model=choice_stub(
            {"result": 0.85, "method": 0.1, "other": 0.05}
        ).model(),
    )
    assert (ok.value, ok.step) == ("result", "decision")
    low = await ask(
        CHOICE,
        "x",
        gate=GATE,
        decision_model=choice_stub(
            {"result": 0.7, "method": 0.2, "other": 0.1}
        ).model(),
        model="m",
    )
    assert (low.step, low.escalation) == ("llm", "band")  # below accept_at
    gate = Gate(
        accept_yes=None,
        accept_no=None,
        accept_at=0.5,
        margin=0.3,
        never_accept=frozenset(),
    )
    close = await ask(
        CHOICE,
        "x",
        gate=gate,
        decision_model=choice_stub(
            {"result": 0.55, "method": 0.4, "other": 0.05}
        ).model(),
        model="m",
    )
    assert (close.step, close.escalation) == ("llm", "band")  # lead too small


async def test_never_accept_as_top_and_as_runner_up(llm):
    top = await ask(
        CHOICE,
        "x",
        gate=GATE,
        decision_model=choice_stub(
            {"other": 0.9, "method": 0.06, "result": 0.04}
        ).model(),
        model="m",
    )
    assert (top.step, top.escalation) == ("llm", "never_accept")
    runner = await ask(
        CHOICE,
        "x",
        gate=GATE,
        decision_model=choice_stub(
            {"result": 0.9, "other": 0.07, "method": 0.03}
        ).model(),
        model="m",
    )
    assert (runner.step, runner.escalation) == ("llm", "never_accept")


async def test_shadow_asks_records_and_llm_decides(llm):
    _, reply = llm
    reply["answer"] = False
    server = decision_stub(0.99)
    entries: list[dict] = []
    answered = await ask(
        YES_NO,
        "x",
        gate=Gate.shadow(),
        decision_model=server.model(),
        model="m",
        record=entries.append,
    )
    assert (answered.value, answered.step) == (False, "llm")
    assert answered.p_true == 0.99 and len(server.calls) == 1
    assert entries[0]["shadow"] is True
    assert entries[0]["value"] is False and entries[0]["decision_value"] is True


async def test_no_decision_model_same_path(llm):
    calls, _ = llm
    answered = await ask(YES_NO, "x", gate=GATE, model="m")
    assert (answered.step, answered.escalation) == ("llm", "no_decision_model")
    assert answered.p_true is None and len(calls) == 1


async def test_llm_gets_flat_schema_and_same_question(llm):
    calls, reply = llm
    reply["answer"] = "method"
    await ask(CHOICE, "a sentence", gate=GATE, model="m")
    instructions, schema, message = calls[0]
    assert list(schema.model_fields) == ["answer"]
    assert (
        CHOICE.instructions in instructions and "method: what was done" in instructions
    )
    assert message == "a sentence"
    with pytest.raises(Exception):
        schema(answer="bogus")


async def test_llm_bad_value_raises(llm):
    _, reply = llm
    reply["answer"] = "method"
    # a yes_no schema fed a stub that returns a non-bool is rejected by pydantic
    with pytest.raises(Exception):
        await ask(YES_NO, "x", gate=GATE, model="m")


async def test_too_large_escalates(llm):
    server = decision_stub(0.99)
    answered = await ask(
        YES_NO, "y" * 70_000, gate=GATE, decision_model=server.model(), model="m"
    )
    assert (answered.step, answered.escalation) == ("llm", "too_large")
    assert server.calls == []


async def test_other_decision_error_raises(llm):
    calls, _ = llm

    def wrong_shape(state, qs):
        return {}  # the endpoint answers without the asked question

    model = StubDecisions(wrong_shape).model()
    with pytest.raises(DecisionResponseError):
        await ask(YES_NO, "x", gate=GATE, decision_model=model, model="m")
    assert calls == []  # no silent fallback to the LLM


async def test_needing_llm_without_model_raises():
    with pytest.raises(NoModelForQuestion, match="needs_citation"):
        await ask(YES_NO, "x", gate=GATE)


async def test_one_record_per_answer_with_fields(llm, tmp_path):
    path = tmp_path / "log.jsonl"
    server = decision_stub(0.95)
    rec = jsonl_recorder(path)
    await ask_many(
        YES_NO,
        ["a", "b"],
        gate=GATE,
        decision_model=server.model(digest="d1"),
        record=rec,
        rule=lambda s: True if s == "a" else None,
    )
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == 2
    assert [e["step"] for e in lines] == ["rule", "decision"]
    for key in (
        "question",
        "input_hash",
        "step",
        "value",
        "p_true",
        "probabilities",
        "gate",
        "escalation",
        "decision_model",
        "decision_model_digest",
        "llm_model",
    ):
        assert key in lines[1]
    assert lines[1]["question"] == "needs_citation"
    assert len(lines[1]["input_hash"]) == 64
    assert lines[1]["gate"]["accept_yes"] == 0.9
    assert lines[1]["decision_model_digest"] == "d1"
    assert lines[1]["p_true"] == 0.95


async def test_record_names_llm_model(llm):
    entries: list[dict] = []
    await ask(YES_NO, "x", gate=GATE, model="ollama:foo", record=entries.append)
    assert entries[0]["llm_model"] == "ollama:foo"


async def test_ask_many_order_and_one_request_at_a_time():
    active = 0
    peak = 0

    def respond(state, qs):
        return {k: noul_answer(0.95 if "yes" in state else 0.05) for k in qs}

    server = StubDecisions(respond)
    original = server._handle

    async def watched(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        try:
            return await original(request)
        finally:
            active -= 1

    server._handle = watched  # type: ignore[method-assign]
    out = await ask_many(
        YES_NO, ["yes 1", "no 2", "yes 3"], gate=GATE, decision_model=server.model()
    )
    assert [a.value for a in out] == [True, False, True]
    assert [c[0] for c in server.calls] == ["yes 1", "no 2", "yes 3"]
    assert peak == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(accept_yes=1.2, accept_no=None, accept_at=None, margin=0.0),
        dict(accept_yes=None, accept_no=-0.1, accept_at=None, margin=0.0),
        dict(accept_yes=None, accept_no=None, accept_at=1.5, margin=0.0),
        dict(accept_yes=None, accept_no=None, accept_at=None, margin=2.0),
        dict(accept_yes=0.3, accept_no=0.6, accept_at=None, margin=0.0),
        dict(accept_yes=0.5, accept_no=0.5, accept_at=None, margin=0.0),
    ],
)
def test_gate_validation(kwargs):
    with pytest.raises(ValueError):
        Gate(never_accept=frozenset(), **kwargs)


def test_question_validation():
    with pytest.raises(ValueError):
        Question(name="q", kind="choice", text="t", instructions="i")
    with pytest.raises(ValueError):
        Question(
            name="q", kind="yes_no", text="t", instructions="i", options={"a": "b"}
        )
    with pytest.raises(ValueError):
        Question(name="q", kind="yes_no", text="t")


def test_package_imports_no_model_library_at_module_top():
    import ast
    from pathlib import Path

    import andamentum.core.questions as package

    for path in Path(package.__file__).parent.glob("*.py"):
        for node in ast.parse(path.read_text()).body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
                if node.level and (node.module or "").split(".")[0] == "agents":
                    names.append("pydantic_ai")
            assert not any(n.split(".")[0] == "pydantic_ai" for n in names), path


async def test_model_settings_reach_the_llm_step_and_the_record(monkeypatch):
    seen: list[object] = []

    async def fake(model, *, instructions, output_type, user_message, **kw):
        seen.append(kw.get("model_settings"))
        return output_type(answer=True)

    monkeypatch.setattr("andamentum.core.agents.run_agent_with_fallback", fake)
    records: list[dict] = []
    settings = {"openai_reasoning_effort": "low"}
    await ask(
        YES_NO,
        "x",
        gate=Gate.shadow(),
        model="m",
        model_settings=settings,
        record=records.append,
    )
    await ask(YES_NO, "y", gate=Gate.shadow(), model="m", record=records.append)
    assert seen == [settings, None]
    assert records[0]["model_settings"] == settings
    assert records[1]["model_settings"] is None


async def test_model_settings_are_not_recorded_for_a_decision_answer(monkeypatch):
    records: list[dict] = []
    await ask(
        YES_NO,
        "x",
        gate=GATE,
        decision_model=decision_stub(0.95).model(),
        model_settings={"openai_reasoning_effort": "low"},
        record=records.append,
    )
    assert records[0]["step"] == "decision" and records[0]["model_settings"] is None


async def test_ask_many_passes_model_settings(monkeypatch):
    seen: list[object] = []

    async def fake(model, *, instructions, output_type, user_message, **kw):
        seen.append(kw.get("model_settings"))
        return output_type(answer=True)

    monkeypatch.setattr("andamentum.core.agents.run_agent_with_fallback", fake)
    await ask_many(
        YES_NO,
        ["a", "b"],
        gate=Gate.shadow(),
        model="m",
        model_settings={"openai_reasoning_effort": "none"},
    )
    assert seen == [{"openai_reasoning_effort": "none"}] * 2


# ── ask_shadow: the decision step only, recorded beside another step's answer ──


async def test_shadow_paired_record_holds_both_answers_and_asks_once():
    server = decision_stub(0.7)
    lines: list[dict] = []
    shadow = await ask_shadow(
        YES_NO,
        "the text",
        decision_model=server.model(),
        record=lines.append,
        value=False,
        llm_model="m",
    )
    assert (shadow.p_true, shadow.decision_value, shadow.escalation) == (
        0.7,
        True,
        "band",
    )
    assert len(server.calls) == 1
    [entry] = lines
    assert entry["question"] == "needs_citation"
    assert (entry["step"], entry["value"], entry["llm_model"]) == ("llm", False, "m")
    assert (entry["p_true"], entry["decision_value"]) == (0.7, True)
    assert entry["paired"] is True and entry["shadow"] is True
    assert entry["decision_model"] == server.name
    assert entry["decision_model_digest"] == server.model().digest
    assert entry["input_hash"] == ask_input_hash("the text")


def ask_input_hash(state: object) -> str:
    from andamentum.core.questions import input_hash

    return input_hash(state)


async def test_shadow_unpaired_record_has_no_llm_value():
    server = decision_stub(0.2)
    lines: list[dict] = []
    await ask_shadow(
        YES_NO, "t", decision_model=server.model(), record=lines.append
    )
    [entry] = lines
    assert (entry["step"], entry["value"], entry["llm_model"]) == (None, None, None)
    assert entry["paired"] is False
    assert (entry["p_true"], entry["decision_value"]) == (0.2, False)


async def test_shadow_too_large_is_recorded_and_not_asked():
    server = decision_stub(0.99)
    lines: list[dict] = []
    shadow = await ask_shadow(
        YES_NO,
        "y" * 70_000,
        decision_model=server.model(),
        record=lines.append,
        value=True,
        llm_model="m",
    )
    assert shadow.escalation == "too_large" and shadow.p_true is None
    assert server.calls == []
    [entry] = lines
    assert entry["escalation"] == "too_large" and entry["p_true"] is None
    assert entry["value"] is True


async def test_shadow_other_decision_error_raises_and_records_nothing():
    model = StubDecisions(lambda state, qs: {}).model()
    lines: list[dict] = []
    with pytest.raises(DecisionResponseError):
        await ask_shadow(YES_NO, "x", decision_model=model, record=lines.append)
    assert lines == []


async def test_shadow_choice_records_probabilities():
    server = choice_stub({"result": 0.6, "method": 0.3, "other": 0.1})
    lines: list[dict] = []
    shadow = await ask_shadow(
        CHOICE,
        "s",
        decision_model=server.model(),
        record=lines.append,
        value="method",
        llm_model="m",
    )
    assert shadow.decision_value == "result"
    assert lines[0]["probabilities"] == {"result": 0.6, "method": 0.3, "other": 0.1}


async def test_shadow_refuses_a_value_that_is_not_an_answer():
    with pytest.raises(QuestionError):
        await ask_shadow(
            YES_NO,
            "x",
            decision_model=decision_stub(0.5).model(),
            record=lambda e: None,
            value="maybe",
        )


async def test_shadow_a_model_name_without_a_value_is_refused():
    with pytest.raises(QuestionError):
        await ask_shadow(
            YES_NO,
            "x",
            decision_model=decision_stub(0.5).model(),
            record=lambda e: None,
            llm_model="m",
        )


async def test_shadow_record_has_the_same_keys_as_ask_plus_pairing(llm):
    server = decision_stub(0.7)
    asked: list[dict] = []
    await ask(
        YES_NO,
        "t",
        gate=Gate.shadow(),
        decision_model=server.model(),
        model="m",
        record=asked.append,
    )
    shadowed: list[dict] = []
    await ask_shadow(
        YES_NO,
        "t",
        decision_model=server.model(),
        record=shadowed.append,
        value=True,
        llm_model="m",
    )
    assert set(shadowed[0]) == set(asked[0]) | {"paired"}
