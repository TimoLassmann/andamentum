"""``--decision-record``: the decision model's answer to the recheck question,
recorded beside the LLM's verdict. Shadow mode: the review does not change.

Everything is offline: the review's agents are stubbed (as in
``pipeline/tests/test_graph.py``) and the decision model is a ``StubDecisions``.
"""

from __future__ import annotations

import json
import types
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console

from andamentum.core.decisions import DecisionModel
from andamentum.core.decisions.testing import StubDecisions, noul_answer
from andamentum.core.questions import input_hash
from andamentum.whetstone import cli as cli_mod
from andamentum.whetstone.pipeline import review_document
from andamentum.whetstone.pipeline.consolidate import _Consolidation
from andamentum.whetstone.pipeline.extract import _ClaimSpans, _Requote
from andamentum.whetstone.pipeline.gaps import Demand, _DemandList, _Holds
from andamentum.whetstone.pipeline.recheck_question import recheck_state
from andamentum.whetstone.pipeline.review import _CriterionFindings, _RawFinding
from andamentum.whetstone.pipeline.synth import StructuredReview
from andamentum.whetstone.renderers import render_html, render_markdown

SRC = (
    "# Introduction\n\nWe propose a fast method.\n\n"
    "# Results\n\nWe achieve 95% accuracy on the benchmark.\n"
)
BASE = ["draft.md", "--model", "stub:none", "--out", "review.md"]


class Calls:
    """Counts every stubbed LLM call, by agent name."""

    def __init__(self) -> None:
        self.names: list[str] = []


def _stubs(calls: Calls, *, demands: list[Demand], holds: bool = True) -> ExitStack:
    def router(defn, _model):
        name = defn.name

        class _Agent:
            def output_validator(self, fn):
                return fn

            async def run(self, _prompt, **_kwargs):
                calls.names.append(name)
                if name == "extract_claims":
                    out = _ClaimSpans(claims=["We propose a fast method."])
                elif name == "requote":
                    out = _Requote(quote="")
                elif name == "gap_analysis":
                    out = _DemandList(demands=demands)
                elif name == "recheck":
                    out = _Holds(holds=holds)
                elif name == "consolidate":
                    out = _Consolidation(groups=[])
                elif name in ("synthesise", "critique_revise"):
                    out = StructuredReview(
                        synopsis="A short paper.",
                        strengths=["clear"],
                        weaknesses=["no baseline"],
                    )
                else:
                    out = _CriterionFindings(findings=[])
                return types.SimpleNamespace(output=out)

        return _Agent()

    def review_agent(criterion, _agent_model):
        class _Agent:
            def output_validator(self, fn):
                return fn

            async def run(self, _prompt, **_kwargs):
                calls.names.append("criterion")
                return types.SimpleNamespace(
                    output=_CriterionFindings(
                        findings=[
                            _RawFinding(
                                issue=f"{criterion.name}: no baseline",
                                quote="We achieve 95% accuracy on the benchmark.",
                                severity="major",
                            ),
                            _RawFinding(
                                issue=f"{criterion.name}: vague claim",
                                quote="We propose a fast method.",
                                severity="minor",
                            ),
                        ]
                    )
                )

        return _Agent()

    stack = ExitStack()
    for m in ("extract", "gaps", "consolidate", "synth"):
        stack.enter_context(
            patch(f"andamentum.whetstone.pipeline.{m}.build_pydantic_ai_agent", new=router)
        )
        stack.enter_context(
            patch(f"andamentum.whetstone.pipeline.{m}.resolve_model", new=lambda x: None)
        )
    stack.enter_context(
        patch("andamentum.whetstone.pipeline.review._build_agent", new=review_agent)
    )
    return stack


def _decision(p: float = 0.9) -> StubDecisions:
    return StubDecisions(lambda state, qs: {k: noul_answer(p) for k in qs})


async def _review(
    calls: Calls,
    *,
    decision_model: DecisionModel | None = None,
    decision_record: Path | None = None,
    demands: list[Demand] | None = None,
    holds: bool = True,
    source: str = SRC,
):
    counter = iter(range(10**6))
    # Finding ids are random; a fixed sequence makes two runs comparable.
    fixed_ids = patch(
        "andamentum.whetstone.schemas.uuid.uuid4",
        new=lambda: types.SimpleNamespace(hex=f"{next(counter):032x}"),
    )
    with fixed_ids, _stubs(
        calls,
        demands=[Demand(kind="recheck", finding_index=0)]
        if demands is None
        else demands,
        holds=holds,
    ):
        return await review_document(
            source,
            model="stub:none",
            cap=1,
            document_type="academic",
            editor=False,
            decision_model=decision_model,
            decision_record=decision_record,
        )


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# (a) the review is identical -------------------------------------------------


@pytest.mark.parametrize("holds", [True, False])
async def test_the_review_and_every_rendering_are_identical_with_and_without_the_record(
    tmp_path: Path, holds: bool
) -> None:
    plain = await _review(Calls(), holds=holds)
    server = _decision(0.1 if holds else 0.9)  # the decision model disagrees
    recorded = await _review(
        Calls(),
        decision_model=server.model(),
        decision_record=tmp_path / "r.jsonl",
        holds=holds,
    )
    assert server.calls  # it was asked
    assert recorded.model_dump_json() == plain.model_dump_json()
    assert render_markdown(recorded) == render_markdown(plain)
    assert render_html(recorded) == render_html(plain)
    # a dropped finding stays dropped, a kept one stays kept
    assert len(recorded.findings) == len(plain.findings)


# (b) paired records ----------------------------------------------------------


async def test_one_paired_record_per_rechecked_finding_with_both_answers(
    tmp_path: Path,
) -> None:
    server = _decision(0.83)
    path = tmp_path / "r.jsonl"
    demands = [
        Demand(kind="recheck", finding_index=0),
        Demand(kind="recheck", finding_index=1, detail="second"),
    ]
    await _review(
        Calls(),
        decision_model=server.model(),
        decision_record=path,
        demands=demands,
        holds=False,
    )
    paired = [e for e in _lines(path) if e["paired"]]
    assert len(paired) == 2
    for e in paired:
        assert e["question"] == "finding_borne_out"
        assert (e["step"], e["value"], e["llm_model"]) == ("llm", False, "stub:none")
        assert (e["p_true"], e["decision_value"]) == (0.83, True)
        assert e["shadow"] is True and e["escalation"] == "band"
        assert e["decision_model"] == server.name
        assert e["decision_model_digest"] == server.digest
    assert len({e["input_hash"] for e in paired}) == 2
    # the state is the message the production recheck sends
    asked_states = [str(state) for state, _ in server.calls]
    assert all(s.startswith("FINDING: ") and "\nQUOTE: " in s for s in asked_states)
    assert paired[0]["input_hash"] == input_hash(asked_states[0])


async def test_the_recorded_state_is_the_one_put_to_the_decision_model() -> None:
    assert recheck_state("i", "q", "t").startswith("FINDING: i\nQUOTE: 'q'")


# (c) unpaired records --------------------------------------------------------


async def test_every_other_finding_gets_an_unpaired_record(tmp_path: Path) -> None:
    server = _decision(0.4)
    path = tmp_path / "r.jsonl"
    result = await _review(
        Calls(), decision_model=server.model(), decision_record=path, holds=True
    )
    entries = _lines(path)
    paired = [e for e in entries if e["paired"]]
    unpaired = [e for e in entries if not e["paired"]]
    assert len(paired) == 1
    assert unpaired, "the findings the recheck did not cover are recorded"
    for e in unpaired:
        assert (e["step"], e["value"], e["llm_model"]) == (None, None, None)
        assert (e["p_true"], e["decision_value"]) == (0.4, False)
    # one request per record, one record per finding that reached the end
    # of the gap loop (the rechecked one was kept, so it is among them)
    assert len(server.calls) == len(entries)
    assert len(entries) == len(result.findings)


async def test_a_dropped_finding_is_paired_not_unpaired(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    await _review(
        Calls(), decision_model=_decision().model(), decision_record=path, holds=False
    )
    [paired] = [e for e in _lines(path) if e["paired"]]
    assert paired["value"] is False
    # it left the list, so it is not also asked about alone
    assert paired["input_hash"] not in {
        e["input_hash"] for e in _lines(path) if not e["paired"]
    }


# (d) no extra LLM call -------------------------------------------------------


async def test_shadow_mode_makes_no_extra_llm_call(tmp_path: Path) -> None:
    plain, recorded = Calls(), Calls()
    await _review(plain)
    await _review(
        recorded, decision_model=_decision().model(), decision_record=tmp_path / "r"
    )
    assert recorded.names == plain.names
    assert "recheck" in plain.names


async def test_the_decision_model_is_asked_one_request_at_a_time(
    tmp_path: Path,
) -> None:
    import asyncio

    in_flight = 0
    peak = 0

    def respond(state, questions):
        return {k: noul_answer(0.5) for k in questions}

    server = StubDecisions(respond)
    inner = server._handle

    async def watched(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0)
        try:
            return await inner(request)
        finally:
            in_flight -= 1

    server._handle = watched  # type: ignore[method-assign]
    await _review(
        Calls(), decision_model=server.model(), decision_record=tmp_path / "r.jsonl"
    )
    assert server.calls and peak == 1


# (f) a decision-model failure raises -----------------------------------------


async def test_a_decision_model_error_raises_and_is_not_logged_and_skipped(
    tmp_path: Path,
) -> None:
    from andamentum.core.decisions import DecisionResponseError

    broken = StubDecisions(lambda state, qs: {}).model()  # answers nothing
    with pytest.raises(DecisionResponseError):
        await _review(
            Calls(), decision_model=broken, decision_record=tmp_path / "r.jsonl"
        )


async def test_a_too_large_request_is_recorded_and_the_run_continues(
    tmp_path: Path,
) -> None:
    draft = tmp_path / "long.md"
    # The Introduction (the section a finding is checked against) is too large
    # to put to the decision model; the Results section is not.
    draft.write_text(
        SRC.replace(
            "fast method.\n", "fast method.\n\n" + "Filler sentence. " * 5000 + "\n"
        )
    )
    long_source = str(draft)
    path = tmp_path / "r.jsonl"
    server = _decision()
    result = await _review(
        Calls(),
        decision_model=server.model(),
        decision_record=path,
        source=long_source,
    )
    assert result.findings
    entries = _lines(path)
    large = [e for e in entries if e["escalation"] == "too_large"]
    small = [e for e in entries if e["escalation"] != "too_large"]
    assert large and small
    assert all(e["p_true"] is None and e["decision_value"] is None for e in large)
    assert all(e["p_true"] is not None for e in small)
    assert len(server.calls) == len(small)  # a too-large request is never sent


# (g) nothing asked, nothing written ------------------------------------------


async def test_with_no_decision_model_and_no_record_no_decision_request_is_made(
    tmp_path: Path,
) -> None:
    server = _decision()
    await _review(Calls())
    # a decision model with no record path is not asked either
    await _review(Calls(), decision_model=server.model())
    assert server.calls == []
    assert list(tmp_path.iterdir()) == []


async def test_a_record_path_without_a_decision_model_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="decision_model"):
        await _review(Calls(), decision_record=tmp_path / "r.jsonl")
    assert not (tmp_path / "r.jsonl").exists()


async def test_the_record_file_is_appended_to(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    path.write_text('{"earlier": true}\n')
    await _review(Calls(), decision_model=_decision().model(), decision_record=path)
    first = _lines(path)
    assert first[0] == {"earlier": True} and len(first) > 1


# (e) flag rules and exit codes -----------------------------------------------


def _args(argv: list[str]):
    return cli_mod.build_parser().parse_args(
        argv if argv[0] in cli_mod._COMMANDS else ["review", *argv]
    )


def test_the_flag_defaults_to_off() -> None:
    assert _args(BASE).decision_record is None


def test_the_flag_without_a_decision_model_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_mod._validate_args(
            _args([*BASE, "--decision-record", str(tmp_path / "r.jsonl")])
        )
    assert exc.value.code == 2
    assert "--decision-model" in capsys.readouterr().err


def test_the_flag_with_a_decision_model_is_accepted_even_with_a_stated_type(
    tmp_path: Path,
) -> None:
    cli_mod._validate_args(
        _args(
            [
                *BASE,
                "--decision-model",
                "nimble:9b",
                "--decision-record",
                str(tmp_path / "r.jsonl"),
                "--document-type",
                "essay",
            ]
        )
    )


@pytest.mark.parametrize("target", ["folder", "missing"])
def test_a_record_path_that_cannot_be_written_is_a_usage_error_before_the_run(
    tmp_path: Path, target: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path if target == "folder" else tmp_path / "nope" / "r.jsonl"
    with pytest.raises(SystemExit) as exc:
        cli_mod._validate_args(
            _args(
                [
                    *BASE,
                    "--decision-model",
                    "nimble:9b",
                    "--decision-record",
                    str(path),
                ]
            )
        )
    assert exc.value.code == 2
    assert "cannot be written" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["revise", "checklist", "panel"])
def test_only_review_takes_the_flag(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    extra = ["--until", "x"] if command == "revise" else []
    extra += ["--i-am-the-author"] if command == "panel" else []
    with pytest.raises(SystemExit) as exc:
        _args([command, *BASE, *extra, "--decision-record", "r.jsonl"])
    assert exc.value.code == 2
    assert "unrecognized arguments: --decision-record" in capsys.readouterr().err


async def test_the_cli_hands_the_path_to_the_review_and_closes_nothing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}

    async def fake_review(_source, **kwargs):
        from andamentum.whetstone.schemas import ReviewResult

        seen.update(kwargs)
        return ReviewResult(summary="Stubbed.", findings=[])

    monkeypatch.setattr("andamentum.whetstone.pipeline.review_document", fake_review)
    draft = tmp_path / "draft.md"
    draft.write_text(SRC)
    record = tmp_path / "r.jsonl"
    handle = _decision().model()
    with patch.object(DecisionModel, "open", AsyncMock(return_value=handle)):
        await cli_mod._run(
            _args(
                [
                    str(draft),
                    "--model",
                    "stub:none",
                    "--no-references",
                    "--decision-model",
                    "nimble:9b",
                    "--decision-record",
                    str(record),
                    "--out",
                    str(tmp_path / "out.md"),
                ]
            ),
            Console(stderr=True),
        )
    assert seen["decision_record"] == record
    assert seen["decision_model"] is handle

    seen.clear()
    await cli_mod._run(
        _args(
            [str(draft), "--model", "stub:none", "--no-references", "--out",
             str(tmp_path / "out2.md")]
        ),
        Console(stderr=True),
    )
    assert seen["decision_record"] is None and seen["decision_model"] is None


# the decision model reaches the review run ------------------------------------


async def test_review_document_passes_the_decision_model_to_the_review_run(
    tmp_path: Path,
) -> None:
    draft = tmp_path / "draft.md"
    draft.write_text(SRC)
    handle = _decision().model()
    run = AsyncMock(return_value=None)
    with patch("andamentum.whetstone.pipeline.graph.run_review", new=run):
        await review_document(str(draft), model="stub:none", decision_model=handle)
    assert run.await_args is not None
    assert run.await_args.kwargs["decision_model"] is handle
