"""The revision loop, end to end, with a real .docx on disk.

The reviewer (``review_document``) is replaced by a script of reviews, because
it is tested on its own; the reviser is the real ``run_text`` call over a stub
model that rewrites the text it is sent, the gate is the real gate, and only
``judge_compare`` is patched. Nothing calls a model.
"""

from __future__ import annotations

import re
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, get_args
from unittest.mock import AsyncMock, patch

import pytest
from docx import Document

from andamentum.core.agents import TextCutError
from andamentum.core.tests._text_stub import TextStub
from andamentum.whetstone import Source
from andamentum.whetstone.revise import (
    FIXED_CONDITION_TEXT,
    FigureRef,
    RevisionCheck,
    RevisionSpec,
    revise_document,
)
from andamentum.whetstone.revise.word_text import (
    _with_edits,
    parse_word_text,
    read_word_text,
)
from andamentum.whetstone.schemas import Finding, ReviewResult

ORIGINAL = "The evidence layer earns its place in the analysis."
SECOND = "We sampled twelve participants across three sites."
SOURCES = [Source("table.csv", "site,n\nA,12\nB,30")]


def _docx(path: Path, *, second: str = SECOND) -> Path:
    document = Document()
    document.add_heading("Methods", level=1)
    document.add_paragraph(ORIGINAL)
    document.add_paragraph(second)
    document.save(str(path))
    return path


def _finding(title: str = "Vague claim", severity: str = "major", category: str = "Claims"):
    return Finding(
        title=title, severity=severity, confidence="medium",  # type: ignore[arg-type]
        rationale="It says nothing a reader can check.", category=category,
    )  # fmt: skip


def _document_of(prompt: str) -> str:
    return re.search(r"<document>\n(.*)\n</document>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]


def reviser(*replacements: tuple[str, str]) -> TextStub:
    """A reviser that rewrites the document it is sent."""

    def respond(_instructions: str, prompt: str) -> str:
        text = _document_of(prompt)
        for old, new in replacements:
            text = text.replace(old, new)
        return text

    return TextStub(respond)


class Script:
    """The reviews of successive rounds; the last one repeats."""

    def __init__(self, *rounds: list[Finding]) -> None:
        self.rounds = list(rounds)
        self.kwargs: list[dict[str, Any]] = []
        self.texts: list[str] = []

    async def __call__(self, document: Any, **kwargs: Any) -> ReviewResult:
        index = min(len(self.kwargs), len(self.rounds) - 1)
        self.kwargs.append(kwargs)
        self.texts.append(document.text)
        findings = [*self.rounds[index], *kwargs["extra_findings"]]
        return ReviewResult(findings=findings)


def judge(winner: str = "b") -> AsyncMock:
    return AsyncMock(
        return_value=SimpleNamespace(winner=winner, confidence=0.9, order_consistent=True)
    )


def patched(script: Script, mock: AsyncMock) -> ExitStack:
    stack = ExitStack()
    stack.enter_context(
        patch("andamentum.whetstone.revise.loop.review_document", script)
    )
    stack.enter_context(patch("andamentum.llm_judge.judge_compare", mock))
    return stack


async def run(path: Path | str, stub: TextStub, script: Script, mock: AsyncMock, **kwargs):
    kwargs.setdefault("spec", RevisionSpec(check="structure"))
    with patched(script, mock):
        return await revise_document(
            str(path), model=cast(Any, stub.model), confirm_own_draft=True, **kwargs
        )


# ── the round limit ───────────────────────────────────────────────────

_MANY = [
    _finding("Vague claim", "major"),
    _finding("Loose wording", "moderate"),
    _finding("Unclear method", "moderate"),
    _finding("Small slip", "minor"),
]


async def test_structure_at_the_round_limit_is_a_normal_end(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")

    def respond(_instructions: str, prompt: str) -> str:
        return _document_of(prompt) + " It was checked."

    stub = TextStub(respond)
    script = Script(_MANY[:3], [*_MANY[:2], _finding("New one", "major")])
    result = await run(
        path, stub, script, judge("b"), spec=RevisionSpec(check="structure", max_rounds=2)
    )
    assert result.stop == "rounds_done" and result.finished
    assert not result.condition_met
    assert result.revisions_kept == 2 and len(stub.calls) == 2
    assert [f.title for f in result.open_findings] == ["Vague claim", "Loose wording", "New one"]
    assert "3 major or moderate" in result.reason and "2 revision" in result.reason


async def test_a_judged_condition_at_the_round_limit_is_still_cap_reached(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    script = Script([_finding("Flow", "major", "Condition")])
    result = await run(
        path, stub, script, judge("b"),
        spec=RevisionSpec(check="judged", text="the flow is correct", max_rounds=1),
    )  # fmt: skip
    assert result.stop == "cap_reached" and not result.finished


async def test_a_refused_rewrite_under_structure_is_still_no_gain(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    result = await run(
        path, stub, Script(_MANY), judge("tie"),
        spec=RevisionSpec(check="structure", max_rounds=2),
    )  # fmt: skip
    assert result.stop == "no_gain" and not result.finished


# ── kept, and the condition met ─────────────────────────────────────────


async def test_a_kept_revision_then_a_clean_review_meets_the_condition(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    script = Script([_finding()], [])
    result = await run(path, stub, script, judge("b"))

    assert result.stop == "condition_met" and result.condition_met
    assert len(result.rounds) == 2
    first, last = result.rounds
    assert first.gate is not None and first.gate.kept
    assert last.gate is None and last.condition_holds
    assert result.revisions_kept == 1
    assert "improves the fit of the model" in result.text
    assert result.open_findings == []
    # round 2 reviewed the revised text, not the first one
    assert "earns its place" in script.texts[0]
    assert "improves the fit" in script.texts[1]
    assert first.revise_requests == 1


async def test_the_edits_reproduce_the_final_text_and_write_tracked_changes(
    tmp_path: Path,
) -> None:
    from andamentum.whetstone.revise.word_text import write_tracked_changes

    from .test_revise_word_diff import accept_all

    path = _docx(tmp_path / "draft.docx")
    stub = reviser(
        ("earns its place", "improves the fit of the model"),
        (SECOND, "We sampled twelve participants at three sites."),
    )
    result = await run(path, stub, Script([_finding()], []), judge("b"))

    word_text = read_word_text(path)
    wanted = "\n".join(
        b.text.strip() for b in parse_word_text(result.text) if b.kind != "table"
    )
    assert _with_edits(word_text.projection, result.edits) == wanted
    assert len(result.edits) == 2 and result.unhandled == []

    out = tmp_path / "revised.docx"
    write_tracked_changes(
        path, edits=result.edits, reviewed_text=word_text.projection,
        output_path=out, author="reviser (AI)",
    )  # fmt: skip
    accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
    assert accepted.text == result.text


async def test_a_new_heading_is_reported_as_not_carried(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = TextStub(
        lambda _i, prompt: _document_of(prompt).replace(
            SECOND, f"## Sampling\n\n{SECOND}"
        )
    )
    result = await run(path, stub, Script([_finding()], []), judge("b"))
    assert result.stop == "condition_met"
    assert result.unhandled, "what the edits cannot carry is listed, never dropped"
    assert any("Sampling" in line for line in result.unhandled)


# ── stops ───────────────────────────────────────────────────────────────


async def test_a_tie_stops_with_no_gain_and_keeps_the_first_text(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    result = await run(path, stub, Script([_finding()]), judge("tie"))
    assert result.stop == "no_gain"
    assert result.text == result.first_text and result.edits == []
    assert result.rounds[0].gate is not None and not result.rounds[0].gate.kept
    assert "judge" in result.reason
    assert [f.title for f in result.open_findings] == ["Vague claim"]


async def test_a_code_check_refusal_stops_and_the_judge_is_not_called(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "earns its place [TO FILL: effect size]"))
    mock = judge("b")
    result = await run(path, stub, Script([_finding()]), mock)
    assert result.stop == "no_gain"
    assert result.rounds[0].gate.reason == "placeholders"  # type: ignore[union-attr]
    mock.assert_not_called()
    assert result.text == result.first_text


def _first_attempt_adds_a_number(replacement: str) -> TextStub:
    """A reviser whose first answer adds a number no source gives; a retry is
    told the refusal and writes *replacement* instead."""

    def respond(_instructions: str, prompt: str) -> str:
        text = _document_of(prompt)
        if "was refused" in prompt:
            return text.replace("earns its place", replacement)
        return text.replace("earns its place", "earns its place by 77 percent")

    return TextStub(respond)


async def test_a_code_refusal_gets_one_retry_that_is_kept(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = _first_attempt_adds_a_number("improves the fit of the model")
    out = tmp_path / "rounds"
    result = await run(path, stub, Script([_finding()], []), judge("b"), out=out)
    assert result.stop == "condition_met" and result.revisions_kept == 1
    first = result.rounds[0]
    assert first.retried and first.gate is not None and first.gate.kept
    assert first.revise_requests == 2
    assert len(stub.calls) == 2
    retry_prompt = stub.calls[1][1]
    assert "refused: numbers" in retry_prompt and "77" in retry_prompt
    assert "must not appear" in retry_prompt
    assert "was refused" not in stub.calls[0][1]
    assert "improves the fit of the model" in result.text
    folder = out / "round-01"
    assert "77 percent" in (folder / "revision-refused.md").read_text()
    assert '"numbers"' in (folder / "gate-refused.json").read_text()
    assert "improves the fit" in (folder / "revision.md").read_text()
    assert '"kept": true' in (folder / "gate.json").read_text()
    assert not result.rounds[1].retried


async def test_a_refused_retry_stops_with_no_gain(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = _first_attempt_adds_a_number("earns its place by 88 percent")
    mock = judge("b")
    result = await run(path, stub, Script([_finding()]), mock)
    assert result.stop == "no_gain" and result.text == result.first_text
    assert result.rounds[0].retried and not result.rounds[0].gate.kept  # type: ignore[union-attr]
    assert result.rounds[0].gate.reason == "numbers"  # type: ignore[union-attr]
    assert len(stub.calls) == 2, "at most one retry per round"
    mock.assert_not_called()


async def test_a_judge_refusal_gets_no_retry(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    result = await run(path, stub, Script([_finding()]), judge("tie"))
    assert result.stop == "no_gain"
    assert not result.rounds[0].retried
    assert len(stub.calls) == 1


async def test_the_retry_is_made_once_per_round_not_once_per_run(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")

    def respond(_instructions: str, prompt: str) -> str:
        text = _document_of(prompt)
        if "was refused" in prompt:
            return text + " The sites differ in size."
        return text + " Twelve sites gave 99 results."

    stub = TextStub(respond)
    result = await run(
        path, stub, Script([_finding()]), judge("b"),
        spec=RevisionSpec(check="structure", max_rounds=2),
    )  # fmt: skip
    assert [r.retried for r in result.rounds if r.gate is not None] == [True, True]
    assert result.revisions_kept == 2
    assert len(stub.calls) == 4


async def test_the_cap_counts_revisions_and_the_last_text_is_reviewed(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    script = Script([_finding()])  # never clean
    result = await run(
        path, stub, script, judge("b"), spec=RevisionSpec(check="structure", max_rounds=1)
    )
    assert result.stop == "rounds_done"
    assert len(stub.calls) == 1, "one revision"
    assert len(script.kwargs) == 2, "and the revised text was reviewed"
    assert result.rounds[-1].gate is None
    assert "improves the fit" in result.text
    assert result.open_findings


async def test_the_condition_can_hold_at_the_cap(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    result = await run(
        path, stub, Script([_finding()], []), judge("b"),
        spec=RevisionSpec(check="structure", max_rounds=1),
    )  # fmt: skip
    assert result.stop == "condition_met"


async def test_a_clean_first_review_changes_nothing(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser()
    mock = judge("b")
    result = await run(path, stub, Script([_finding("Typo", "minor")]), mock)
    assert result.stop == "condition_met" and len(result.rounds) == 1
    assert stub.calls == [] and result.edits == []
    mock.assert_not_called()


async def test_the_condition_holds_once_and_the_loop_stops(tmp_path: Path) -> None:
    """No second confirmation: one clean review ends the run."""
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    script = Script([_finding()], [], [_finding()])  # a third review would be unclean
    result = await run(path, stub, script, judge("b"))
    assert result.stop == "condition_met"
    assert len(script.kwargs) == 2


async def test_citations_with_no_reference_list_is_unresolvable_before_any_round(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    script = Script([_finding()])
    stub = reviser()
    result = await run(
        path, stub, script, judge("b"), spec=RevisionSpec(check="citations")
    )
    assert result.stop == "unresolvable"
    assert "No reference list" in result.reason
    assert result.rounds == [] and script.kwargs == [] and stub.calls == []


async def test_a_figure_the_text_never_names_is_unresolvable(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    spec = RevisionSpec(
        check="figures",
        figures=(FigureRef(label="Figure 7", path=tmp_path / "f.png"),),
        figure_model="m",
    )
    result = await run(path, reviser(), Script([_finding()]), judge("b"), spec=spec)
    assert result.stop == "unresolvable" and "Figure 7" in result.reason
    assert result.rounds == []


async def test_figure_mismatches_are_findings_and_the_condition_holds_when_none_remain(
    tmp_path: Path,
) -> None:
    from andamentum.whetstone.revise.figures import (
        FigureCheckResult,
        FigureTextMatch,
        FigureTextReport,
    )

    path = _docx(tmp_path / "draft.docx", second="Figure 1 shows the sampling sites.")

    def report(ok: bool) -> FigureTextReport:
        match = FigureTextMatch(
            matches_description=ok,
            discrepancies=[] if ok else ["the image shows four sites"],
            confidence=0.9,
        )
        return FigureTextReport(checks=[FigureCheckResult(label="Figure 1", matched=match)])

    checker = AsyncMock(side_effect=[report(False), report(True)])
    spec = RevisionSpec(
        check="figures",
        figures=(FigureRef(label="Figure 1", path=tmp_path / "f.png"),),
        figure_model="m",
    )
    stub = reviser(("shows the sampling sites", "shows the four sampling sites"))
    with patch("andamentum.whetstone.revise.conditions.check_figure_text_match", checker):
        result = await run(path, stub, Script([]), judge("b"), spec=spec)
    assert result.stop == "condition_met", result.reason
    assert "the image shows four sites" in stub.calls[0][1]
    assert "four sampling sites" in result.text


async def test_a_cut_revision_raises_and_is_never_taken_for_a_whole_document(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = TextStub(lambda _i, p: _document_of(p), finish_reason="length")
    with pytest.raises(TextCutError):
        await run(path, stub, Script([_finding()]), judge("b"))


# ── what reaches the reviser, the reviewer and the judge ────────────────


async def test_sources_and_findings_reach_the_reviser(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    mock = judge("b")
    await run(
        path, stub, Script([_finding("Vague claim")], []), mock,
        sources=SOURCES, instructions="Keep the passive voice.",
    )  # fmt: skip
    [(instructions, prompt)] = stub.calls
    assert '<source name="table.csv">' in prompt and "B,30" in prompt
    assert "title: Vague claim" in prompt and "severity: major" in prompt
    assert ORIGINAL in _document_of(prompt)
    assert "Keep the passive voice." in instructions
    assert re.search(
        r"The document is (\d+) words now\. The revision must be between (\d+) and (\d+)",
        instructions,
    )
    assert mock.await_args_list[-1].kwargs["context"].count('<source name="table.csv">') == 1


async def test_the_loop_passes_length_slack_to_the_gate_and_the_prompt(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "earns its place " + "and more " * 8))
    result = await run(path, stub, Script([_finding()]), judge("b"), length_slack=0.1)
    assert result.rounds[0].gate.reason == "length"  # type: ignore[union-attr]
    match = re.search(
        r"is (\d+) words now\. The revision must be between (\d+) and (\d+)",
        stub.calls[0][0],
    )
    assert match
    now, low, high = map(int, match.groups())
    assert (low, high) == (round(now * 0.9), round(now * 1.1))


async def test_the_thinking_level_reaches_the_review_the_rewrite_and_the_judge(
    tmp_path: Path,
) -> None:
    from andamentum.whetstone.revise import reviser as reviser_module

    path = _docx(tmp_path / "draft.docx")
    asked: list[Any] = []
    real = reviser_module.run_text

    async def recording(prompt: str, **kwargs: Any) -> Any:
        asked.append(kwargs.get("thinking"))
        return await real(prompt, **kwargs)

    script, mock = Script([_finding()], []), judge("b")
    with patch.object(reviser_module, "run_text", recording):
        await run(path, reviser(("earns", "takes")), script, mock, thinking="none")
        await run(path, reviser(("earns", "takes")), Script([_finding()], []), judge("b"))
    assert script.kwargs[0]["thinking"] == "none"
    assert mock.call_args.kwargs["thinking"] == "none"
    assert asked == ["none", None]  # no level given: none is asked for


async def test_a_judge_win_in_one_order_only_stops_with_its_own_reason(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    mock = AsyncMock(
        return_value=SimpleNamespace(winner="b", confidence=0.5, order_consistent=False)
    )
    stub = reviser(("earns its place", "improves the fit of the model"))
    result = await run(path, stub, Script([_finding()]), mock)
    assert result.stop == "no_gain" and result.text == result.first_text
    assert result.rounds[0].gate.reason == "judge_order"  # type: ignore[union-attr]
    assert "judge_order" in result.reason


async def test_a_word_output_forbids_new_headings_for_a_markdown_input() -> None:
    text = f"# Methods\n\n{ORIGINAL}\n\n{SECOND}\n"
    plain = reviser(("earns", "earned"))
    await run(text, plain, Script([_finding()], []), judge())
    assert "is for a Word file" not in plain.calls[0][0]
    word = reviser(("earns", "earned"))
    await run(text, word, Script([_finding()], []), judge(), word_output=True)
    assert "is for a Word file" in word.calls[0][0]


async def test_a_word_input_forbids_new_headings_and_a_markdown_input_does_not(
    tmp_path: Path,
) -> None:
    word = reviser(("earns its place", "improves the fit of the model"))
    await run(_docx(tmp_path / "w.docx"), word, Script([_finding()], []), judge())
    assert "is for a Word file" in word.calls[0][0]
    markdown = reviser(("earns", "earned"))
    text = f"# Methods\n\n{ORIGINAL}\n\n{SECOND}\n"
    await run(text, markdown, Script([_finding()], []), judge())
    assert "is for a Word file" not in markdown.calls[0][0]


async def test_extra_findings_reach_the_review_and_the_reviser(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    seen: list[str] = []

    async def units(text: str) -> list[Finding]:
        seen.append(text)
        return [_finding("Unit is missing", "moderate", "Units")] if len(seen) == 1 else []

    stub = reviser(("twelve participants", "twelve participants (counted per site)"))
    script = Script([])
    result = await run(path, stub, script, judge("b"), extra_findings=units)
    assert result.stop == "condition_met" and len(seen) == 2, result.reason
    assert [f.title for f in script.kwargs[0]["extra_findings"]] == ["Unit is missing"]
    assert "title: Unit is missing" in stub.calls[0][1]
    assert seen[1] == result.text


async def test_the_review_is_asked_for_no_editor_and_gets_the_extra_criteria(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    script = Script([_finding("Flow", "major", "Condition")], [])
    stub = reviser(("earns its place", "improves the fit of the model"))
    spec = RevisionSpec(text="the flow is correct", check="judged")
    await run(path, stub, script, judge("b"), spec=spec, depth="deep")
    kwargs = script.kwargs[0]
    assert kwargs["editor"] is False and kwargs["depth"] == "deep"
    [criterion] = kwargs["extra_criteria"]
    assert criterion.name == "Condition" and "the flow is correct" in criterion.questions[0]


async def test_a_judged_condition_looks_only_at_findings_under_its_criterion(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx")
    other = _finding("Unrelated", "major", "Claims")
    result = await run(
        path, reviser(), Script([other]), judge("b"),
        spec=RevisionSpec(text="the flow is correct", check="judged"),
    )  # fmt: skip
    assert result.stop == "condition_met"
    assert "the flow is correct" in result.rounds[0].condition_reason


async def test_what_the_code_checks_still_find_is_left_for_the_authors(
    tmp_path: Path,
) -> None:
    path = _docx(tmp_path / "draft.docx", second=SECOND + " [CITE: sampling method]")
    stub = reviser(("earns its place", "improves the fit of the model"))
    result = await run(path, stub, Script([_finding()], []), judge("b"))
    assert result.left_for_authors == ["placeholders: [CITE: sampling method]"]


async def test_the_out_folder_holds_one_folder_per_round(tmp_path: Path) -> None:
    path = _docx(tmp_path / "draft.docx")
    stub = reviser(("earns its place", "improves the fit of the model"))
    out = tmp_path / "rounds"
    with patched(Script([_finding()], []), judge("b")):
        await revise_document(
            str(path), model=cast(Any, stub.model), confirm_own_draft=True,
            spec=RevisionSpec(check="structure"), out=out,
        )  # fmt: skip
    one, two = sorted(out.iterdir())
    assert {p.name for p in one.iterdir()} == {"review.json", "revision.md", "gate.json"}
    assert {p.name for p in two.iterdir()} == {"review.json"}
    assert "improves the fit" in (one / "revision.md").read_text()


async def test_peer_review_material_is_refused_before_any_call(tmp_path: Path) -> None:
    from andamentum.whetstone import ConfidentialityMarkerError

    document = Document()
    document.add_paragraph("Reviewer Instructions: do not share. Manuscript ID: 123")
    path = tmp_path / "m.docx"
    document.save(str(path))
    script = Script([_finding()])
    with patched(script, judge()), pytest.raises(ConfidentialityMarkerError):
        await revise_document(str(path), model=cast(Any, reviser().model))
    assert script.kwargs == []


# ── a markdown input stays markdown ─────────────────────────────────────

MARKDOWN = """\
# Apollo pilot

## Background

The pilot ran at **three** sites and the team kept a log.

### Sites

- Houston, the first site
- Perth, the second site

1. Recruit participants
2. Measure the outcome

| site | n |
|---|---|
| A | 12 |
| B | 30 |

```python
print("## not a heading")
```

The method was applied once.
"""
CHANGED = MARKDOWN.replace("applied once", "applied twice")


async def test_a_markdown_input_comes_back_as_markdown_apart_from_the_changed_sentence(
    tmp_path: Path,
) -> None:
    stub = reviser(("applied once", "applied twice"))
    result = await run(MARKDOWN, stub, Script([_finding()], []), judge("b"), word_output=True)
    assert result.stop == "condition_met" and result.revisions_kept == 1
    assert result.first_text == MARKDOWN
    assert result.text == CHANGED.strip()
    # the reviser was sent the markdown, not a text form of a file
    assert _document_of(stub.calls[0][1]) == MARKDOWN
    assert "it is markdown" in stub.calls[0][0]


async def test_a_markdown_input_writes_tracked_changes_that_accept_to_the_final_text(
    tmp_path: Path,
) -> None:
    from andamentum.whetstone import ReviewedDocument
    from andamentum.whetstone.revise.word_text import write_tracked_changes

    from .test_revise_word_diff import accept_all

    stub = reviser(("applied once", "applied twice"))
    document = ReviewedDocument.from_markdown(MARKDOWN)
    try:
        with patched(Script([_finding()], []), judge("b")):
            result = await revise_document(
                document, model=cast(Any, stub.model), confirm_own_draft=True,
                spec=RevisionSpec(check="structure"), word_output=True,
            )  # fmt: skip
        assert result.unhandled == [] and len(result.edits) == 1
        out = tmp_path / "r.docx"
        write_tracked_changes(
            document.docx_path, edits=result.edits,
            reviewed_text=read_word_text(document.docx_path).projection,
            output_path=out, author="reviser (AI)",
        )  # fmt: skip
        accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
        final = ReviewedDocument.from_markdown(result.text)
        try:
            assert accepted.projection == read_word_text(final.docx_path).projection
        finally:
            final.cleanup()
    finally:
        document.cleanup()


async def test_the_gate_and_the_reviewer_see_the_markdown(tmp_path: Path) -> None:
    mock = judge("b")
    script = Script([_finding()], [])
    await run(MARKDOWN, reviser(("applied once", "applied twice")), script, mock)
    # round 2 reviewed the revised markdown (through its own projection)
    assert "applied twice" in script.texts[1]
    judged = mock.await_args_list[0].args
    assert all("- Houston, the first site\n- Perth" in text for text in judged[:2])


# ── the document type is classified once ────────────────────────────────


async def test_the_document_type_is_classified_once_for_all_rounds() -> None:
    from andamentum.whetstone import ReviewedDocument

    calls: list[int] = []

    async def classify(**_kw: Any) -> str:
        calls.append(1)
        return "report"

    findings = [[_finding()], [_finding()], []]
    reviewer_calls: list[ReviewResult] = []

    async def review_text(*_a: Any, **_kw: Any) -> ReviewResult:
        found = findings[len(reviewer_calls)]
        result = ReviewResult(findings=found)
        reviewer_calls.append(result)
        return result

    stub = TextStub(
        lambda _i, prompt: _document_of(prompt) + " More."
        if len(reviewer_calls) == 1
        else _document_of(prompt).replace("More.", "More!")
    )
    document = ReviewedDocument.from_markdown(f"# Methods\n\n{ORIGINAL}\n")
    try:
        with (
            patch("andamentum.whetstone._document_type.classify", classify),
            patch("andamentum.whetstone.review.api.review_text", review_text),
            patch("andamentum.llm_judge.judge_compare", judge("b")),
        ):
            result = await revise_document(
                document, model=cast(Any, stub.model), confirm_own_draft=True,
                spec=RevisionSpec(check="structure"), length_slack=1.0,
            )  # fmt: skip
    finally:
        document.cleanup()
    assert len(reviewer_calls) == 3, "three reviews, two revisions"
    assert result.revisions_kept == 2
    assert calls == [1], "the classifier ran in the first round only"


# ── RevisionSpec: the fixed wording of the checks that need no text ──


def test_a_fixed_check_needs_no_text_and_gets_its_fixed_wording() -> None:
    for check in ("structure", "citations"):
        spec = RevisionSpec(check=check)
        assert spec.text == FIXED_CONDITION_TEXT[check]


def test_a_caller_text_is_kept_for_a_fixed_check() -> None:
    assert RevisionSpec(text="no loose ends", check="structure").text == "no loose ends"


def test_a_judged_condition_needs_a_text() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="needs `text`"):
        RevisionSpec(check="judged")
    with pytest.raises(ValidationError, match="needs `text`"):
        RevisionSpec(text="   ")


def test_every_fixed_check_has_its_wording() -> None:
    assert set(FIXED_CONDITION_TEXT) == set(get_args(RevisionCheck)) - {"judged"}
    spec = RevisionSpec(
        check="figures",
        figures=(FigureRef(label="Figure 1", path=Path("fig1.png")),),
        figure_model="m",
    )
    assert spec.text == FIXED_CONDITION_TEXT["figures"]
