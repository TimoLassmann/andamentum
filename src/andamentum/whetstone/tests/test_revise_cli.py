"""The ``revise`` command: flag validation, plus end-to-end checks that the
command drives the revision loop and exits with the right code.

Most of this file mirrors ``test_reviewer_cli.py``'s pattern: parse with the
real parser, then call ``_validate_args`` directly and check the exit code
and message — the argument-time refusals, with no review run at all. The
end-to-end tests mirror ``test_cli_review_wiring.py`` instead: they stub
``review_document`` at the loop's own import site (not the pydantic-ai
agents underneath it — that round-by-round behaviour is
``test_revise_loop.py``'s job) and check that ``_run`` writes real output and
exits with the right code.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from docx import Document
from rich.console import Console

from andamentum.whetstone import cli as cli_mod
from andamentum.whetstone.revise import FIXED_CONDITION_TEXT
from andamentum.whetstone.schemas import Finding, ReviewResult
from andamentum.whetstone.sources import Source

BASE = ["revise", "draft.md", "--model", "stub:none", "--out", "review.md"]
UNTIL = [*BASE, "--until", "the flow is correct"]


def _args(argv: list[str]):
    return cli_mod.build_parser().parse_args(argv)


def _validate(argv: list[str]) -> None:
    cli_mod._validate_args(_args(argv))


def _refused(argv: list[str], capsys: pytest.CaptureFixture[str], *, code: int = 2) -> str:
    with pytest.raises(SystemExit) as exc:
        _validate(argv)
    assert exc.value.code == code
    return capsys.readouterr().err


# ── the stop condition ────────────────────────────────────────────────────


def test_a_condition_in_words_is_accepted() -> None:
    args = _args(UNTIL)
    cli_mod._validate_args(args)
    assert (args.until, args.until_clean) == ("the flow is correct", None)


@pytest.mark.parametrize("check", ["structure", "citations"])
def test_until_clean_needs_no_text(check: str) -> None:
    args = _args([*BASE, "--until-clean", check])
    cli_mod._validate_args(args)
    assert (args.until, args.until_clean) == (None, check)


def test_one_of_until_and_until_clean_is_required(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused(BASE, capsys)
    assert "one of the arguments --until --until-clean is required" in err


def test_until_and_until_clean_are_mutually_exclusive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused([*UNTIL, "--until-clean", "structure"], capsys)
    assert "not allowed with argument" in err


def test_an_unknown_until_clean_check_is_refused_by_argparse(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused([*BASE, "--until-clean", "vibes"], capsys)
    assert "invalid choice: 'vibes'" in err


def test_an_empty_condition_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--until needs a condition" in _refused([*BASE, "--until", "  "], capsys)


def test_the_round_cap_is_not_a_flag(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused([*UNTIL, "--max-rounds", "2"], capsys)
    assert "unrecognized arguments: --max-rounds 2" in err


def test_until_clean_citations_refuses_no_references(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused([*BASE, "--until-clean", "citations", "--no-references"], capsys)
    assert err.strip() == (
        "error: --until-clean citations runs the reference check every round; "
        "drop --no-references"
    )


@pytest.mark.parametrize("check", ["structure", "figures"])
def test_no_references_with_another_check_is_accepted(check: str, tmp_path) -> None:
    extra = []
    if check == "figures":
        figure = tmp_path / "fig1.png"
        figure.write_bytes(b"x")
        extra = ["--figure", f"Figure 1={figure}", "--figure-model", "m"]
    _validate([*BASE, "--until-clean", check, "--no-references", *extra])


def test_a_reviewer_list_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused([*UNTIL, "--reviewer", "claims,methods"], capsys)
    assert "revise takes one reviewer, not a list" in err


def test_one_named_reviewer_is_accepted() -> None:
    _validate([*UNTIL, "--reviewer", "reader"])


@pytest.mark.parametrize(
    "flag",
    [
        ["--until", "x"],
        ["--until-clean", "structure"],
        ["--figure", "Figure 1=f.png"],
        ["--figure-model", "m"],
    ],
)
def test_the_revise_flags_are_not_review_flags(
    flag: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    err = _refused(["review", "draft.md", "--model", "m", "--out", "r.md", *flag], capsys)
    assert "unrecognized arguments" in err


def test_revise_runs_the_editor_every_round_so_there_is_no_editor_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "unrecognized arguments: --no-editor" in _refused([*UNTIL, "--no-editor"], capsys)


# ── --figure / --figure-model ─────────────────────────────────────────────


def test_figure_without_until_clean_figures_is_refused(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    figure = tmp_path / "fig1.png"
    figure.write_bytes(b"")
    err = _refused([*UNTIL, "--figure", f"Figure 1={figure}"], capsys)
    assert "--figure only applies to --until-clean figures" in err


def test_figure_model_without_until_clean_figures_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused([*BASE, "--until-clean", "structure", "--figure-model", "m"], capsys)
    assert "--figure-model only applies" in err


def test_until_clean_figures_needs_at_least_one_figure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused(
        [*BASE, "--until-clean", "figures", "--figure-model", "ollama:qwen3.8"], capsys
    )
    assert "needs at least one --figure" in err


def test_until_clean_figures_needs_a_figure_model(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    figure = tmp_path / "fig1.png"
    figure.write_bytes(b"")
    err = _refused(
        [*BASE, "--until-clean", "figures", "--figure", f"Figure 1={figure}"], capsys
    )
    assert "needs --figure-model" in err


def test_a_figure_with_a_missing_file_exits_three(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused(
        [
            *BASE,
            "--until-clean",
            "figures",
            "--figure",
            "Figure 1=does/not/exist.png",
            "--figure-model",
            "ollama:qwen3.8",
        ],
        capsys,
        code=3,
    )
    assert "no such file" in err


def test_a_figure_needs_label_and_equals(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused(
        [
            *BASE,
            "--until-clean",
            "figures",
            "--figure",
            "not-a-label-path-pair",
            "--figure-model",
            "ollama:qwen3.8",
        ],
        capsys,
    )
    assert "is not LABEL=FILE" in err


def test_a_valid_figures_run_is_accepted(tmp_path) -> None:
    figure = tmp_path / "fig1.png"
    figure.write_bytes(b"")
    args = _args(
        [
            *BASE,
            "--until-clean",
            "figures",
            "--figure",
            f"Figure 1={figure}",
            "--figure-model",
            "ollama:qwen3.8",
        ]
    )
    cli_mod._validate_args(args)
    assert args.figures == [("Figure 1", figure)]


# ── end-to-end: the command actually drives the loop ─────────────────────


def _draft(path) -> None:
    document = Document()
    document.add_heading("Methods", level=1)
    document.add_paragraph(
        "The evidence layer earns its place in the analysis because every claim in "
        "the report can be traced to a stored record, and the team found that the "
        "traces made reviews faster and disagreements easier to settle."
    )
    document.save(str(path))


def _finding(severity: str = "major", category: str = "Claims") -> Finding:
    return Finding(
        title="vague", severity=severity, confidence="medium",  # type: ignore[arg-type]
        rationale="x", category=category,
    )  # fmt: skip


class _Reviews:
    """The review of each round: findings in round 1, none after (or always)."""

    def __init__(self, *, always: bool = False, category: str = "Claims") -> None:
        self.always, self.category = always, category
        self.kwargs: list[dict[str, Any]] = []

    async def __call__(self, document: Any, **kwargs: Any) -> ReviewResult:
        self.kwargs.append(kwargs)
        if self.always or len(self.kwargs) == 1:
            return ReviewResult(findings=[_finding(category=self.category)])
        return ReviewResult()


def _reviser(monkeypatch: pytest.MonkeyPatch, replace: str = "earns its keep") -> list:
    """A reviser that rewrites 'earns its place' and records what it was sent."""
    from andamentum.whetstone.revise.reviser import Revision

    sent: list[tuple[str, list[Finding], list[Source]]] = []

    async def fake(text: str, findings: list[Finding], *, sources: Any, **_kw: Any):
        sent.append((text, list(findings), list(sources)))
        return Revision(text.replace("earns its place", replace), 1, 0.1, 10, 10)

    monkeypatch.setattr("andamentum.whetstone.revise.loop.revise_text", fake)
    return sent


def _judge(monkeypatch: pytest.MonkeyPatch, winner: str = "b") -> AsyncMock:
    mock = AsyncMock(
        return_value=SimpleNamespace(winner=winner, confidence=0.9, order_consistent=True)
    )
    monkeypatch.setattr("andamentum.llm_judge.judge_compare", mock)
    return mock


async def _run(argv: list[str]) -> int:
    return await cli_mod._run(_args(argv), Console(stderr=True))


async def test_a_met_condition_writes_text_and_tracked_changes_and_exits_zero(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from andamentum.whetstone.revise.word_text import read_word_text

    from .test_revise_word_diff import accept_all

    source = tmp_path / "draft.docx"
    _draft(source)
    table = tmp_path / "table.csv"
    table.write_text("site,n\nA,12\n")
    brief = tmp_path / "brief.md"
    brief.write_text("Check that every claim is supported.")
    reviews = _Reviews()
    monkeypatch.setattr("andamentum.whetstone.revise.loop.review_document", reviews)
    sent = _reviser(monkeypatch)
    mock = _judge(monkeypatch)

    out_md, out_docx, out_html = (tmp_path / n for n in ("r.md", "r.docx", "r.html"))
    code = await _run(
        [
            "revise", str(source), "--model", "stub:none",
            "-o", str(out_md), "-o", str(out_docx), "-o", str(out_html),
            "--until-clean", "structure", "--brief", f"@{brief}",
            "--source", str(table), "--depth", "deep", "--offline",
        ]
    )  # fmt: skip

    assert code == 0
    assert len(reviews.kwargs) == 2, "one revision, then the condition held once"
    assert {k["guidelines_text"] for k in reviews.kwargs} == {
        "Check that every claim is supported."
    }
    assert {k["depth"] for k in reviews.kwargs} == {"deep"}
    assert [s.name for s in reviews.kwargs[0]["sources"]] == [str(table)]
    assert [s.name for s in sent[0][2]] == [str(table)]
    assert mock.await_args_list[-1].kwargs["context"].count(str(table)) == 1
    final = out_md.read_text()
    assert "earns its keep" in final and "<!-- andamentum-whetstone" in final
    assert "earns its keep" in out_html.read_text()
    accepted = read_word_text(accept_all(out_docx, tmp_path / "accepted.docx"))
    assert "earns its keep" in accepted.text
    assert "earns its place" in read_word_text(source).text, "the input is not changed"
    err = capsys.readouterr().err
    assert FIXED_CONDITION_TEXT["structure"][:20] in err and "condition met" in err


async def test_an_unmet_condition_still_writes_the_last_kept_text_and_exits_one(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "draft.docx"
    _draft(source)
    out = tmp_path / "revised.md"
    monkeypatch.setattr(
        "andamentum.whetstone.revise.loop.review_document", _Reviews(always=True)
    )
    _reviser(monkeypatch)
    _judge(monkeypatch, "tie")
    code = await _run(
        ["revise", str(source), "--model", "stub:none", "-o", str(out),
         "--until-clean", "structure", "--no-references"]
    )  # fmt: skip
    assert code == 1
    assert "earns its place" in out.read_text(), "the output is written all the same"
    err = capsys.readouterr().err
    assert "condition not met" in err and "no_gain" in err
    assert "not kept (judge)" in err and "[major] vague" in err


async def test_the_round_limit_under_structure_exits_zero(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from andamentum.whetstone.revise.reviser import Revision

    source = tmp_path / "draft.docx"
    _draft(source)
    out = tmp_path / "revised.md"
    monkeypatch.setattr(
        "andamentum.whetstone.revise.loop.review_document", _Reviews(always=True)
    )

    async def grow(text: str, findings: list[Finding], **_kw: Any):
        return Revision(text + " It was checked.", 1, 0.1, 10, 10)

    monkeypatch.setattr("andamentum.whetstone.revise.loop.revise_text", grow)
    _judge(monkeypatch, "b")
    code = await _run(
        ["revise", str(source), "--model", "stub:none", "-o", str(out),
         "--until-clean", "structure", "--no-references"]
    )  # fmt: skip
    assert code == 0
    err = capsys.readouterr().err
    assert "rounds done" in err and "rounds_done" in err and "[major] vague" in err


async def test_what_a_word_file_cannot_carry_is_printed_as_not_done(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "draft.docx"
    _draft(source)
    monkeypatch.setattr("andamentum.whetstone.revise.loop.review_document", _Reviews())
    _reviser(monkeypatch, replace="earns its place.\n\n## A new heading\n\nMore text")
    _judge(monkeypatch)
    out = tmp_path / "r.docx"
    code = await _run(
        ["revise", str(source), "--model", "stub:none", "-o", str(out),
         "--until-clean", "structure", "--no-references"]
    )  # fmt: skip
    assert code == 0 and out.exists()
    err = capsys.readouterr().err
    assert "Not done" in err and "headings:" in err


async def test_a_run_that_changes_nothing_copies_the_input_to_the_docx(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "draft.docx"
    _draft(source)
    monkeypatch.setattr(
        "andamentum.whetstone.revise.loop.review_document",
        lambda *_a, **_k: _clean(),
    )
    out = tmp_path / "r.docx"
    code = await _run(
        ["revise", str(source), "--model", "stub:none", "-o", str(out),
         "--until-clean", "structure", "--no-references"]
    )  # fmt: skip
    assert code == 0 and out.read_bytes() == source.read_bytes()


async def _clean() -> ReviewResult:
    return ReviewResult()


@pytest.mark.parametrize(
    ("outputs", "word_output"),
    [(["r.md"], False), (["r.md", "r.HTML"], False), (["r.md", "r.docx"], True)],
)
async def test_the_cli_says_whether_a_docx_is_among_the_outputs(
    tmp_path, monkeypatch: pytest.MonkeyPatch, outputs: list[str], word_output: bool
) -> None:
    seen: dict[str, Any] = {}

    async def fake_revise(_document: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr("andamentum.whetstone.revise.revise_document", fake_revise)
    source = tmp_path / "draft.md"
    source.write_text("# T\n\nSome text.\n")
    argv = ["revise", str(source), "--model", "stub:none", "--until-clean", "structure",
            "--no-references"]  # fmt: skip
    for name in outputs:
        argv += ["-o", str(tmp_path / name)]
    with pytest.raises(SystemExit):
        await _run(argv)
    assert seen["word_output"] is word_output


async def test_until_text_becomes_a_criterion_of_the_review(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "draft.docx"
    _draft(source)
    reviews = _Reviews(category="Condition")
    monkeypatch.setattr("andamentum.whetstone.revise.loop.review_document", reviews)
    _reviser(monkeypatch)
    _judge(monkeypatch)
    code = await _run(
        ["revise", str(source), "--model", "stub:none", "-o", str(tmp_path / "r.md"),
         "--until", "the methods are reproducible", "--no-references"]
    )  # fmt: skip
    assert code == 0
    for kwargs in reviews.kwargs:
        [criterion] = kwargs["extra_criteria"]
        assert "the methods are reproducible" in criterion.questions[0]


@pytest.mark.parametrize("check", ["structure", "citations"])
async def test_until_clean_names_the_check_the_loop_runs(
    tmp_path, monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    """--until-clean KIND reaches revise_document as that check, with its
    fixed wording; the loop itself is stubbed out."""
    seen: dict[str, Any] = {}

    async def fake_revise(_document: Any, *, spec: Any, **_kwargs: Any) -> Any:
        seen["spec"] = spec
        raise RuntimeError("stop here")

    monkeypatch.setattr("andamentum.whetstone.revise.revise_document", fake_revise)
    source = tmp_path / "draft.docx"
    _draft(source)
    argv = ["revise", str(source), "--model", "stub:none", "--out", str(tmp_path / "r.md")]
    with pytest.raises(SystemExit) as exc:
        await cli_mod._run(
            _args([*argv, "--until-clean", check, "--offline"]), Console(stderr=True)
        )
    assert exc.value.code == 4
    assert seen["spec"].check == check
    assert seen["spec"].text == FIXED_CONDITION_TEXT[check]
