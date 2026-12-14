"""andamentum.paper: the project read, the draft call and the hand-off to the revise loop."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

import andamentum.paper as paper_package
from andamentum.core.agents import TextResult
from andamentum.whetstone import RevisionResult, RevisionSpec
from andamentum.whetstone.revise import GateResult, RoundRecord, StoppedReason
from andamentum.whetstone.schemas import ReviewResult
from andamentum.paper import api, cli
from andamentum.paper.project import ProjectError, read_project

PACKAGE = Path(paper_package.__file__).parent


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "apollo-study"
    (root / "sources").mkdir(parents=True)
    (root / "results").mkdir()
    (root / "brief.md").write_text("# Apollo\n\nDoes SaltLog predict yield?\n")
    (root / "sources" / "notes.md").write_text("Jane Doe sampled 14 rivers.\n")
    (root / "results" / "yield.csv").write_text("site,rr\nnorth,2.6312\nsouth,0.143\n")
    (root / "results" / ".hidden.csv").write_text("x\n1\n")
    return root


# ── the project ──────────────────────────────────────────────────────────


async def test_every_file_is_read_and_labelled(tmp_path):
    project = await read_project(_project(tmp_path))
    assert [f.name for f in project.files] == ["sources/notes.md", "results/yield.csv"]
    prompt = project.as_prompt()
    assert "# PROJECT DESCRIPTION (brief.md)" in prompt
    assert "# NOTES sources/notes.md" in prompt
    assert "# TABLE results/yield.csv" in prompt and "north,2.6312" in prompt


async def test_every_input_is_a_named_source(tmp_path):
    project = await read_project(_project(tmp_path))
    sources = project.sources()
    assert [s.name for s in sources] == [
        "brief.md",
        "sources/notes.md",
        "results/yield.csv",
    ]
    assert "SaltLog" in sources[0].text and "north,2.6312" in sources[2].text


async def test_a_missing_brief_is_a_project_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ProjectError, match="brief is required"):
        await read_project(tmp_path / "empty")


# ── the loop ─────────────────────────────────────────────────────────────


def _answer(text: str) -> TextResult:
    return TextResult(
        text=text, input_tokens=120, output_tokens=40, requests=1, seconds=0.5
    )


def _gate(kept: bool) -> GateResult:
    return GateResult(
        kept=kept,
        reason="kept" if kept else "judge",
        counts_before={"numbers": 0},
        counts_after={"numbers": 0},
        words_before=5,
        words_after=9,
        judge_winner="b" if kept else "a",
    )


def _revision(
    *,
    stop: StoppedReason = "condition_met",
    text="# Apollo\n\nNorth ratio 2.63.",
    rounds=(),
):
    return RevisionResult(
        spec=RevisionSpec(check="structure"),
        first_text="# Apollo",
        text=text,
        stop=stop,
        reason="no major or moderate problems remain",
        rounds=list(rounds),
        edits=[],
        unhandled=[],
        open_findings=[],
        left_for_authors=[],
    )


def _round(n, *, gate=None, holds=False):
    return RoundRecord(
        round=n,
        review=ReviewResult(),
        quotes_dropped=0,
        condition_holds=holds,
        condition_reason="",
        gate=gate,
    )


@pytest.fixture
def stubbed(monkeypatch):
    """The draft call and the loop, stubbed; records what each got."""
    seen: dict = {}

    async def fake_text(prompt, *, model, instructions, thinking=None):
        seen["draft_prompt"] = prompt
        seen["draft_thinking"] = thinking
        seen["draft_instructions"] = instructions
        return _answer("# Apollo\n\nThe ratio was 2.63.\n")

    async def fake_loop(document, **kwargs):
        seen["document"] = document
        seen["kwargs"] = kwargs
        return seen["result"]

    monkeypatch.setattr(api, "run_text", fake_text)
    monkeypatch.setattr("andamentum.whetstone.revise_document", fake_loop)
    return seen


async def test_the_draft_holds_every_source_and_goes_to_the_loop(tmp_path, stubbed):
    stubbed["result"] = _revision(
        rounds=[_round(1, gate=_gate(True)), _round(2, holds=True)]
    )
    result = await api.write_paper(
        _project(tmp_path), out=tmp_path / "out", model="m", depth="quick"
    )
    prompt = stubbed["draft_prompt"]
    assert "Does SaltLog predict yield?" in prompt
    assert "Jane Doe sampled 14 rivers." in prompt and "north,2.6312" in prompt
    assert stubbed["draft_instructions"] == api.WRITE_INSTRUCTIONS
    assert stubbed["document"].text.startswith("Apollo")
    assert "The ratio was 2.63." in stubbed["document"].text
    kw = stubbed["kwargs"]
    assert kw["depth"] == "quick" and kw["model"] == "m"
    assert [s.name for s in kw["sources"]] == [
        "brief.md",
        "sources/notes.md",
        "results/yield.csv",
    ]
    assert "[CITE:" in kw["instructions"] and "[TO FILL:" in kw["instructions"]
    assert kw["spec"].check == "structure" and kw["spec"].max_rounds == 4
    assert kw["out"] == tmp_path / "out" / "rounds"
    assert (tmp_path / "out" / "draft.md").is_file()
    assert result.paper.read_text() == "# Apollo\n\nNorth ratio 2.63."
    assert result.stop_reason == "condition_met"
    assert [r.kept for r in result.rounds] == [True, None]


async def test_result_json_lists_rounds_and_gate_records(tmp_path, stubbed):
    stubbed["result"] = _revision(
        stop="no_gain",
        text="# Apollo\n\nThe ratio was 2.63, up 41.7%.",
        rounds=[_round(1, gate=_gate(False))],
    )
    result = await api.write_paper(_project(tmp_path), out=tmp_path / "out", model="m")
    saved = json.loads((tmp_path / "out" / "result.json").read_text())
    assert saved["stop_reason"] == "no_gain"
    assert saved["rounds"][0]["gate"]["reason"] == "judge"
    assert saved["rounds"][0]["kept"] is False
    assert result.unmatched_numbers == ["41.7"] or "41.7" in " ".join(
        result.unmatched_numbers
    )


async def test_a_cut_draft_stops_the_run_and_no_paper_is_written(tmp_path, monkeypatch):
    from andamentum.core.agents import TextCutError

    async def cut(prompt, *, model, instructions, thinking=None):
        raise TextCutError("the model stopped at 50 tokens")

    monkeypatch.setattr(api, "run_text", cut)
    out = tmp_path / "out"
    with pytest.raises(TextCutError):
        await api.write_paper(_project(tmp_path), out=out, model="m")
    assert not list(out.glob("*.md"))


def test_a_cut_answer_exits_4(tmp_path, monkeypatch, capsys):
    from andamentum.core.agents import TextCutError

    async def cut(prompt, *, model, instructions, thinking=None):
        raise TextCutError("the model stopped at 50 tokens")

    monkeypatch.setattr(api, "run_text", cut)
    code = cli.main(
        [str(_project(tmp_path)), "-o", str(tmp_path / "out"), "--model", "m"]
    )
    assert code == 4 and "TextCutError" in capsys.readouterr().err


# ── the command ──────────────────────────────────────────────────────────


def test_a_non_empty_out_exits_2_before_any_model_call(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("x")
    assert cli.main([str(_project(tmp_path)), "-o", str(out), "--model", "m"]) == 2


def test_a_missing_project_exits_3(tmp_path, capsys):
    code = cli.main([str(tmp_path / "nope"), "-o", str(tmp_path / "o"), "--model", "m"])
    assert code == 3 and "does not exist" in capsys.readouterr().err


async def test_the_thinking_level_reaches_the_draft_and_the_loop(tmp_path, stubbed):
    stubbed["result"] = _revision(rounds=[_round(1, holds=True)])
    await api.write_paper(
        _project(tmp_path), out=tmp_path / "out", model="m", thinking="none"
    )
    assert stubbed["draft_thinking"] == "none"
    assert stubbed["kwargs"]["thinking"] == "none"


def test_thinking_is_a_flag_with_four_values_and_no_default():
    parser = cli.build_parser()
    assert parser.parse_args(["p", "-o", "o", "--model", "m"]).thinking is None
    args = parser.parse_args(["p", "-o", "o", "--model", "m", "--thinking", "none"])
    assert args.thinking == "none"
    with pytest.raises(SystemExit):
        parser.parse_args(["p", "-o", "o", "--model", "m", "--thinking", "off"])


def test_depth_is_a_flag_with_three_values_and_there_is_no_review_flag():
    parser = cli.build_parser()
    assert parser.parse_args(["p", "-o", "o", "--model", "m"]).depth == "standard"
    with pytest.raises(SystemExit):
        parser.parse_args(["p", "-o", "o", "--model", "m", "--depth", "x"])
    with pytest.raises(SystemExit):
        parser.parse_args(["p", "-o", "o", "--model", "m", "--review", "single"])


# ── layering ─────────────────────────────────────────────────────────────

ALLOWED = {
    "andamentum.core",
    "andamentum.whetstone",
    "andamentum.harvest",
    "andamentum",
}


def test_paper_uses_only_the_public_names_of_its_neighbours():
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                if node.module.startswith("andamentum"):
                    top = ".".join(node.module.split(".")[:2])
                    assert top in ALLOWED, (path.name, node.module)
                    if top in {"andamentum.whetstone"}:
                        assert node.module == top, (path.name, node.module)
