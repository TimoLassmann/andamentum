"""andamentum.paper: the project read, the number check, the keep-only-gains loop."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

import andamentum.paper as paper_package
from andamentum.core.agents import TextResult
from andamentum.paper import api, cli
from andamentum.paper.numbers import unmatched_numbers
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


async def test_a_missing_brief_is_a_project_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ProjectError, match="brief is required"):
        await read_project(tmp_path / "empty")


# ── the number check ─────────────────────────────────────────────────────


def test_numbers_match_after_rounding_percent_and_scientific_forms():
    inputs = "rr 2.6312, share 0.143, p 1.2e-05, genes 20097"
    draft = (
        "The ratio was 2.63 and 14.3% of sites; P = 1.2 × 10^-5 over 20,097 genes. "
        "Phase 2 began in 2024. A new value of 3.57 appears."
    )
    assert unmatched_numbers(draft, inputs=inputs) == ["3.57"]


def test_small_integers_and_years_are_not_checked():
    assert unmatched_numbers("In 2019 we ran 3 phases.", inputs="") == []


def test_csv_cells_are_separate_numbers():
    row = "phase,x_yes,n_yes,p\n1,783,1031,5.920611344606371e-08\n"
    draft = "In all, 783 of 1,031 pairs advanced (P = 5.9 × 10⁻⁸)."
    assert unmatched_numbers(draft, inputs=row) == []


def test_forms_scales_and_rounding_are_forgiven():
    inputs = 'share,"count"\n0.2449,"2236441"\nrate 14%\np 1e-300\nrr 2.625\n'
    draft = (
        "24.5% of 2.24 million pairs; a rate of 0.14; P < 10^-300; "
        "RR 2.63 or 2.62 or 2.6."
    )
    assert unmatched_numbers(draft, inputs=inputs) == []


def test_labels_are_not_checked_and_new_values_are_reported():
    draft = "Table 12 and Figure 31 in Section 4.2 (version 11) show 3.57 and 412."
    assert unmatched_numbers(draft, inputs="rr 2.63") == ["3.57", "412"]


# ── the loop ─────────────────────────────────────────────────────────────


def _answer(text: str) -> TextResult:
    return TextResult(
        text=text, input_tokens=120, output_tokens=40, requests=1, seconds=0.5
    )


class Script:
    """Stands in for the three model steps and records what they got."""

    def __init__(self, *, reviews, winners, revisions):
        self.reviews = list(reviews)
        self.winners = list(winners)
        self.revisions = list(revisions)
        self.steps: list[str] = []

    async def run_text(self, prompt, *, model, instructions):
        if instructions == api.WRITE_INSTRUCTIONS:
            self.steps.append("draft")
            return _answer("# Apollo\n\nThe ratio was 2.63.\n")
        if instructions == api.REVIEW_INSTRUCTIONS:
            self.steps.append("review")
            assert "# TABLE results/yield.csv" in prompt and "# PAPER" in prompt
            return _answer("\n".join(self.reviews.pop(0)))
        assert instructions == api.REVISE_INSTRUCTIONS
        self.steps.append("revise")
        assert "# REVIEWER FINDINGS" in prompt and "# CURRENT PAPER" in prompt
        return _answer(self.revisions.pop(0))

    async def compare(self, before, after, *, brief, model, log, path):
        self.steps.append("compare")
        path.write_text("{}")
        return self.winners.pop(0), 0.8


async def test_the_single_review_reads_severity_lines_and_sees_the_data(
    tmp_path, monkeypatch
):
    seen: dict[str, str] = {}

    async def fake(prompt, *, model, instructions):
        seen["prompt"] = prompt
        assert instructions == api.REVIEW_INSTRUCTIONS
        return _answer(
            "[major] The ratio 2.71 is not in the table, 'ratio was 2.71', use 2.63\n"
            "- [moderate] Methods omit the sites\n[minor] Title is long\nnoise"
        )

    monkeypatch.setattr(api, "run_text", fake)
    project = await read_project(_project(tmp_path))
    out = tmp_path / "r.md"
    lines = await api._review(
        "# A", project=project, model="m", log=api.RunLog(tmp_path / "l"), path=out
    )
    logged = json.loads((tmp_path / "l").read_text().splitlines()[0])
    assert logged["step"] == "review" and logged["model"] == "m"
    assert (logged["input_tokens"], logged["output_tokens"]) == (120, 40)
    assert (logged["requests"], logged["seconds"]) == (1, 0.5)
    assert [line[:10] for line in lines] == ["[major] Th", "[moderate]"]
    assert "# TABLE results/yield.csv" in seen["prompt"] and "# PAPER" in seen["prompt"]
    assert out.read_text().startswith("[major]")


@pytest.fixture
def script(monkeypatch):
    def install(**kw):
        s = Script(**kw)
        monkeypatch.setattr(api, "run_text", s.run_text)
        monkeypatch.setattr(api, "_compare", s.compare)
        return s

    return install


async def test_a_better_revision_is_kept_and_a_clean_review_stops(tmp_path, script):
    s = script(
        reviews=[["[major] Vague: say which sites"], []],
        winners=["b"],
        revisions=["# Apollo\n\nAt the north site the ratio was 2.63."],
    )
    result = await api.write_paper(_project(tmp_path), out=tmp_path / "out", model="m")
    assert s.steps == ["draft", "review", "revise", "compare", "review"]
    assert result.stop_reason == "review_clean"
    assert [r.kept for r in result.rounds] == [True, False]
    assert "north site" in result.paper.read_text()
    assert (tmp_path / "out" / "paper-00.md").is_file()
    steps = [
        json.loads(line)["step"] for line in (tmp_path / "out" / "log.jsonl").open()
    ]
    assert steps[-1] == "stop" and "decision" in steps


async def test_a_revision_the_judge_does_not_prefer_is_dropped(tmp_path, script):
    script(reviews=[["[moderate] x"]], winners=["a"], revisions=["# Apollo\n\nWorse."])
    result = await api.write_paper(_project(tmp_path), out=tmp_path / "out", model="m")
    assert result.stop_reason == "no_gain"
    assert result.paper.read_text() == "# Apollo\n\nThe ratio was 2.63."


async def test_a_revision_with_more_invented_numbers_is_dropped(tmp_path, script):
    script(
        reviews=[["[major] add effect sizes"]],
        winners=["b"],
        revisions=["# Apollo\n\nThe ratio was 2.63, up 41.7% on 3.88."],
    )
    result = await api.write_paper(_project(tmp_path), out=tmp_path / "out", model="m")
    assert result.rounds[0].unmatched_after == 2 and not result.rounds[0].kept
    assert result.stop_reason == "no_gain"


async def test_the_cap_ends_a_run_that_keeps_improving(tmp_path, script):
    script(
        reviews=[["[major] a"], ["[major] b"]],
        winners=["b", "b"],
        revisions=["# A\n\nOne.", "# A\n\nTwo."],
    )
    result = await api.write_paper(
        _project(tmp_path),
        out=tmp_path / "out",
        model="m",
        max_rounds=2,
    )
    assert result.stop_reason == "cap_reached" and len(result.rounds) == 2


async def test_a_cut_draft_stops_the_run_and_no_paper_is_written(
    tmp_path, monkeypatch
):
    from andamentum.core.agents import TextCutError

    async def cut(prompt, *, model, instructions):
        raise TextCutError("the model stopped at 50 tokens")

    monkeypatch.setattr(api, "run_text", cut)
    out = tmp_path / "out"
    with pytest.raises(TextCutError):
        await api.write_paper(_project(tmp_path), out=out, model="m")
    assert not list(out.glob("paper*.md"))


async def test_a_cut_revision_stops_the_run_and_is_not_kept(tmp_path, monkeypatch):
    from andamentum.core.agents import TextCutError

    async def fake(prompt, *, model, instructions):
        if instructions == api.WRITE_INSTRUCTIONS:
            return _answer("# Apollo\n\nThe ratio was 2.63.\n")
        if instructions == api.REVIEW_INSTRUCTIONS:
            return _answer("[major] Vague: say which sites")
        raise TextCutError("the model stopped at 50 tokens")

    monkeypatch.setattr(api, "run_text", fake)
    out = tmp_path / "out"
    with pytest.raises(TextCutError):
        await api.write_paper(_project(tmp_path), out=out, model="m")
    assert [p.name for p in out.glob("paper*.md")] == ["paper-00.md"]


def test_a_cut_answer_exits_4(tmp_path, monkeypatch, capsys):
    from andamentum.core.agents import TextCutError

    async def cut(prompt, *, model, instructions):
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


# ── layering ─────────────────────────────────────────────────────────────

ALLOWED = {
    "andamentum.core",
    "andamentum.whetstone",
    "andamentum.llm_judge",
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
                    if top in {"andamentum.whetstone", "andamentum.llm_judge"}:
                        assert node.module == top, (path.name, node.module)
