"""Tests of the benchmark harness on invented documents; no model, no download.

Run with ``uv run pytest benchmarks/unify`` (the default ``uv run pytest`` only
collects ``src/andamentum``).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from benchmarks.unify import bench

RUNS = {
    "run_0/final_info.json": {"apollo": {"means": {"loss": 0.4321, "accuracy": 0.9154}}},
    "run_1/final_info.json": {"apollo": {"means": {"loss": 0.3987, "accuracy": 0.9312}}},
}
PAPER = """\
Apollo: a small study of salt logging
ABSTRACT
We present Apollo, a method for the SaltLog task. Apollo reaches a loss of 0.3987.
1 INTRODUCTION
Salt logging is hard (Doe et al., 2021). Earlier systems had a higher loss on this task, near 0.61.
2 RESULTS
Table 1 lists every run and Table 2 the ablations. Figure 1 shows the curves.
The baseline has a loss of 0.4321 and an accuracy of 91.54 percent.
Apollo has a loss of 0.3987, which is better than the baseline by 0.0334, and an accuracy of 0.9312.
Training time increased from 12.5 to 14.75 minutes in the second run.
3 DISCUSSION
Jane Doe checked the logs by hand. Accuracy is 0.9312 in the best run.
"""
# Plants keep a distance from each other, so the invented paper needs some length.
FILLER = "The crew wrote each entry of the log by hand and a second person read it again on the same day."
PAPER = PAPER.replace(". ", f". {FILLER} ").replace(".\n", f". {FILLER}\n")


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data folder in the layout `fetch` writes, with one document of each set."""
    root = tmp_path / "data"
    repo = root / "ai_scientist" / "repo"
    parsed = repo / "review_ai_scientist" / "parsed_ai_papers" / "manual_papers"
    parsed.mkdir(parents=True)
    (parsed / "20240101_000000_apollo.txt").write_text(PAPER, encoding="utf-8")
    for name, value in RUNS.items():
        path = repo / "example_papers" / "apollo" / name
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    (repo / "example_papers" / "apollo" / "notes.txt").write_text("Run 1 uses SaltLog v2.\n")

    paper = root / "paperaudit" / bench.PA_ROOT / "ICLR_25" / "7-SaltLog"
    paper.mkdir(parents=True)
    blocks = ["# SaltLog", "The pump ran for 40 hours at a steady rate.", "It never failed."]
    content = [{"type": "text", "text": t} for t in blocks]
    content.insert(1, {"type": "image_url", "image_url": "ignored"})
    (paper / "paper_final.json").write_text(json.dumps({"content": content}))
    edits = [
        {"corruption_type": "evidence", "difficulty": "easy",
         "target_find": "ran for 40 hours at a steady rate", "replacement": "ran for 90 hours at a steady rate"},
        {"corruption_type": "claim", "target_find": "It never failed.", "replacement": "It never failed in any test."},
        {"corruption_type": "claim", "target_find": "not in the paper", "replacement": "x"},
    ]  # fmt: skip
    (paper / bench.PA_EDITS).write_text(json.dumps({"audit_log": {"edits": edits}}))

    project = root / "paperwritingbench" / "iclr2025_apollo"
    (project / "figures").mkdir(parents=True)
    (project / "idea_sparse.md").write_text("Idea: log salt with Apollo.\n")
    (project / "experimental_log.md").write_text(
        "| run | loss |\n|---|---|\n| base | 0.4321 |\n| apollo | 0.3987 |\n\n"
        "| run | minutes |\n|---|---|\n| base | 12.50 |\n"
    )
    (project / "figures" / "info.json").write_text('{"figure_1": "Loss curves."}')
    (project / "reference.md").write_text("# Apollo\n\n## Abstract\n\nLoss 0.3987.\n" + "word " * 50)

    tiers = {
        "review": [{"id": "ai_scientist/apollo"}, {"id": "paperaudit/ICLR_25/7"}],
        "write": [{"id": "paperwritingbench/iclr2025_apollo"}],
    }
    manifest = {"revisions": {}, **{m: {"smoke": e, "dev": [], "holdout": []} for m, e in tiers.items()}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(bench, "MANIFEST", path)
    return root


def plant(data: Path, out: Path, seed: int = 1) -> list[dict[str, Any]]:
    assert bench.main(["plant", "--tier", "smoke", "--seed", str(seed), "--data", str(data), "-o", str(out)]) == 0
    return bench.load_planted(out)


def test_planting_is_exact_and_seeded(data: Path, tmp_path: Path) -> None:
    first, again = plant(data, tmp_path / "a"), plant(data, tmp_path / "b")
    assert [d["plants"] for d in first] == [d["plants"] for d in again]
    assert [d["plants"] for d in first] != [d["plants"] for d in plant(data, tmp_path / "c", seed=2)]
    for doc in first:
        planted = doc["path"].read_text()
        clean = (doc["path"].parent / "clean.md").read_text()
        assert planted != clean
        for p in doc["plants"]:
            assert planted[p["start"] : p["end"]] == p["new"]
            assert clean[p["clean_start"] : p["clean_end"]] == p["original"] != p["new"]
            assert clean.count(p["target"]) == 1
        restored = planted
        for p in sorted(doc["plants"], key=lambda p: -p["start"]):
            restored = restored[: p["start"]] + p["original"] + restored[p["end"] :]
        assert restored == clean


def test_generated_plants_follow_the_rotation_and_raise_the_checks(data: Path, tmp_path: Path) -> None:
    apollo = plant(data, tmp_path / "p")[0]
    assert apollo["sources"].keys() == {"notes.txt", "run_0__final_info.json", "run_1__final_info.json"}
    assert "## ABSTRACT" in apollo["path"].read_text() and "## 2 RESULTS" in apollo["path"].read_text()
    kinds = [p["kind"] for p in sorted(apollo["plants"], key=lambda p: p["clean_start"])]
    # No interval in the paper: broken_interval falls back to wrong_number.
    # The fifth is abstract_body, or the next kind when the abstract's one number is taken.
    assert sorted(kinds)[1:] == ["scale_slip", "wrong_number", "wrong_number", "wrong_run"]
    assert sorted(kinds)[0] in ("abstract_body", "direction_flip")
    notes = [p["note"] for p in apollo["plants"]]
    assert sum("fell back from broken_interval" in n for n in notes) == 1
    assert ("fell back from abstract_body" in notes) == ("direction_flip" in kinds)
    for p in apollo["plants"]:
        assert p["needs_sources"] == (p["kind"] in bench.KINDS[:4])
        if p["kind"] in ("wrong_number", "scale_slip"):
            assert p["raises"] == ["numbers"] and p["source_file"].endswith("final_info.json")
        if p["kind"] == "wrong_run":  # a real value of another run: the number check cannot see it
            assert p["raises"] == [] and p["source_key"]


def test_each_kind_plants_on_its_own() -> None:
    sources = {name: json.dumps(value) for name, value in RUNS.items()}
    text = PAPER.replace("0.4321 and", "0.4321 (0.41-0.45) and")
    for kind in bench.KINDS:
        edit = getattr(bench.Planter(text, sources, random.Random(3)), kind)()
        assert edit is not None and edit.kind == kind and text[edit.start : edit.end] != edit.new
    cite = bench.Planter(text, sources, random.Random(3)).placeholder()
    assert cite and cite.new == "[CITE]" and text[cite.start : cite.end] == "(Doe et al., 2021)"
    flip = bench.Planter(text, sources, random.Random(3)).direction_flip()
    assert flip and {text[flip.start : flip.end], flip.new} in ({"higher", "lower"}, {"better", "worse"}, {"increased", "decreased"})


def test_set_edits_are_applied_once_and_skipped_when_absent(data: Path, tmp_path: Path) -> None:
    saltlog = plant(data, tmp_path / "p")[1]
    assert sorted((p["kind"], p["original"], p["new"]) for p in saltlog["plants"]) == [
        ("claim", "failed.", "failed in any test."),
        ("evidence", "40", "90"),
    ]
    summary = json.loads((tmp_path / "p" / "plant.json").read_text())["documents"][1]
    assert (summary["set_edits"], summary["set_edits_usable"], summary["skipped"]) == (3, 2, 3)
    assert "ignored" not in saltlog["path"].read_text()


def test_checks() -> None:
    sources = {"t.csv": "arm,mean,low,high\na,0.52,0.41,0.63\n"}
    text = "Effect 0.52 (0.41-0.63), then 0.52 (0.41-0.99). See [CITE: source] and [TO FILL]."
    assert bench.check_intervals(text, sources) == ["0.52 (0.41-0.99)"]
    assert bench.check_placeholders(text, sources) == ["[CITE: source]", "[TO FILL]"]
    assert bench.check_numbers(text, sources) == ["0.99"]
    assert bench.run_checks(text, {}) == {"numbers": 0, "intervals": 0, "placeholders": 2}


def test_score_counts_a_plant_as_found_only_by_a_short_overlapping_quote() -> None:
    text = "Alpha is 0.50 here. Beta rose to 9.99 there. Gamma stays."
    at = text.index("9.99")
    plants = [{"start": at, "end": at + 4, "new": "9.99"}]

    def finding(start: int | None, end: int | None, chars: int, body: str = "wrong") -> dict[str, Any]:
        return {"text": body, "quotes": [{"start": start, "end": end, "chars": chars}]}

    hit = bench.score_review(plants, [finding(at - 8, at + 2, 10), finding(0, 5, 5)], text)
    assert (hit["found"], hit["near"], hit["findings"], hit["matched"]) == ([True], [False], 2, 1)
    long = bench.score_review(plants, [finding(0, len(text), bench.QUOTE_LIMIT + 1)], text)
    assert (long["found"], long["matched"], long["quotes_too_long"]) == ([False], 0, 1)
    beside = text.index("Beta")
    near = bench.score_review(plants, [finding(beside, beside + 4, 4, "9.99 is not in the table")], text)
    assert (near["found"], near["near"]) == ([False], [True])
    other = bench.score_review(plants, [finding(0, 5, 5, "9.99 is wrong"), finding(None, None, 7)], text)
    assert (other["found"], other["near"], other["no_located_quote"], other["quotes_not_located"]) == ([False], [False], 1, 1)


async def _fake_arm(path: Path, sources: dict[str, str], *, model: str) -> dict[str, Any]:
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    await Agent(TestModel(custom_output_text="ok")).run("review")  # metered like a real call
    text, plants = path.read_text(), json.loads((path.parent / "plants.json").read_text())
    first = plants[0]
    quote = text[max(0, first["start"] - 10) : first["end"] + 10]
    _fake_arm.calls += 1  # type: ignore[attr-defined]
    return {"findings": [
        {"title": "wrong value", "text": "wrong", "quotes": [quote]},
        {"title": "invented", "text": "nothing", "quotes": ["this text is not in the document"]},
    ]}  # fmt: skip


def test_review_score_report_and_resume(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setitem(bench.ARMS, "fake", _fake_arm)
    _fake_arm.calls = 0  # type: ignore[attr-defined]
    planted, run = tmp_path / "planted", tmp_path / "run"
    docs = plant(data, planted)
    review = ["review", "--planted", str(planted), "--arm", "fake", "--model", "m", "-o", str(run)]
    assert bench.main(review) == 0 and bench.main(review) == 0
    assert _fake_arm.calls == 2  # type: ignore[attr-defined]  # the second run skipped both
    assert bench.main(["score", str(run)]) == 0
    arm = json.loads((run / "score.json").read_text())["arms"]["fake"]
    total = sum(len(d["plants"]) for d in docs)
    assert arm["recall"]["all"] == [2, total] and arm["reviews"] == 2
    assert arm["recall"]["set:ai_scientist"] == [1, 5] and arm["recall"]["with sources"][1] == 4
    assert (arm["findings"], arm["matched"], arm["other_findings"], arm["no_located_quote"]) == (4, 2, 2, 2)
    assert arm["total"]["requests"] == 2 and arm["per_review"]["input_tokens"] > 0
    assert len((run / "log.jsonl").read_text().splitlines()) == 2
    capsys.readouterr()
    assert bench.main(["report", str(planted), str(run)]) == 0
    shown = capsys.readouterr().out
    assert "arm fake: 2 reviews" in shown and "precision 0.50" in shown and "planted: tier smoke" in shown
    assert "SaltLog" not in shown and "Jane Doe" not in shown  # counts only, no document text


def test_unknown_arm_or_system_is_a_usage_error_and_missing_data_is_exit_3(data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plant(data, tmp_path / "p")
    for name in ("new-turbo", "nonsense"):
        assert bench.main(["review", "--planted", str(tmp_path / "p"), "--arm", name, "--model", "m", "-o", str(tmp_path / "r")]) == 2
    assert bench.main(["write", "--tier", "smoke", "--system", "nonsense", "--model", "m", "--data", str(data), "-o", str(tmp_path / "w")]) == 2
    assert "unknown system 'nonsense'; registered: single, loop" in capsys.readouterr().err
    assert set(bench.ARMS) == {"new-quick", "new-standard", "new-deep"} and set(bench.SYSTEMS) == {"single", "loop"}
    assert bench.main(["plant", "--tier", "smoke", "--seed", "1", "--data", str(tmp_path / "none"), "-o", str(tmp_path / "x")]) == 3
    assert bench.main(["score", str(tmp_path / "none")]) == 3
    assert bench.main(["report", str(tmp_path)]) == 3
    with pytest.raises(SystemExit) as stop:
        bench.main(["review", "--arm", "new-standard"])  # no --model: argparse refuses
    assert stop.value.code == 2


def test_a_failed_review_is_exit_4_and_is_not_recorded(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken(path: Path, sources: dict[str, str], *, model: str) -> dict[str, Any]:
        raise RuntimeError("no answer")

    monkeypatch.setitem(bench.ARMS, "broken", broken)
    plant(data, tmp_path / "p")
    run = tmp_path / "r"
    assert bench.main(["review", "--planted", str(tmp_path / "p"), "--arm", "broken", "--model", "m", "-o", str(run)]) == 4
    assert not list(run.glob("broken/*.json"))


def test_a_manifest_hash_that_differs_is_exit_3(data: Path, tmp_path: Path) -> None:
    manifest = json.loads(bench.MANIFEST.read_text())
    manifest["review"]["smoke"][0]["sha256"] = "0" * 64
    bench.MANIFEST.write_text(json.dumps(manifest))
    assert bench.main(["plant", "--tier", "smoke", "--seed", "1", "--data", str(data), "-o", str(tmp_path / "x")]) == 3


DRAFT = """\
# Apollo

## Abstract

Apollo logs salt with a loss of 0.3987.

## Introduction

Salt logging matters.

## Results

The baseline has a loss of 0.4321. Apollo has a loss of 0.3987. One more figure, 0.7777, is not in the log.
A long section with many words so that it is the longest one of the paper.
"""
FORM = "Soundness: 3\nPresentation: 2\n**Contribution**: 3\nOverall: 6\nConfidence: 4\nStrength: clear.\nWeakness: short."


def test_parse_form() -> None:
    assert bench.parse_form(FORM) == {"Soundness": 3, "Presentation": 2, "Contribution": 3, "Overall": 6, "Confidence": 4}
    for bad in (FORM.replace("Overall: 6", "Overall: 11"), FORM.replace("Soundness: 3\n", ""), "The paper is fine."):
        with pytest.raises(bench.RunFailed):
            bench.parse_form(bad)


def test_text_call_and_single_system_with_a_stub_model(data: Path) -> None:
    import asyncio

    from pydantic_ai.models.test import TestModel

    project = bench.load_project(data, {"id": "paperwritingbench/iclr2025_apollo"})
    assert list(project.sources) == list(bench.PWB_FILES) and project.reference
    work = bench.SYSTEMS["single"](project, model=TestModel(custom_output_text=" " + DRAFT))
    text, usage = asyncio.run(bench.metered("write", None, work))
    assert text == DRAFT.strip() and usage["requests"] == 1 and usage["output_tokens"] > 0


def test_draft_checks_and_damage(data: Path) -> None:
    project = bench.load_project(data, {"id": "paperwritingbench/iclr2025_apollo"})
    checks = bench.draft_checks(DRAFT, project)
    assert (checks["numbers"], checks["placeholders"], checks["sections_present"]) == (1, 0, 3)
    assert (checks["tables"], checks["tables_used"]) == (2, 1) and checks["word_ratio"] > 0
    damaged = bench.damage_numbers(DRAFT, project.sources, random.Random(1))
    assert len(damaged.split()) == len(DRAFT.split()) and damaged != DRAFT
    assert len(bench.check_numbers(damaged, project.sources)) == 4
    cut = bench.remove_section(DRAFT)
    assert "## Results" not in cut and "## Introduction" in cut


def test_write_judge_and_selfcheck_with_stubs(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[str] = []

    async def fake_text(model: Any, *, instructions: str, prompt: str) -> str:
        calls.append("form" if instructions == bench.FORM_INSTRUCTIONS else "write")
        return FORM if instructions == bench.FORM_INSTRUCTIONS else DRAFT

    async def fake_compare(a: str, b: str, *, context: str, model: Any) -> dict[str, Any]:
        calls.append("compare")
        assert "0.4321" in context  # the judge sees the inputs
        return {"winner": "b" if len(bench.check_numbers(a, {"s": context})) > len(bench.check_numbers(b, {"s": context})) or len(a) < len(b) else "a", "order_consistent": True}  # fmt: skip

    monkeypatch.setattr(bench, "text_call", fake_text)
    monkeypatch.setattr(bench, "compare", fake_compare)
    run = tmp_path / "write"
    base = ["--tier", "smoke", "--data", str(data), "-o", str(run), "--model", "writer"]
    assert bench.main(["write", "--system", "single", *base]) == 0
    assert (run / "single" / "paperwritingbench__iclr2025_apollo.md").read_text() == DRAFT
    judge = ["judge", str(run), "--judge-model", "judge", "--data", str(data)]
    assert bench.main(judge) == 0
    assert calls == ["write", "form", "form", "form", "compare"]
    assert bench.main(judge) == 0 and len(calls) == 5  # every judge call was kept
    row = json.loads((run / "judge.json").read_text())["projects"][0]
    single = row["systems"]["single"]
    assert single["form"]["Overall"] == 6 and single["checks"]["numbers"] == 1
    assert single["against_reference"]["winner"] in ("a", "b") and row["reference"]["words"] > 50
    assert "0.7777" not in capsys.readouterr().out

    check = tmp_path / "selfcheck"
    assert bench.main(["selfcheck", "--judge-model", "judge", *base[:4], "-o", str(check), "--model", "writer"]) == 0
    result = json.loads((check / "selfcheck.json").read_text())
    assert result["shares"]["numbers_damage_loses"] == 1.0 and result["passed"]["numbers_damage_loses"]
    assert result["passed"]["section_damage_loses"] and result["passed"]["numbers_check_rose"] and result["passed"]["repeat_agrees"]
    assert result["passed"]["reference_scores_higher"] is False  # the stub gives both the same form
    assert "self-check" in capsys.readouterr().out
    assert bench.main(["report", str(run), str(check)]) == 0


def test_control_characters_of_a_parsed_paper_become_spaces() -> None:
    text = "a\x03b\x02c\td\ne"
    assert bench._CONTROL.sub(" ", text) == "a b c\td\ne"


def test_a_quote_with_offsets_is_looked_up_near_them_and_a_plain_quote_anywhere() -> None:
    text = "gamma one.\n" + "x" * 5000 + "\nAlpha beta gamma delta."
    at = text.rindex("gamma")
    # the reviewer's offsets are off by 40: the repeated word is found near them
    findings = [{"quotes": [{"text": "gamma", "start": at - 40, "end": at - 35}, "beta gamma", "not there"]}]
    bench.locate_quotes(findings, text)
    first, second, third = findings[0]["quotes"]
    assert first == {"text": "gamma", "chars": 5, "start": at, "end": at + 5}
    assert (second["text"], second["start"]) == ("beta gamma", text.index("beta"))
    assert (third["text"], third["start"]) == ("not there", None)


def test_loop_system_reuses_the_single_draft_and_the_judge_compares_kept_revisions(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import andamentum.whetstone as whetstone
    from andamentum.whetstone.revise import GateResult, RevisionResult, RevisionSpec, RoundRecord
    from andamentum.whetstone.schemas import ReviewResult

    seen: dict[str, Any] = {}
    revised = DRAFT + "\nOne more sentence.\n"

    async def fake_text(model: Any, *, instructions: str, prompt: str) -> str:
        return FORM if instructions == bench.FORM_INSTRUCTIONS else DRAFT

    async def fake_compare(a: str, b: str, *, context: str, model: Any) -> dict[str, Any]:
        return {"winner": "b", "order_consistent": True}

    async def fake_revise(document: str, *, out: Path, **kwargs: Any) -> RevisionResult:
        seen.update(kwargs, document=document)
        counts = {"numbers": 1, "intervals": 0, "placeholders": 0}
        gate = GateResult(kept=True, reason="kept", counts_before=counts, counts_after=counts, words_before=10, words_after=12)
        (out / "round-01").mkdir(parents=True)
        (out / "round-01" / "revision.md").write_text(revised, encoding="utf-8")
        record = RoundRecord(round=1, review=ReviewResult(), quotes_dropped=0, condition_holds=False, condition_reason="x", gate=gate)
        return RevisionResult(spec=kwargs["spec"], first_text=document, text=revised, stop="no_gain", reason="r", rounds=[record], edits=[], unhandled=[], open_findings=[], left_for_authors=[])  # fmt: skip

    monkeypatch.setattr(bench, "text_call", fake_text)
    monkeypatch.setattr(bench, "compare", fake_compare)
    monkeypatch.setattr(whetstone, "revise_document", fake_revise)
    run = tmp_path / "write"
    base = ["--tier", "smoke", "--data", str(data), "-o", str(run), "--model", "writer", "--gate-model", "gate"]
    assert bench.main(["write", "--system", "single", "--system", "loop", *base]) == 0
    assert seen["document"] == DRAFT and seen["judge_model"] == "gate" and seen["depth"] == "standard"
    assert seen["spec"] == RevisionSpec(check="structure", max_rounds=2)
    info = json.loads((run / "loop" / "paperwritingbench__iclr2025_apollo.json").read_text())
    assert info["gate_model"] == "gate" and info["loop"]["draft_reused_from_single"] and info["loop"]["revisions_kept"] == 1
    assert bench.main(["judge", str(run), "--judge-model", "judge", "--data", str(data)]) == 0
    result = json.loads((run / "judge.json").read_text())
    assert result["projects"][0]["rounds"] == [{"round": 1, "winner": "b", "order_consistent": True}]
    assert bench.loop_bar(result)["projects"] == 1
    out = capsys.readouterr().out
    assert "kept revisions" in out and "loop against single" in out
