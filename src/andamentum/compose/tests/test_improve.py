"""The Improve worker: the join of the sections, the split back, the counters
and findings handed to the loop, the call to the loop, and the check pass."""

from __future__ import annotations

from typing import Any

from andamentum.compose import improve as improve_module
from andamentum.compose.bundle import Bundle, Section
from andamentum.compose.genres import genre_for
from andamentum.compose.improve import (
    RULES,
    assess,
    counters,
    findings_from,
    improve,
    join_sections,
    split_sections,
)
from andamentum.compose.log import ActionLog
from andamentum.compose.schemas import CheckResult, Fact, Roles, Source
from andamentum.whetstone import Finding, ReviewResult, RevisionResult, RevisionSpec

from ._stub import make_brief


def section(order: int, title: str, body: str) -> Section:
    return Section(
        id=f"s{order:02d}",
        title=title,
        order=order,
        revision=1,
        status="drafted",
        body=body,
    )


BODY = (
    "Apollo Labs starts on 1 March.[[f1]]\n\n"
    "- first item\n- second item\n\n"
    "1. one\n2. two\n\n"
    "| a | b |\n|---|---|\n| 1 | 2 |"
)
SECTIONS = [section(1, "Background", BODY), section(2, "Next step", "Reply by Friday.")]
FACT = Fact(
    id="f1", source_id="src1", statement="Starts 1 March", quote="x", start=0, end=1
)


def test_join_puts_the_title_and_each_heading_and_keeps_each_body_as_written():
    text = join_sections("Apollo pilot", SECTIONS)
    assert text.startswith("# Apollo pilot\n\n## Background\n\nApollo Labs starts")
    assert "- first item\n- second item" in text
    assert "| a | b |\n|---|---|\n| 1 | 2 |" in text
    assert text.endswith("## Next step\n\nReply by Friday.\n")


def test_split_gives_the_section_bodies_back_as_they_were_joined():
    text = join_sections("Apollo pilot", SECTIONS)
    split = split_sections(text, title="Apollo pilot", sections=SECTIONS)
    assert split.problems == []
    assert split.bodies == {"s01": BODY, "s02": "Reply by Friday."}


async def test_a_round_trip_through_the_real_loop_keeps_lists_and_tables():
    """The loop reads and returns the markdown itself: a stub reviser that changes
    one sentence leaves every list item and table row where it was."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from andamentum.core.tests._text_stub import TextStub
    from andamentum.whetstone import ReviewedDocument, revise_document

    text = join_sections("Apollo pilot", SECTIONS)
    stub = TextStub(
        lambda _i, prompt: prompt.split("<document>\n")[1]
        .split("\n</document>")[0]
        .replace("Reply by Friday.", "Reply by Friday 6 March.")
    )
    reviews = [
        ReviewResult(findings=[Finding(title="Vague", severity="major", confidence="high", rationale="x", category="c")]),
        ReviewResult(),
    ]  # fmt: skip

    async def review(_document: Any, **_kw: Any) -> ReviewResult:
        return reviews.pop(0)

    judge = AsyncMock(
        return_value=SimpleNamespace(winner="b", confidence=0.9, order_consistent=True)
    )
    document = ReviewedDocument.from_markdown(text)
    try:
        with (
            patch("andamentum.whetstone.revise.loop.review_document", review),
            patch("andamentum.llm_judge.judge_compare", judge),
        ):
            result = await revise_document(
                document, model=stub.model, confirm_own_draft=True  # type: ignore[arg-type]
            )
    finally:
        document.cleanup()
    assert result.text.strip() == text.strip().replace(
        "Reply by Friday.", "Reply by Friday 6 March."
    )
    split = split_sections(result.text, title="Apollo pilot", sections=SECTIONS)
    assert split.problems == []
    assert split.bodies == {"s01": BODY, "s02": "Reply by Friday 6 March."}


def test_split_reads_the_headings_at_the_level_they_stand():
    split = split_sections(
        join_sections("Apollo pilot", SECTIONS), title="Apollo pilot", sections=SECTIONS
    )
    assert split.problems == [] and split.bodies["s01"] == BODY


def test_split_ignores_a_heading_line_inside_a_code_fence():
    sections = [section(1, "Background", "Text.\n\n```\n## Next step\n```")]
    text = join_sections("T", sections)
    split = split_sections(text, title="T", sections=sections)
    assert split.problems == []


def test_a_changed_set_of_headings_is_a_problem():
    base = join_sections("Apollo pilot", SECTIONS)

    def problems(text: str) -> list[str]:
        return split_sections(text, title="Apollo pilot", sections=SECTIONS).problems

    assert problems(base) == []
    assert problems(base.replace("## Next step\n\n", "")) == [
        "missing heading: Next step"
    ]
    assert problems(base.replace("Next step", "Following step")) == [
        "unexpected heading: Following step",
        "missing heading: Next step",
    ]
    assert problems(base + "\n## Risks\n\nNone.\n") == ["unexpected heading: Risks"]
    assert problems(base.replace("# Apollo pilot\n\n", "")) != []
    swapped = "# Apollo pilot\n\n## Next step\n\nx\n\n## Background\n\ny\n"
    assert any("out of order" in p for p in problems(swapped))
    assert problems(base.replace("## Next", "### Next")) == [
        "heading level changed: Next step"
    ]


def test_the_counters_refuse_a_revision_that_changes_the_headings():
    brief = make_brief(must_include=["1 March"])
    checks = {
        c.name: c
        for c in counters(
            brief=brief, facts=[FACT], title="Apollo pilot", sections=SECTIONS
        )
    }
    before = join_sections("Apollo pilot", SECTIONS)
    assert checks["missing_sections"].find(before, []) == []
    assert checks["missing_sections"].find(before.replace("Next step", "Next"), [])
    assert checks["unknown_markers"].find(before + "x [[f9]]", []) == ["[[f9]]"]
    assert checks["missing_must_include"].find(before, []) == []
    assert checks["missing_must_include"].find("nothing", []) == ["1 March"]


async def test_the_gate_never_keeps_a_revision_with_other_headings():
    from andamentum.whetstone.revise.gate import gate

    brief = make_brief()
    before = join_sections("Apollo pilot", SECTIONS)
    after = before.replace("## Next step", "## Next")
    verdict = await gate(
        before,
        after,
        sources=[],
        judge_model="m",
        extra_checks=counters(
            brief=brief, facts=[FACT], title="Apollo pilot", sections=SECTIONS
        ),
    )
    assert not verdict.kept and verdict.reason == "extra"
    assert "missing_sections" in verdict.detail


def test_failed_error_checks_become_findings_and_warnings_do_not():
    found = findings_from(
        [
            CheckResult(name="must_include", passed=False, details=["missing: x"]),
            CheckResult(name="to_fill", passed=False, details=["[TO FILL: y]"]),
            CheckResult(name="numbers", passed=False, details=["41"]),
            CheckResult(name="total_words", passed=True, details=[]),
        ]
    )
    assert [(f.category, f.severity, f.rationale) for f in found] == [
        ("must_include", "major", "missing: x")
    ]


# ---------------------------------------------------------------- the call


def folder(tmp_path) -> tuple[Bundle, Source]:
    bundle = Bundle.create(tmp_path / "d.compose", title="Apollo pilot")
    for s in SECTIONS:
        bundle.add_section(title=s.title, body=s.body, status="drafted")
    notes = tmp_path / "notes.md"
    notes.write_text("Apollo Labs starts on 1 March.\n", encoding="utf-8")
    ref = tmp_path / "d.compose" / "evidence" / "sources" / "00000000.md"
    ref.parent.mkdir(parents=True)
    ref.write_text("Apollo Labs starts on 1 March.\n", encoding="utf-8")
    source = Source(
        id="src1",
        path=str(notes),
        title="notes",
        sha256="0" * 64,
        chars=30,
        kind="file",
        label="notes.md",
    )
    return bundle, source


class FakeLoop:
    def __init__(self, bundle: Bundle, *, edit: bool) -> None:
        self.bundle = bundle
        self.edit = edit
        self.kw: dict[str, Any] = {}
        self.text = ""
        self.found: list[Finding] = []

    async def __call__(self, document: Any, **kw: Any) -> RevisionResult:
        assert not isinstance(document, str)  # a text would be read as a path
        first = document.markdown
        assert first is not None
        self.text, self.kw = first, kw
        final = first.replace("Reply by Friday.", "Reply by Friday 6 March.")
        self.found = await kw["extra_findings"](final)
        return RevisionResult(
            spec=RevisionSpec(check="structure"),
            first_text=first,
            text=final if self.edit else first,
            stop="condition_met",
            reason="clean",
            rounds=[],
            edits=[],
            unhandled=[],
            open_findings=[],
            left_for_authors=["numbers: 6"],
        )


async def test_improve_calls_the_loop_with_the_joined_text_and_the_right_sources(
    tmp_path, monkeypatch
):
    bundle, source = folder(tmp_path)
    loop = FakeLoop(bundle, edit=True)
    monkeypatch.setattr(improve_module, "revise_document", loop)
    roles = Roles(drafter="d:m", critic="c:m", judge="j:m")
    brief = make_brief(word_range=(2, 40), must_include=["Friday"])
    result = await improve(
        bundle,
        brief=brief,
        genre=genre_for("memo"),
        outline=None,
        facts=[FACT],
        sources=[source],
        roles=roles,
        max_rounds=3,
        log=ActionLog(bundle.path),
        progress=lambda line: None,
    )
    assert loop.text.startswith("# Apollo pilot\n\n## Background\n\nApollo Labs starts")
    kw = loop.kw
    assert [s.name for s in kw["sources"]] == ["brief", "facts", "notes.md"]
    assert "Starts 1 March" in kw["sources"][1].text
    assert kw["sources"][2].text == "Apollo Labs starts on 1 March.\n"
    assert kw["instructions"] == RULES and "[[f12]]" in RULES
    assert kw["target_words"] == (2, 40)
    assert kw["model"] == "c:m" and kw["judge_model"] == "j:m"
    assert kw["spec"].max_rounds == 3 and kw["spec"].check == "structure"
    assert kw["document_type"] == genre_for("memo").whetstone_document_type
    assert [c.name for c in kw["extra_checks"]] == [
        "missing_sections",
        "unknown_markers",
        "missing_must_include",
    ]
    assert kw["out"] == bundle.path / "reviews"
    assert result.stop_reason == "goal_met"
    assert result.left_for_authors == ["numbers: 6"]


def test_the_brief_source_tells_the_reviewer_what_a_marker_is():
    from andamentum.compose.improve import brief_text

    text = brief_text(make_brief(), genre_for("memo"))
    assert "[[f3]]" in text and "no defect" in text


async def test_the_final_text_is_split_back_into_the_section_files(
    tmp_path, monkeypatch
):
    bundle, source = folder(tmp_path)
    monkeypatch.setattr(improve_module, "revise_document", FakeLoop(bundle, edit=True))
    result = await improve(
        bundle,
        brief=make_brief(word_range=(2, 40)),
        genre=genre_for("memo"),
        outline=None,
        facts=[FACT],
        sources=[source],
        roles=Roles.all("m"),
        max_rounds=2,
        log=ActionLog(bundle.path),
        progress=lambda line: None,
    )
    first, second = Bundle.open(bundle.path).sections()
    assert result.changed_sections == ["s02"]
    assert second.body == "Reply by Friday 6 March." and second.status == "revised"
    # the section the revision did not touch is exactly as it was drafted
    assert first.body == BODY and first.status == "drafted"


async def test_a_loop_that_changed_nothing_writes_nothing(tmp_path, monkeypatch):
    bundle, source = folder(tmp_path)
    monkeypatch.setattr(improve_module, "revise_document", FakeLoop(bundle, edit=False))
    result = await improve(
        bundle,
        brief=make_brief(word_range=(2, 40)),
        genre=genre_for("memo"),
        outline=None,
        facts=[FACT],
        sources=[source],
        roles=Roles.all("m"),
        max_rounds=2,
        log=ActionLog(bundle.path),
        progress=lambda line: None,
    )
    assert result.changed_sections == []
    assert [s.status for s in Bundle.open(bundle.path).sections()] == [
        "drafted",
        "drafted",
    ]


async def test_the_loop_gets_the_failed_compose_checks_as_findings(
    tmp_path, monkeypatch
):
    bundle, source = folder(tmp_path)
    loop = FakeLoop(bundle, edit=True)
    monkeypatch.setattr(improve_module, "revise_document", loop)
    await improve(
        bundle,
        brief=make_brief(word_range=(2, 40), must_include=["Tuesday"]),
        genre=genre_for("memo"),
        outline=None,
        facts=[FACT],
        sources=[source],
        roles=Roles.all("m"),
        max_rounds=2,
        log=ActionLog(bundle.path),
        progress=lambda line: None,
    )
    assert ("must_include", "missing: Tuesday") in [
        (f.category, f.rationale) for f in loop.found
    ]
    assert all(f.severity == "major" and f.source == "deterministic" for f in loop.found)


# ---------------------------------------------------------------- check


async def test_assess_runs_the_checks_and_one_review_and_reports(tmp_path, monkeypatch):
    bundle, source = folder(tmp_path)
    seen: dict[str, Any] = {}

    async def fake_review(document: Any, **kw: Any) -> ReviewResult:
        assert not isinstance(document, str)  # a text would be read as a path
        seen["text"], seen["kw"] = document.text, kw
        return ReviewResult(
            findings=[
                Finding(
                    title="vague",
                    severity="moderate",
                    confidence="high",
                    rationale="no date",
                )
            ]
        )

    monkeypatch.setattr(improve_module, "review_document", fake_review)
    result = await assess(
        bundle,
        brief=make_brief(word_range=(2, 40)),
        genre=genre_for("memo"),
        outline=None,
        facts=[FACT],
        sources=[source],
        roles=Roles.all("m"),
        log=ActionLog(bundle.path),
    )
    assert "Apollo Labs starts on 1 March" in seen["text"] and "Reply by Friday." in seen["text"]
    assert seen["kw"]["editor"] is False
    assert [t.name for t in seen["kw"]["sources"]] == ["brief", "facts", "notes.md"]
    assert not result.goal_met and [f.title for f in result.findings] == ["vague"]
    assert {c.name for c in result.checks} >= {"total_words", "numbers", "intervals"}


async def test_assess_meets_the_goal_with_no_blocking_finding(tmp_path, monkeypatch):
    bundle, source = folder(tmp_path)

    async def fake_review(document: Any, **kw: Any) -> ReviewResult:
        return ReviewResult()

    monkeypatch.setattr(improve_module, "review_document", fake_review)
    result = await assess(
        bundle,
        brief=make_brief(word_range=(2, 40), must_include=["1 March"]),
        genre=genre_for("memo"),
        outline=None,
        facts=[FACT],
        sources=[source],
        roles=Roles.all("m"),
        log=ActionLog(bundle.path),
    )
    assert result.goal_met

