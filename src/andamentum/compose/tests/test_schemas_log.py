from __future__ import annotations

import pytest
from pydantic import ValidationError

from andamentum.compose.log import ActionLog
from andamentum.compose.schemas import (
    Brief,
    CheckResult,
    ComposeResult,
    ForAuthors,
    Improvement,
    Outline,
    ReaderQuestion,
    RoundRecord,
    Roles,
    SectionPlan,
)


def _brief() -> Brief:
    return Brief(
        task="Write to Jane Doe about the Apollo Labs pilot",
        genre="email",
        title="Apollo pilot",
        audience="Jane Doe",
        purpose="Confirm the pilot date",
        key_messages=["Pilot starts 1 March"],
        must_include=["1 March"],
        constraints=[],
        word_range=(50, 300),
        reader_questions=[ReaderQuestion(question="When?", expected_answer="1 March")],
    )


def test_roles_all_and_frozen():
    r = Roles.all("test:m")
    assert r.drafter == r.critic == r.judge == "test:m"
    assert set(Roles.model_fields) == {"drafter", "critic", "judge"}
    with pytest.raises(ValidationError):
        r.drafter = "x"  # type: ignore[misc]


def test_brief_frozen_and_roundtrip():
    b = _brief()
    assert Brief.model_validate_json(b.model_dump_json()) == b
    assert b.word_range == (50, 300)
    with pytest.raises(ValidationError):
        b.title = "x"  # type: ignore[misc]


def test_result_roundtrip(tmp_path):
    rr = RoundRecord(
        round=1, findings=3, blocking=1, goal_met=False, reason="1 major", gate="judge"
    )
    res = ComposeResult(
        folder=tmp_path,
        outputs=[tmp_path / "out" / "email.txt"],
        goal_met=False,
        stop_reason="cap_reached",
        rounds=[rr],
        failing_checks=["must_include"],
        open_questions=[],
        for_authors=ForAuthors(
            to_fill=["Intro: [TO FILL: date]"],
            open_findings=["s"],
            partly_read=["a.md"],
        ),
        brief=_brief(),
        usage={"drafter": 10},
    )
    assert ComposeResult.model_validate_json(res.model_dump_json()) == res


def test_outline_roundtrip():
    o = Outline(
        sections=[
            SectionPlan(
                title="Body",
                purpose="p",
                key_points=["a"],
                fact_ids=["f1"],
                target_words=100,
            )
        ]
    )
    assert Outline.model_validate(o.model_dump()) == o


def test_log_records_and_usage(tmp_path):
    log = ActionLog(tmp_path)
    log.call(
        node="Draft",
        role="drafter",
        model="m",
        prompt="p",
        input_text="i",
        output_text="o",
        input_tokens=5,
        output_tokens=7,
    )
    log.call(
        node="Check",
        role="drafter",
        model="m",
        prompt="p",
        input_text="i",
        output_text="o2",
    )
    log.event(node="Evidence", event="facts_dropped", count=2)
    recs = log.records()
    assert len(recs) == 3 and recs[2]["count"] == 2
    assert set(recs[0]) >= {
        "ts",
        "node",
        "role",
        "model",
        "prompt_sha",
        "input_sha",
        "output_sha",
        "input_tokens",
        "output_tokens",
    }
    assert recs[1]["input_tokens"] is None
    assert log.usage() == {"drafter": 12}


def test_the_summary_names_the_failing_checks(tmp_path):
    result = ComposeResult(
        folder=tmp_path,
        outputs=[],
        goal_met=False,
        stop_reason="cap_reached",
        rounds=[],
        failing_checks=["must_include"],
        open_questions=[],
        for_authors=ForAuthors(open_findings=["a", "b"]),
        brief=_brief(),
        usage={},
    )
    lines = result.summary_lines()
    assert "failing: must_include" in lines
    assert "for the authors: 0 to fill, 2 open findings, 0 sources partly read" in lines


def test_report_has_a_for_the_authors_section(tmp_path):
    from andamentum.compose.schemas import Roles
    from andamentum.compose.steps import write_report

    improvement = Improvement(
        stop_reason="cap_reached",
        reason="cap",
        rounds=[
            RoundRecord(
                round=1,
                findings=2,
                blocking=1,
                goal_met=False,
                reason="1 major",
                gate="numbers",
                gate_detail="numbers: 1 before, 2 after",
            )
        ],
        changed_sections=["s01"],
        checks=[
            CheckResult(name="numbers", passed=False, details=["41"]),
            CheckResult(name="must_include", passed=False, details=["missing: x"]),
        ],
        open_findings=[],
        left_for_authors=[],
    )
    path = write_report(
        tmp_path,
        title="Apollo Labs pilot",
        stop_reason="cap_reached",
        improvement=improvement,
        failing_checks=["must_include"],
        for_authors=ForAuthors(
            to_fill=["Intro: [TO FILL: start date]"],
            open_findings=["f1: bad"],
            partly_read=["SaltLog notes.md"],
        ),
        open_questions=["Needs a structural change: x"],
        roles=Roles.all("m"),
        usage={},
        calls={},
        outputs=[],
    )
    text = path.read_text(encoding="utf-8")
    authors = text.split("## For the authors")[1].split("## Open questions")[0]
    assert "- Intro: [TO FILL: start date]" in authors.split("### Findings")[0]
    assert "- f1: bad" in authors.split("### Findings")[1].split("### Sources")[0]
    assert "- SaltLog notes.md" in authors.split("### Sources")[1]
    assert "Failing checks: must_include" in text
    assert "- numbers (advisory): FAIL" in text
    assert "- must_include: FAIL" in text
    assert "revision: numbers (numbers: 1 before, 2 after)" in text
    assert "Revised: s01" in text
