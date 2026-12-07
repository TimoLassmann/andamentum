"""Orchestrator behaviour with every worker stubbed: resume, stop reasons, the loop call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from andamentum.compose import graph as graph_module
from andamentum.compose import store
from andamentum.compose.bundle import Bundle
from andamentum.compose.genres import GENRES
from andamentum.compose.graph import ComposeDeps, run_graph
from andamentum.compose.log import ActionLog
from andamentum.compose.render import ProvenanceRequired
from andamentum.compose.schemas import (
    CheckResult,
    Improvement,
    Outline,
    Roles,
    RoundRecord,
    SectionPlan,
)
from andamentum.compose.tests._stub import make_brief

ROLES = Roles.all("test:model")
GOAL = RoundRecord(
    round=1, findings=0, blocking=0, goal_met=True, reason="clean"
)
OPEN = RoundRecord(
    round=1,
    findings=2,
    blocking=1,
    goal_met=False,
    reason="1 major or moderate finding(s): vague",
    gate="judge",
    gate_detail="the judge preferred the text before",
)


def improvement(
    *,
    stop: str = "goal_met",
    checks: list[CheckResult] | None = None,
    changed: list[str] | None = None,
    open_findings: list[str] | None = None,
) -> Improvement:
    return Improvement(
        stop_reason=stop,  # type: ignore[arg-type]
        reason="r",
        rounds=[GOAL if stop == "goal_met" else OPEN],
        changed_sections=changed or [],
        checks=checks or [],
        open_findings=open_findings or [],
        left_for_authors=[],
    )


class Workers:
    """Records and scripts every worker the graph calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, result: Improvement):
        self.result = result
        self.calls: list[str] = []
        self.improve_kwargs: list[dict[str, Any]] = []
        self.draft_body = "Apollo Labs starts the pilot on 1 March."
        self.cut = False
        monkeypatch.setattr(graph_module, "compile_brief", self.compile_brief)
        monkeypatch.setattr(graph_module, "extract_facts", self.extract_facts)
        monkeypatch.setattr(graph_module, "make_outline", self.make_outline)
        monkeypatch.setattr(graph_module, "draft_section", self.draft_section)
        monkeypatch.setattr(graph_module, "improve", self.improve)

    async def compile_brief(self, task: str, **kw: Any):
        self.calls.append("brief")
        return make_brief(
            genre="email", word_range=(1, 300), email_subject="Pilot", must_include=[]
        )

    async def extract_facts(self, *a: Any, **kw: Any):
        self.calls.append("facts")
        return [], self.cut

    async def make_outline(self, *a: Any, **kw: Any) -> Outline:
        self.calls.append("outline")
        return Outline(sections=[self._plan("Body")])

    @staticmethod
    def _plan(title: str) -> SectionPlan:
        return SectionPlan(
            title=title, purpose="p", key_points=["k"], fact_ids=[], target_words=50
        )

    async def draft_section(self, plan: SectionPlan, **kw: Any) -> str:
        self.calls.append(f"draft:{plan.title}")
        return self.draft_body

    async def improve(self, bundle: Any, **kw: Any) -> Improvement:
        self.calls.append("improve")
        self.improve_kwargs.append(kw)
        return self.result


def make_deps(tmp_path: Path, **overrides: Any) -> ComposeDeps:
    bundle = Bundle.create(tmp_path / "doc.compose", title="Apollo pilot")
    base: dict[str, Any] = dict(
        roles=ROLES,
        bundle_dir=bundle.path,
        task="Write to Jane Doe about the Apollo Labs pilot",
        genre_spec="email",
        source_paths=(),
        log=ActionLog(bundle.path),
        progress=lambda line: None,
        max_rounds=4,
        formats=("txt",),
    )
    base.update(overrides)
    return ComposeDeps(**base)


async def test_a_clean_loop_ends_the_run_with_the_goal_met(tmp_path, monkeypatch):
    workers = Workers(monkeypatch, result=improvement())
    result = await run_graph(make_deps(tmp_path))
    assert result.stop_reason == "goal_met" and result.goal_met
    assert workers.calls == ["brief", "outline", "draft:Body", "improve"]
    assert [p.name for p in result.outputs] == ["email.txt"]
    assert (tmp_path / "doc.compose" / "report.md").is_file()
    assert (tmp_path / "doc.compose" / "improve.json").is_file()


async def test_improve_gets_the_bundle_the_roles_and_the_round_cap(
    tmp_path, monkeypatch
):
    workers = Workers(monkeypatch, result=improvement())
    await run_graph(make_deps(tmp_path, max_rounds=3))
    (kw,) = workers.improve_kwargs
    assert kw["max_rounds"] == 3 and kw["roles"] == ROLES
    assert kw["brief"].title == "Apollo pilot"
    assert kw["genre"].name == "email"


async def test_resume_skips_a_finished_improve(tmp_path, monkeypatch):
    first = Workers(monkeypatch, result=improvement(changed=["s01"]))
    deps = make_deps(tmp_path)
    await run_graph(deps)
    assert first.calls == ["brief", "outline", "draft:Body", "improve"]

    second = Workers(monkeypatch, result=improvement())
    result = await run_graph(deps)
    assert second.calls == []  # nothing is redone
    assert result.stop_reason == "goal_met"
    assert len(result.rounds) == 1
    assert result.brief.title == "Apollo pilot"


async def test_resume_drafts_only_sections_still_planned(tmp_path, monkeypatch):
    workers = Workers(monkeypatch, result=improvement())
    deps = make_deps(tmp_path)
    await run_graph(deps)
    bundle = Bundle.open(deps.bundle_dir)
    section = bundle.section("s01")
    bundle.write_section(
        section.id, body="", expected_revision=section.revision, status="planned"
    )
    (deps.bundle_dir / store.IMPROVEMENT).unlink()

    again = Workers(monkeypatch, result=improvement())
    await run_graph(deps)
    assert again.calls == ["draft:Body", "improve"]
    assert workers.calls


async def test_nothing_drafted_is_unresolvable(tmp_path, monkeypatch):
    workers = Workers(monkeypatch, result=improvement())
    workers.draft_body = "   "
    result = await run_graph(make_deps(tmp_path))
    assert result.stop_reason == "unresolvable" and not result.goal_met
    assert "improve" not in workers.calls
    assert result.outputs == []


async def test_a_loop_that_stops_without_the_condition_is_not_a_met_goal(
    tmp_path, monkeypatch
):
    Workers(monkeypatch, result=improvement(stop="no_progress"))
    result = await run_graph(make_deps(tmp_path))
    assert result.stop_reason == "no_progress" and not result.goal_met
    assert result.rounds[0].gate == "judge"


GROUNDING_FAIL = CheckResult(
    name="must_include", passed=False, details=["missing: 1 March"]
)


async def test_the_result_names_the_failing_checks(tmp_path, monkeypatch):
    Workers(
        monkeypatch,
        result=improvement(stop="cap_reached", checks=[GROUNDING_FAIL]),
    )
    deps = make_deps(tmp_path, max_rounds=2)
    result = await run_graph(deps)
    assert result.stop_reason == "cap_reached"
    assert result.failing_checks == ["must_include"]
    records = deps.log.records()
    (decision,) = [r for r in records if r.get("event") == "decision"]
    assert decision["failing"] == ["must_include"]
    (stop,) = [r for r in records if r.get("event") == "stop"]
    assert stop["failing_checks"] == ["must_include"]
    report = (tmp_path / "doc.compose" / "report.md").read_text(encoding="utf-8")
    assert "Failing checks: must_include" in report
    assert "revision: judge" in report


async def test_the_result_lists_items_for_the_authors(tmp_path, monkeypatch):
    source = tmp_path / "notes.md"
    source.write_text(
        "# Notes\n\n" + "Apollo Labs starts the pilot on 1 March.\n" * 2000,
        encoding="utf-8",
    )  # longer than the size limit
    fill = CheckResult(
        name="to_fill", passed=False, details=["Body: [TO FILL: start date]"]
    )
    result_ = improvement(
        stop="cap_reached", checks=[fill], open_findings=["[major] vague: unclear"]
    )
    workers = Workers(monkeypatch, result=result_)
    workers.cut = True  # what extract_facts reports for this source
    deps = make_deps(tmp_path, source_paths=(str(source),), max_rounds=1)
    result = await run_graph(deps)
    authors = result.for_authors
    assert authors.to_fill == ["Body: [TO FILL: start date]"]
    assert authors.open_findings == ["[major] vague: unclear"]
    assert len(authors.partly_read) == 1 and "notes" in authors.partly_read[0]
    assert result.open_questions == []  # [TO FILL] items live in one place now

    # A resumed run skips Evidence; the cut is still known, from the stored size.
    Workers(monkeypatch, result=result_)
    again = await run_graph(deps)
    assert again.for_authors.partly_read == authors.partly_read


async def test_provenance_off_is_refused_for_a_provenance_genre(tmp_path, monkeypatch):
    Workers(monkeypatch, result=improvement())
    assert GENRES["grant"].provenance_required
    deps = make_deps(tmp_path, genre_spec="grant", provenance=False)
    with pytest.raises(ProvenanceRequired):
        await run_graph(deps)


def test_research_sources_are_partly_read():
    from andamentum.compose.graph import ComposeState, _partly_read
    from andamentum.compose.schemas import Source

    def src(kind: str, label: str) -> Source:
        return Source(
            id=label,
            path="p",
            title=label,
            sha256="0" * 64,
            chars=10,
            kind=kind,  # type: ignore[arg-type]
            label=label,
        )

    state = ComposeState(
        sources=[src("file", "SaltLog notes"), src("research", "Doe 2024")],
        cut_sources=["SaltLog notes"],
    )
    assert _partly_read(state) == ["SaltLog notes", "Doe 2024"]


# -- tables as facts ---------------------------------------------------------------------


def _csv(tmp_path: Path, rows: int) -> Path:
    path = tmp_path / "apollo_scores.csv"
    path.write_text(
        "group,score\n" + "".join(f"g{i},{i}.5\n" for i in range(rows)),
        encoding="utf-8",
    )
    return path


async def test_tabular_sources_give_facts_and_still_feed_figures(
    tmp_path, monkeypatch
):
    workers = Workers(monkeypatch, result=improvement())
    tabular_seen: list[list[str]] = []

    async def make_outline(*a: Any, tabular_sources: list[Any], **kw: Any) -> Outline:
        tabular_seen.append([s.title for s in tabular_sources])
        return Outline(sections=[workers._plan("Body")])

    monkeypatch.setattr(graph_module, "make_outline", make_outline)
    csv_file = _csv(tmp_path, 3)
    deps = make_deps(tmp_path, source_paths=(str(csv_file),))
    await run_graph(deps)
    facts = store.load_facts(deps.bundle_dir)
    assert [f.quote for f in facts] == ["g0,0.5", "g1,1.5", "g2,2.5"]
    assert "facts" not in workers.calls  # no model call read the table
    assert tabular_seen == [["apollo_scores.csv"]]  # and the planner still sees it


async def test_a_cut_table_is_listed_for_the_authors_and_after_a_resume(
    tmp_path, monkeypatch
):
    Workers(monkeypatch, result=improvement())
    deps = make_deps(tmp_path, source_paths=(str(_csv(tmp_path, 30)),))
    first = await run_graph(deps)
    assert first.for_authors.partly_read == ["apollo_scores.csv"]
    assert any("first 25 rows" in q for q in first.open_questions)
    assert len(store.load_facts(deps.bundle_dir)) == 25

    Workers(monkeypatch, result=improvement())
    again = await run_graph(deps)  # Evidence is skipped; the cut is found again
    assert again.for_authors.partly_read == ["apollo_scores.csv"]


async def test_no_facts_in_a_genre_that_cites_says_unmarked_statements_fail(
    tmp_path, monkeypatch
):
    workers = Workers(monkeypatch, result=improvement())

    async def compile_brief(task: str, **kw: Any):
        workers.calls.append("brief")
        return make_brief(genre="article", word_range=(1, 300))

    monkeypatch.setattr(graph_module, "compile_brief", compile_brief)
    deps = make_deps(tmp_path, genre_spec=None)
    result = await run_graph(deps)
    note = next(q for q in result.open_questions if "No source facts" in q)
    assert "no fact to rest on" in note
