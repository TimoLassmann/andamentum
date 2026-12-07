"""The real workers wired through the real graph, with only the model boundary
scripted: ingest, brief, evidence, plan, draft, the join of the sections, the
split back, the deterministic checks and rendering all run for real. The
revise loop is the one stub (``improve.revise_document``): it needs the
reviewer, the reviser and the judge, and has its own tests in whetstone.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from andamentum.compose import continue_document, write_document
from andamentum.compose import improve as improve_module
from andamentum.compose.brief import BriefDraft
from andamentum.compose.evidence import RawFact, RawFacts
from andamentum.compose.schemas import ReaderQuestion, Roles, SectionPlan, Outline
from andamentum.compose.write import SectionBody
from andamentum.whetstone import RevisionResult, RevisionSpec
from andamentum.whetstone.revise.word_text import read_word_text

from ._stub import USAGE

SOURCE = (
    "# Demo notes\n\n"
    "The Apollo Labs demo moves to 19 March at 10:00 in Meeting Room 4.\n"
    "Harbor Foods must confirm the attendees by 10 March.\n"
)
PADDING = (
    "The session runs for forty five minutes and our engineer will walk through "
    "the product, the pricing and the rollout plan, then leave time for questions "
    "from everyone who attends on the day, so please bring your questions along."
)
FIRST = (
    "The Apollo Labs demo moves to 19 March at 10:00. [[f1]] "
    f"Please confirm the attendees soon. {PADDING}"
)
SECOND = (
    "The Apollo Labs demo moves to 19 March at 10:00. [[f1]] "
    f"Please confirm the attendees by 10 March. [[f2]] {PADDING}"
)


class Script:
    """Scripted replacement for run_agent_with_usage, dispatching on output type."""

    def __init__(self) -> None:
        self.draft_calls = 0

    async def __call__(self, model: Any, **kw: Any) -> tuple[BaseModel, Any]:
        return self._respond(**kw), USAGE

    def _respond(self, **kw: Any) -> BaseModel:
        kind = kw["output_type"]
        if kind is BriefDraft:
            return BriefDraft(
                genre="email",
                title="Demo date change",
                audience="Jane Doe at Harbor Foods",
                purpose="Move the demo and get attendees confirmed",
                key_messages=["The demo moved to 19 March"],
                must_include=["19 March"],
                constraints=[],
                reader_questions=[
                    ReaderQuestion(question="New date?", expected_answer="19 March"),
                    ReaderQuestion(question="Confirm by?", expected_answer="10 March"),
                ],
                email_subject="Demo moved to 19 March",
            )
        if kind is RawFacts:
            return RawFacts(
                facts=[
                    RawFact(
                        statement="The demo is on 19 March",
                        quote="moves to 19 March at 10:00",
                    ),
                    RawFact(
                        statement="Attendees by 10 March",
                        quote="confirm the attendees by 10 March",
                    ),
                    RawFact(statement="invented", quote="not in the source at all"),
                ]
            )
        if kind is Outline:
            return Outline(
                sections=[
                    SectionPlan(
                        title="Body",
                        purpose="Say what changed and what is needed",
                        key_points=["19 March", "confirm attendees by 10 March"],
                        fact_ids=["f1", "f2"],
                        target_words=60,
                    )
                ]
            )
        if kind is SectionBody:
            self.draft_calls += 1
            return SectionBody(body=FIRST)
        raise AssertionError(f"unscripted call for {kind}")


class Loop:
    """Stands in for ``revise_document``: reads the document into the loop's text
    form, replaces one sentence, and records its inputs."""

    def __init__(self, *, rewrite: bool = True, stop: str = "condition_met") -> None:
        self.rewrite = rewrite
        self.stop = stop
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, document: Any, **kw: Any) -> RevisionResult:
        assert not isinstance(document, str)  # a text would be read as a path
        first = read_word_text(document.docx_path).text
        self.calls.append((first, kw))
        final = first.replace("attendees soon.", "attendees by 10 March. [[f2]]")
        if not self.rewrite:
            final = first
        return RevisionResult(
            spec=RevisionSpec(check="structure"),
            first_text=first,
            text=final,
            stop=self.stop,  # type: ignore[arg-type]
            reason="done",
            rounds=[],
            edits=[],
            unhandled=[],
            open_findings=[],
            left_for_authors=[],
        )


def install(monkeypatch: Any, loop: Loop) -> Script:
    script = Script()
    monkeypatch.setattr("andamentum.compose._call.run_agent_with_usage", script)
    monkeypatch.setattr(improve_module, "revise_document", loop)
    return script


async def test_real_workers_through_the_real_graph(tmp_path, monkeypatch):
    loop = Loop()
    script = install(monkeypatch, loop)
    source = tmp_path / "notes.md"
    source.write_text(SOURCE, encoding="utf-8")
    result = await write_document(
        "Email Jane Doe that the Apollo Labs demo moved to 19 March",
        out=tmp_path / "demo.compose",
        roles=Roles.all("test:model"),
        genre="email",
        sources=[str(source)],
        max_rounds=5,
        formats=["txt", "md"],
    )

    assert result.stop_reason == "goal_met"
    assert script.draft_calls == 1
    (text, kw) = loop.calls[0]
    assert text.startswith("## Demo date change\n\n### Body\n\n")
    assert [s.name for s in kw["sources"]] == ["brief", "facts", "notes.md"]
    assert "f2: Attendees by 10 March" in kw["sources"][1].text
    assert kw["target_words"] == result.brief.word_range
    assert kw["spec"].max_rounds == 5
    assert {c.name for c in kw["extra_checks"]} == {
        "missing_sections",
        "unknown_markers",
        "missing_must_include",
    }
    assert "[[f12]]" in kw["instructions"]

    bundle = tmp_path / "demo.compose"
    for name in ("brief.json", "outline.json", "improve.json", "log.jsonl", "report.md"):
        assert (bundle / name).is_file(), name
    assert not (bundle / "rounds.json").exists()
    email = (bundle / "out" / "email.txt").read_text(encoding="utf-8")
    assert email.startswith("Subject: Demo moved to 19 March\n\n")
    assert "[[" not in email and "attendees by 10 March" in email
    assert result.rounds == [] and result.failing_checks == []
    report = (bundle / "report.md").read_text(encoding="utf-8")
    assert "goal_met" in report and "drafter: test:model" in report
    facts = (bundle / "evidence" / "facts.json").read_text(encoding="utf-8")
    assert "invented" not in facts


async def test_the_section_file_is_written_from_the_final_text(tmp_path, monkeypatch):
    install(monkeypatch, Loop())
    source = tmp_path / "notes.md"
    source.write_text(SOURCE, encoding="utf-8")
    result = await write_document(
        "Email Jane Doe that the demo moved",
        out=tmp_path / "d.compose",
        roles=Roles.all("test:model"),
        genre="email",
        sources=[str(source)],
        formats=["txt"],
    )
    from andamentum.compose.bundle import Bundle

    (section,) = Bundle.open(result.folder).sections()
    assert section.status == "revised"
    assert "attendees by 10 March. [[f2]]" in section.body
    assert "attendees soon" not in section.body
    assert not section.body.startswith("#")


async def test_a_loop_that_keeps_nothing_leaves_the_sections_as_drafted(
    tmp_path, monkeypatch
):
    install(monkeypatch, Loop(rewrite=False, stop="no_gain"))
    source = tmp_path / "notes.md"
    source.write_text(SOURCE, encoding="utf-8")
    result = await write_document(
        "Email Jane Doe that the demo moved",
        out=tmp_path / "d.compose",
        roles=Roles.all("test:model"),
        genre="email",
        sources=[str(source)],
        formats=["txt"],
    )
    from andamentum.compose.bundle import Bundle

    (section,) = Bundle.open(result.folder).sections()
    assert section.status == "drafted" and section.body == FIRST
    assert result.stop_reason == "no_progress" and not result.goal_met


async def test_resuming_a_finished_bundle_makes_no_calls(tmp_path, monkeypatch):
    loop = Loop()
    script = install(monkeypatch, loop)
    source = tmp_path / "notes.md"
    source.write_text(SOURCE, encoding="utf-8")
    roles = Roles.all("test:model")
    first = await write_document(
        "Email Jane Doe that the demo moved to 19 March",
        out=tmp_path / "d.compose",
        roles=roles,
        genre="email",
        sources=[str(source)],
        formats=["txt"],
    )
    again = await continue_document(first.folder, roles=roles, formats=["txt"])
    assert again.stop_reason == "goal_met"
    assert script.draft_calls == 1 and len(loop.calls) == 1
