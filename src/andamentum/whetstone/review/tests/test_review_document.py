"""``review_document``: the public review over a stub model.

Opens the document, checks confidentiality, resolves the reviewer and the
criteria, calls the reviewer, then adds the novelty check and the editor.
"""

from __future__ import annotations

from typing import Any

import pytest

from andamentum.core.tests._text_stub import TextStub
from andamentum.whetstone import ConfidentialityMarkerError, Source, reviewer_profile
from andamentum.whetstone.pipeline.criteria import Criterion
from andamentum.whetstone.review import review_document, review_text
from andamentum.whetstone.reviewed_document import ReviewedDocument
from andamentum.whetstone.schemas import DeclinedFinding, Edit, Finding

TEXT = (
    "# Apollo\n\n"
    "Apollo reaches a coverage of 94.1% in the second run.\n\n"
    "Jane Doe checked every entry by hand.\n"
)
TABLE = Source("results/coverage.csv", "run,coverage\nrun1,0.870\nrun2,0.914\n")
def _m(stub: TextStub) -> Any:
    """The stub model, typed loose: `review_document` takes the id string in its signature."""
    return stub.model


ONE = [Criterion(name="Evidence", questions=["Is it true?"])]
FINDING = (
    "FINDING\nseverity: major\ntitle: Wrong number\ncriterion: Evidence\n"
    'quote: "coverage of 94.1%"\nsource: results/coverage.csv | "run2,0.914"\n'
    "issue: The text says 94.1% but the table says 0.914\nfix: Change it\nEND"
)


def answer(instructions: str, prompt: str) -> str:
    return FINDING


async def test_the_reviewer_runs_over_the_document_and_its_sources() -> None:
    stub = TextStub(answer)
    result = await review_document(
        TEXT, model=_m(stub), sources=[TABLE], criteria=ONE,
        document_type="general", editor=False,
    )  # fmt: skip
    [finding] = result.findings
    assert {q.source for q in finding.quotes} == {"", "results/coverage.csv"}
    assert result.summary == "1 findings: 1 major."
    assert result.metrics.llm_calls == 1
    assert "results/coverage.csv" in stub.calls[0][1]
    assert result.edits == [] and result.novelty_claims == []
    assert result.novelty_checked is False


async def test_extra_criteria_are_reviewed_beside_the_chosen_set() -> None:
    stub = TextStub(lambda i, p: "NONE")
    extra = [Criterion(name="Condition", questions=["Is the flow correct?"])]
    await review_document(
        TEXT, model=_m(stub), criteria=ONE, extra_criteria=extra,
        document_type="general", editor=False,
    )  # fmt: skip
    prompts = [prompt for _, prompt in stub.calls]
    assert len(prompts) == 2
    assert any("Criterion: Evidence" in p for p in prompts)
    assert any("Is the flow correct?" in p for p in prompts)


async def test_a_path_is_opened_and_its_baseline_removed(tmp_path: Any) -> None:
    path = tmp_path / "draft.md"
    path.write_text(TEXT)
    stub = TextStub(lambda i, p: "NONE")
    result = await review_document(
        str(path), model=_m(stub), criteria=ONE, document_type="general", editor=False
    )
    assert result.findings == []
    assert [p.name for p in tmp_path.iterdir()] == ["draft.md"]


async def test_the_depth_reaches_the_reviewer() -> None:
    stub = TextStub(lambda i, p: "NONE")
    await review_document(
        TEXT, model=_m(stub), criteria=ONE * 3, document_type="general",
        editor=False, depth="quick",
    )  # fmt: skip
    assert len(stub.calls) == 1


async def test_the_reviewer_profile_brief_reaches_every_finding_call() -> None:
    stub = TextStub(lambda i, p: "NONE")
    profile = reviewer_profile("claims")
    result = await review_document(
        TEXT, model=_m(stub), reviewer=profile, document_type="academic", editor=False
    )
    assert stub.calls
    assert all("REVIEWER BRIEF" in prompt for _, prompt in stub.calls)
    assert profile.brief.strip()[:40] in stub.calls[0][1]
    assert result.reviewer_header is not None
    assert result.reviewer_header.identity == profile.identity


async def test_no_brief_for_the_default_reviewer() -> None:
    stub = TextStub(lambda i, p: "NONE")
    await review_document(
        TEXT, model=_m(stub), criteria=ONE, document_type="general", editor=False
    )
    assert "REVIEWER BRIEF" not in stub.calls[0][1]


async def test_a_confidentiality_marker_stops_the_run_before_any_call() -> None:
    stub = TextStub(answer)
    with pytest.raises(ConfidentialityMarkerError):
        await review_document(
            "Manuscript ID: 123\n\nSome text.\n", model=_m(stub), criteria=ONE,
            document_type="general",
        )  # fmt: skip
    assert stub.calls == []
    await review_document(
        "Manuscript ID: 123\n\nSome text.\n", model=_m(stub), criteria=ONE,
        document_type="general", confirm_own_draft=True, editor=False,
    )  # fmt: skip
    assert stub.calls


async def test_criteria_and_guidelines_exclude_each_other() -> None:
    with pytest.raises(ValueError, match="not both"):
        await review_document(
            TEXT, model="stub:none", criteria=ONE, guidelines_text="be kind"
        )


async def test_novelty_research_needs_the_novelty_check() -> None:
    from andamentum.deep_research import NoveltyResearch

    with pytest.raises(ValueError, match="check_novelty"):
        await review_document(
            TEXT, model="stub:none", criteria=ONE, novelty_research=NoveltyResearch()
        )


async def test_no_criteria_means_no_call_at_any_depth() -> None:
    stub = TextStub(answer)
    doc = ReviewedDocument.from_markdown(TEXT)
    try:
        for depth in ("quick", "standard", "deep"):
            result = await review_text(
                doc, model=_m(stub), criteria=[], depth=depth  # type: ignore[arg-type]
            )
            assert result.findings == []
    finally:
        doc.cleanup()
    assert stub.calls == []


async def test_the_editor_reads_the_public_findings_and_the_extra_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    sentinel = Edit(
        title="t", rationale="r", section_id="s1", char_start=0, char_end=4,
        original_text="abcd", new_text="ABCD",
    )  # fmt: skip

    class Declined:
        criterion, issue, why, section_id, finding_id = "c", "i", "w", "s1", "f1"

    async def fake_run_editor(sections: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return [sentinel], [Declined()]

    monkeypatch.setattr("andamentum.whetstone.pipeline.editor.run_editor", fake_run_editor)
    extra = Finding(
        title="Entry not found", severity="minor", confidence="medium", rationale="r",
        source="lookup",
    )  # fmt: skip
    stub = TextStub(answer)
    result = await review_document(
        TEXT, model=_m(stub), sources=[TABLE], criteria=ONE,
        document_type="general", extra_findings=[extra],
    )  # fmt: skip
    assert [f.title for f in seen["findings"]] == ["Wrong number", "Entry not found"]
    assert result.edits == [sentinel]
    assert result.declined_findings == [
        DeclinedFinding(criterion="c", issue="i", why="w", section_id="s1", finding_id="f1")
    ]
    assert result.metrics.edits_count == 1
    assert [f.title for f in result.findings] == ["Wrong number", "Entry not found"]
    assert result.summary == "2 findings: 1 major, 1 minor."


async def test_the_novelty_check_lists_claims_and_adds_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from andamentum.whetstone.pipeline import novelty

    target = novelty.NoveltyTarget(
        claim_text="Apollo is the first", short_summary="first logger",
        why_load_bearing="headline",
    )  # fmt: skip
    other = novelty.NoveltyTarget(
        claim_text="Apollo is unique", short_summary="unique logger", why_load_bearing="h"
    )

    async def fake_flag(sections: Any, source: str, *, agent_model: str, cap: int = 8):
        return [target, other]

    async def fake_search(targets: Any, *, agent_model: str, research: Any = None):
        return [
            novelty.NoveltyEvidence(target=target, is_novel=False, confidence=0.85),
            novelty.NoveltyEvidence(target=other, error="timeout"),
        ]

    monkeypatch.setattr(novelty, "flag_novelty_targets", fake_flag)
    monkeypatch.setattr(novelty, "run_novelty_searches", fake_search)
    stub = TextStub(lambda i, p: "NONE")
    result = await review_document(
        TEXT, model=_m(stub), criteria=ONE, document_type="general",
        editor=False, check_novelty=True,
    )  # fmt: skip
    assert result.novelty_checked is True
    assert [c.short_summary for c in result.novelty_claims] == [
        "first logger", "unique logger",
    ]  # fmt: skip
    [finding] = result.findings
    assert finding.category == "novelty" and finding.quotes == []
    assert finding.severity == "major"
    assert result.failed_criteria == ["novelty: 'unique logger' not assessed (timeout)"]
    assert result.degraded is False


async def test_the_novelty_check_does_not_run_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from andamentum.whetstone.pipeline import novelty

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("nothing may be flagged or searched")

    monkeypatch.setattr(novelty, "flag_novelty_targets", boom)
    monkeypatch.setattr(novelty, "run_novelty_searches", boom)
    stub = TextStub(lambda i, p: "NONE")
    result = await review_document(
        TEXT, model=_m(stub), criteria=ONE, document_type="general", editor=False
    )
    assert result.novelty_claims == [] and result.novelty_checked is False
