"""End-to-end tests of a checklist run over a text stub: no network, no model.

Markdown goes in, a ``ReviewResult`` the existing renderers consume comes out.
Beyond the happy path these pin what the mode promises and would otherwise be
easy to lose:

* the summary is a DETERMINISTIC coverage table, and a probe whose call failed
  reads ``not run`` there — never ``0``;
* a presence finding quotes the document and code finds the quote; an absence
  finding names the missing item and is DROPPED when a search term is found;
* one call per probe, and nothing else: no gap round, no merge, no refute call;
* co-detections are cross-linked, never merged;
* the confidentiality check runs before any call.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from andamentum.core.tests._text_stub import TextStub
from andamentum.whetstone._confidentiality import ConfidentialityMarkerError
from andamentum.whetstone.pipeline.checklist.bank import probe_bank_for
from andamentum.whetstone.pipeline.checklist.probes import Probe
from andamentum.whetstone.pipeline.checklist.run import run_checklist
from andamentum.whetstone.renderers import render_html, render_markdown
from andamentum.whetstone.review.prompts import REPAIR_INSTRUCTIONS
from andamentum.whetstone.schemas import ReviewResult
from andamentum.whetstone.sources import Source

SRC = (
    "# Introduction\n\nWe propose a fast method.\n\n"
    "# Results\n\nWe achieve 95% accuracy on the benchmark.\n"
)

_RESULTS_CLAIM = "We achieve 95% accuracy on the benchmark."

PRESENCE_PROBE = Probe(
    id="claim_outruns_evidence",
    title="Claims the evidence supports least well",
    instruction="Find claims the reported evidence supports least well.",
    shape="presence",
    quota=3,
    tags=("no_result", "weaker_than_claimed"),
)

ABSENCE_PROBE = Probe(
    id="missing_to_act",
    title="Information needed to act, and absent",
    instruction="Find things a reader needs in order to repeat this work.",
    shape="absence",
    quota=3,
)

_BANK = [PRESENCE_PROBE, ABSENCE_PROBE]


def _presence_block(quote: str, issue: str = "No baseline is reported.") -> str:
    return (
        "FINDING\nseverity: major\n"
        f'quote: "{quote}"\nissue: {issue}\n'
        "fix: Add the baseline.\ntag: no_result\nEND"
    )


def _absence_block(*terms: str, missing: str = "a statement of the sample size") -> str:
    return (
        "FINDING\nseverity: moderate\n"
        f"missing: {missing}\nterms: {' | '.join(terms)}\n"
        "issue: The reader cannot tell how many runs the number comes from.\n"
        "fix: State the number of runs.\nEND"
    )


def _title(prompt: str) -> str:
    return prompt.split("CHECK: ", 1)[1].splitlines()[0].strip()


def _answers(by_title: dict[str, str]) -> Callable[[str, str], str]:
    """A responder keyed on the probe title; the repair call answers DROP."""

    def respond(instructions: str, prompt: str) -> str:
        if instructions == REPAIR_INSTRUCTIONS:
            return "\n".join(f"{n}: DROP" for n in range(1, 10))
        return by_title[_title(prompt)]

    return respond


_STANDARD = {
    PRESENCE_PROBE.title: _presence_block(_RESULTS_CLAIM),
    ABSENCE_PROBE.title: _absence_block("sample size", "participants"),
}


async def _run(
    respond: Callable[[str, str], str],
    probes: list[Probe] = _BANK,
    *,
    text: str = SRC,
    stub: TextStub | None = None,
    **kwargs: Any,
) -> ReviewResult:
    stub = stub or TextStub(respond)
    return await run_checklist(
        text,
        model=cast(Any, stub.model),
        probes=probes,
        document_type="general",
        **kwargs,
    )


# ── end to end ──────────────────────────────────────────────────────────────


async def test_markdown_in_review_result_out_with_one_call_per_probe() -> None:
    stub = TextStub(_answers(_STANDARD))
    result = await _run(stub.respond, stub=stub)

    assert isinstance(result, ReviewResult)
    assert len(result.findings) == 2
    assert result.edits == []
    assert result.failed_criteria == []
    assert not result.degraded
    assert [c.section_id for c in result.document_map] == ["s1", "s2"]
    # Exactly one call per probe: no gap round, no merge, no refute, no repair
    # (every quote was found), no summary call.
    assert len(stub.calls) == len(_BANK)
    assert result.metrics.llm_calls == len(_BANK)
    assert result.metrics.investigated_findings_count == 2
    assert result.metrics.reflection_rounds_used == 0


async def test_every_call_reads_the_whole_document() -> None:
    stub = TextStub(_answers(_STANDARD))
    await _run(stub.respond, stub=stub)

    assert len(stub.calls) == 2
    for _instructions, prompt in stub.calls:
        assert SRC.strip() in prompt


async def test_summary_is_the_coverage_table() -> None:
    result = await _run(_answers(_STANDARD))

    summary = result.summary
    assert summary.startswith("## Checklist coverage")
    assert "| Check | Findings | Severity | Ran |" in summary
    assert f"| {PRESENCE_PROBE.title} | 1 of 3 | 1 major | yes |" in summary
    assert f"| {ABSENCE_PROBE.title} | 1 of 3 | 1 moderate | yes |" in summary
    assert "not run" not in summary
    assert "unverifiable" not in summary


async def test_summary_is_byte_identical_across_two_identical_runs() -> None:
    first = await _run(_answers(_STANDARD))
    second = await _run(_answers(_STANDARD))
    assert first.summary == second.summary


async def test_rows_follow_bank_order_not_answer_order() -> None:
    result = await _run(_answers(_STANDARD), [ABSENCE_PROBE, PRESENCE_PROBE])
    summary = result.summary
    assert summary.index(ABSENCE_PROBE.title) < summary.index(PRESENCE_PROBE.title)


async def test_findings_carry_source_probe_category_and_document_offsets() -> None:
    result = await _run(_answers(_STANDARD), [PRESENCE_PROBE])

    (finding,) = result.findings
    assert finding.source == "checklist"
    assert finding.category == PRESENCE_PROBE.id  # the probe id, verbatim
    assert finding.title == PRESENCE_PROBE.title
    assert finding.severity == "major"
    assert finding.fix == "Add the baseline."

    (quote,) = finding.quotes
    assert quote.section_id == "s2"
    assert finding.sections_involved == ["s2"]
    # The offsets are an address in the whole document, found by code.
    assert SRC[quote.char_start : quote.char_end] == _RESULTS_CLAIM


# ── the two shapes ──────────────────────────────────────────────────────────


async def test_absence_finding_has_no_quote_and_a_self_sufficient_rationale() -> None:
    result = await _run(_answers(_STANDARD), [ABSENCE_PROBE])

    (finding,) = result.findings
    assert finding.quotes == []
    assert finding.sections_involved == []
    assert finding.category == ABSENCE_PROBE.id
    assert "The reader cannot tell how many runs" in finding.rationale
    assert "a statement of the sample size" in finding.rationale
    assert finding.rationale != finding.title


async def test_a_missing_item_written_with_a_full_stop_does_not_double_it() -> None:
    answer = _absence_block("zzz", missing="the energy result.")
    result = await _run(_answers({ABSENCE_PROBE.title: answer}), [ABSENCE_PROBE])

    (finding,) = result.findings
    assert finding.rationale.endswith("Missing from the document: the energy result.")


async def test_absence_finding_with_a_term_in_the_document_is_dropped() -> None:
    """The conservative rule: ANY search term found refutes the finding, and
    the row says a finding was discarded rather than reading a clean 0."""
    answer = _absence_block("sample size", "95% accuracy", missing="an accuracy")
    result = await _run(_answers({ABSENCE_PROBE.title: answer}), [ABSENCE_PROBE])

    assert result.findings == []
    assert f"| {ABSENCE_PROBE.title} | 0 of 3 (1 unverifiable) | — | yes |" in (
        result.summary
    )
    assert result.failed_criteria == []
    assert not result.degraded


async def test_terms_written_with_commas_are_split_and_still_refute() -> None:
    answer = (
        "FINDING\nseverity: minor\nmissing: an accuracy\n"
        "terms: sample size, 95% accuracy\nissue: Not stated.\nfix: State it.\nEND"
    )
    result = await _run(_answers({ABSENCE_PROBE.title: answer}), [ABSENCE_PROBE])
    assert result.findings == []


async def test_a_term_found_only_in_a_source_does_not_refute() -> None:
    """The absence rule reads the document alone."""
    answer = _absence_block("n = 48", missing="the number of runs")
    result = await _run(
        _answers({ABSENCE_PROBE.title: answer}),
        [ABSENCE_PROBE],
        sources=[Source(name="runs.csv", text="run,n\nA,n = 48\n")],
    )
    assert len(result.findings) == 1


async def test_an_absence_finding_with_no_terms_is_counted_unverifiable() -> None:
    answer = (
        "FINDING\nseverity: minor\nmissing: a baseline\n"
        "issue: Not stated.\nfix: State it.\nEND"
    )
    result = await _run(_answers({ABSENCE_PROBE.title: answer}), [ABSENCE_PROBE])

    assert result.findings == []
    assert f"| {ABSENCE_PROBE.title} | 0 of 3 (1 unverifiable) | — | yes |" in (
        result.summary
    )


async def test_a_probe_with_nothing_to_report_reads_zero_not_not_run() -> None:
    result = await _run(_answers({p.title: "NONE" for p in _BANK}))

    assert result.findings == []
    assert f"| {PRESENCE_PROBE.title} | 0 of 3 | — | yes |" in result.summary
    assert "not run" not in result.summary


# ── the quote check ─────────────────────────────────────────────────────────


async def test_an_unfound_quote_gets_one_repair_call_and_is_then_anchored() -> None:
    def respond(instructions: str, prompt: str) -> str:
        if instructions == REPAIR_INSTRUCTIONS:
            return f'1: quote: "{_RESULTS_CLAIM}"'
        return _presence_block("We reached about ninety-five percent.")

    stub = TextStub(respond)
    result = await _run(respond, [PRESENCE_PROBE], stub=stub)

    assert len(stub.calls) == 2  # the probe, then the one repair call
    (finding,) = result.findings
    assert SRC[finding.quotes[0].char_start : finding.quotes[0].char_end] == (
        _RESULTS_CLAIM
    )
    assert result.metrics.quotes_unanchored == 1
    assert result.metrics.quotes_repaired == 1
    assert result.metrics.quotes_dropped == 0


async def test_a_hallucinated_quote_is_dropped_and_its_row_is_not_a_clean_zero() -> (
    None
):
    answer = _presence_block("We cured cancer in a single afternoon.")
    result = await _run(_answers({PRESENCE_PROBE.title: answer}), [PRESENCE_PROBE])

    assert result.findings == []
    assert f"| {PRESENCE_PROBE.title} | 0 of 3 (1 unverifiable) | — | yes |" in (
        result.summary
    )
    assert result.metrics.quotes_dropped == 1
    assert "which is a result: that defect was looked for" not in result.summary


async def test_one_repair_call_serves_every_probe() -> None:
    other = Probe(id="term_drift", title="Drifting terms", instruction="Find drift.")
    stub = TextStub(
        _answers({p.title: _presence_block("nowhere") for p in (PRESENCE_PROBE, other)})
    )
    await _run(stub.respond, [PRESENCE_PROBE, other], stub=stub)

    repairs = [c for c in stub.calls if c[0] == REPAIR_INSTRUCTIONS]
    assert len(stub.calls) == 3 and len(repairs) == 1


# ── degraded coverage ───────────────────────────────────────────────────────


async def test_a_failed_call_reads_not_run_and_degrades_the_result() -> None:
    """``0`` says the defect was looked for and is not there; ``not run`` says
    nobody looked. A probe whose call raised must read the second."""

    def respond(instructions: str, prompt: str) -> str:
        if _title(prompt) == ABSENCE_PROBE.title:
            raise RuntimeError("simulated provider failure")
        return _presence_block(_RESULTS_CLAIM)

    result = await _run(respond)

    assert result.failed_criteria == [ABSENCE_PROBE.title]
    assert result.degraded
    assert "1/2" in result.degraded_reason
    assert f"| {ABSENCE_PROBE.title} | not run | not run | no |" in result.summary
    assert "**Coverage is incomplete.**" in result.summary
    assert "ran 1 of 2 checks" in result.summary
    # Signal already acquired is still returned whole.
    assert [f.category for f in result.findings] == [PRESENCE_PROBE.id]


async def test_a_cut_answer_marks_the_probe_not_run_and_the_run_goes_on() -> None:
    cut = TextStub(_answers(_STANDARD), finish_reason="length")
    result = await _run(cut.respond, stub=cut)

    assert result.failed_criteria == [p.title for p in _BANK]
    assert result.findings == []
    assert result.degraded
    assert f"| {PRESENCE_PROBE.title} | not run | not run | no |" in result.summary


async def test_an_unreadable_answer_marks_the_probe_not_run() -> None:
    result = await _run(
        _answers(
            {
                PRESENCE_PROBE.title: "I could not find anything.",
                ABSENCE_PROBE.title: "NONE",
            }
        )
    )
    assert result.failed_criteria == [PRESENCE_PROBE.title]
    assert f"| {ABSENCE_PROBE.title} | 0 of 3 | — | yes |" in result.summary


async def test_a_cut_repair_call_drops_its_findings_and_degrades() -> None:
    def respond(instructions: str, prompt: str) -> str:
        return "" if instructions == REPAIR_INSTRUCTIONS else _presence_block("nowhere")

    class _CutRepair(TextStub):
        async def _answer(self, messages: Any, info: Any) -> Any:
            response = await super()._answer(messages, info)
            if self.calls[-1][0] == REPAIR_INSTRUCTIONS:
                response.finish_reason = "length"
            return response

    stub = _CutRepair(respond)
    result = await _run(respond, [PRESENCE_PROBE], stub=stub)

    assert result.findings == []
    assert result.degraded
    assert "repair" in result.degraded_reason
    assert f"| {PRESENCE_PROBE.title} | 0 of 3 (1 unverifiable) | — | yes |" in (
        result.summary
    )


async def test_an_empty_bank_is_degraded_not_clean() -> None:
    stub = TextStub(lambda _i, _p: "NONE")
    result = await _run(stub.respond, [], stub=stub)

    assert stub.calls == []
    assert result.degraded
    assert "empty probe bank" in result.degraded_reason


# ── co-detection ────────────────────────────────────────────────────────────


async def test_two_probes_on_one_passage_are_cross_linked_and_both_kept() -> None:
    other = Probe(
        id="reach_beyond_scope", title="Reach beyond scope", instruction="Find reach."
    )
    answers = {
        PRESENCE_PROBE.title: _presence_block(_RESULTS_CLAIM),
        other.title: _presence_block("95% accuracy on the benchmark", "Too broad."),
    }
    result = await _run(_answers(answers), [PRESENCE_PROBE, other])

    assert len(result.findings) == 2
    by_category = {f.category: f for f in result.findings}
    assert by_category["claim_outruns_evidence"].corroborated_by == [
        "reach_beyond_scope"
    ]
    assert by_category["reach_beyond_scope"].corroborated_by == [
        "claim_outruns_evidence"
    ]
    assert "also flagged by" in by_category["claim_outruns_evidence"].rationale


# ── sources ─────────────────────────────────────────────────────────────────

_TABLE = Source(name="results.csv", text="metric,value\naccuracy,0.91\n")


async def test_every_call_sees_the_sources_and_a_finding_may_quote_one() -> None:
    answer = (
        "FINDING\nseverity: major\n"
        f'quote: "{_RESULTS_CLAIM}"\nsource: results.csv | "accuracy,0.91"\n'
        "issue: The draft says 95% and the table says 0.91.\nfix: Correct the number.\nEND"
    )
    stub = TextStub(_answers({PRESENCE_PROBE.title: answer}))
    result = await _run(stub.respond, [PRESENCE_PROBE], stub=stub, sources=[_TABLE])

    (_, prompt) = stub.calls[0]
    assert '<source name="results.csv">' in prompt and "accuracy,0.91" in prompt
    (finding,) = result.findings
    assert [q.source for q in finding.quotes] == ["", "results.csv"]
    assert finding.sections_involved == ["s2"]


async def test_without_sources_the_prompt_has_no_source_block() -> None:
    stub = TextStub(_answers(_STANDARD))
    await _run(stub.respond, stub=stub)
    assert all("<source" not in prompt for _i, prompt in stub.calls)


# ── gates before any call ───────────────────────────────────────────────────


async def test_the_confidentiality_check_runs_before_any_call() -> None:
    stub = TextStub(lambda _i, _p: "NONE")
    marked = "Manuscript ID: ABC-123\nReviewer Instructions follow.\n\n" + SRC
    with pytest.raises(ConfidentialityMarkerError):
        await _run(stub.respond, text=marked, stub=stub)
    assert stub.calls == []


async def test_auto_costs_one_classifier_call_and_a_named_type_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    async def classify(**_kwargs: Any) -> str:
        asked.append("classifier")
        return "general"

    monkeypatch.setattr("andamentum.whetstone._document_type.classify", classify)
    bank = probe_bank_for("general")

    auto = TextStub(lambda _i, _p: "NONE")
    result = await run_checklist(SRC, model=cast(Any, auto.model), document_type="auto")
    assert asked == ["classifier"]
    assert len(auto.calls) == len(bank)  # the probes only: the classifier is stubbed
    assert result.metrics.llm_calls == 1 + len(bank)  # and counted

    asked.clear()
    named = TextStub(lambda _i, _p: "NONE")
    result = await run_checklist(
        SRC, model=cast(Any, named.model), document_type="general"
    )
    assert asked == []
    assert result.metrics.llm_calls == len(bank)


# ── the renderers are unchanged ─────────────────────────────────────────────


async def test_the_markdown_and_html_renderers_accept_a_checklist_result(
    tmp_path: Path,
) -> None:
    result = await _run(_answers(_STANDARD))

    markdown = render_markdown(result, tmp_path / "review.md")
    assert "Checklist coverage" in markdown
    assert PRESENCE_PROBE.title in markdown

    html = render_html(result, tmp_path / "review.html")
    assert "<html" in html.lower()


# ── the deliberate omissions ────────────────────────────────────────────────


def test_checklist_has_no_depth_and_no_graph() -> None:
    import inspect
    import re

    from andamentum.whetstone.pipeline import checklist as package
    from andamentum.whetstone.pipeline.checklist import run_checklist as entry

    assert "depth" not in inspect.signature(entry).parameters
    offender = re.compile(
        r"^\s*(?:from|import)\s+.*\b(pydantic_graph|gap_pass|refute_pass|merge_in_code)\b",
        re.M,
    )
    for module in sorted(Path(package.__file__).parent.glob("*.py")):
        found = offender.search(module.read_text(encoding="utf-8"))
        assert found is None, (
            f"{module.name}: {found.group(0).strip() if found else ''}"
        )
