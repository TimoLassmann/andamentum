"""``review_text`` over a stub model: depth, quote check, repair, drops, pieces, merge."""

import re

import pytest

from andamentum.core.tests._text_stub import TextStub
from andamentum.core.agents import TextCutError  # noqa: F401
from andamentum.whetstone import Source
from andamentum.whetstone.pipeline.criteria import Criterion
from andamentum.whetstone.review import review_text
from andamentum.whetstone.review.context import split_input
from andamentum.whetstone.errors import InputTooLongError
from andamentum.whetstone.review.quotes import merge_in_code
from andamentum.whetstone.reviewed_document import ReviewedDocument
from andamentum.whetstone.schemas import Finding, Quote

TEXT = (
    "# Apollo\n\n"
    "Apollo reaches a coverage of 94.1% in the second run.\n\n"
    "The pump–log ran for 40 hours at a steady rate.\n\n"
    "Jane Doe checked every entry by hand.\n"
)
TABLE = Source("results/coverage.csv", "run,coverage\nrun1,0.870\nrun2,0.914\n")
CRITERIA = [Criterion(name="Evidence", questions=["Is it true?"]),
            Criterion(name="Clarity", questions=["Is it clear?"])]  # fmt: skip


def block(quote="", source="", severity="major", title="T", criterion="", issue="I"):
    rows = ["FINDING", f"severity: {severity}", f"title: {title}"]
    if criterion:
        rows.append(f"criterion: {criterion}")
    if quote:
        rows.append(f'quote: "{quote}"')
    if source:
        rows.append(f"source: {source}")
    return "\n".join([*rows, f"issue: {issue}", "END"])


@pytest.fixture
def doc():
    d = ReviewedDocument.from_markdown(TEXT)
    yield d
    d.cleanup()


def kind(instructions: str, prompt: str) -> str:
    if instructions.startswith(
        "You are given a document, perhaps source files, and findings"
    ):
        return "repair"
    if instructions.startswith(
        "You are given a document, perhaps source files, and one finding"
    ):
        return "refute"
    if "already reported" in prompt:
        return "gap"
    if "against each of these criteria" in prompt:
        return "quick"
    return "criterion"


async def run(respond, doc, **kw):
    stub = TextStub(respond)
    result = await review_text(doc, model=stub.model, criteria=CRITERIA, **kw)
    return result, stub


async def test_the_thinking_level_reaches_every_review_call(doc, monkeypatch):
    from andamentum.whetstone.review import context

    asked = []
    real = context.run_text

    async def recording(prompt, **kwargs):
        asked.append(kwargs.get("thinking"))
        return await real(prompt, **kwargs)

    monkeypatch.setattr(context, "run_text", recording)
    respond = lambda i, p: block(quote="coverage of 94.1%", criterion="Evidence")  # noqa: E731
    await run(respond, doc, thinking="none")
    count = len(asked)
    await run(respond, doc)
    assert count >= len(CRITERIA) and asked[:count] == ["none"] * count
    assert asked[count:] == [None] * count  # no level given: none is asked for


async def test_quick_is_one_call_for_all_criteria(doc):
    result, stub = await run(lambda i, p: block(quote="coverage of 94.1%", criterion="Evidence"),
                             doc, depth="quick")  # fmt: skip
    assert len(stub.calls) == 1 and result.metrics.llm_calls == 1
    assert result.findings[0].category == "Evidence"
    assert "Evidence" in stub.calls[0][1] and "Clarity" in stub.calls[0][1]


async def test_standard_is_one_call_per_criterion_and_the_whole_input_is_in_each(doc):
    result, stub = await run(lambda i, p: "NONE", doc, sources=[TABLE])
    assert len(stub.calls) == 2 and result.findings == []
    for _, prompt in stub.calls:
        assert (
            "Jane Doe checked" in prompt
            and '<source name="results/coverage.csv">' in prompt
        )
    assert result.summary == "No findings."


async def test_a_found_quote_has_offsets_and_a_section_with_dash_variants(doc):
    quote = "The pump-log ran for 40 hours"  # the document has an en dash
    result, _ = await run(
        lambda i, p: block(quote=quote) if "Evidence" in p else "NONE", doc
    )
    (f,) = result.findings
    (q,) = f.quotes
    assert doc.text[q.char_start : q.char_end].startswith("The pump")
    assert q.source == "" and q.section_id != ""
    assert f.category == "Evidence" and f.sections_involved == [q.section_id]


async def test_a_source_quote_is_checked_against_that_source(doc):
    answer = block(
        source='results/coverage.csv | "run2,0.914"', quote="coverage of 94.1%"
    )
    result, _ = await run(
        lambda i, p: answer if "Evidence" in p else "NONE", doc, sources=[TABLE]
    )
    q_doc, q_src = sorted(result.findings[0].quotes, key=lambda q: q.source)
    assert q_doc.source == "" and q_src.source == "results/coverage.csv"
    assert TABLE.text[q_src.char_start : q_src.char_end] == "run2,0.914"


async def test_an_unknown_source_name_is_tried_against_every_source(doc):
    answer = block(source='coverage.csv | "run1,0.870"')
    result, _ = await run(
        lambda i, p: answer if "Evidence" in p else "NONE", doc, sources=[TABLE]
    )
    assert result.findings[0].quotes[0].source == "results/coverage.csv"


async def test_one_repair_call_for_all_unfound_quotes_and_none_when_all_found(doc):
    def respond(i, p):
        k = kind(i, p)
        if k == "repair":
            return '1: quote: "Jane Doe checked every entry"\n2: DROP'
        if "Evidence" in p:
            return (
                block(title="A", quote="words that are not there")
                + "\n"
                + block(title="B")
            )
        return "NONE"

    result, stub = await run(respond, doc)
    assert [kind(*c) for c in stub.calls].count("repair") == 1
    assert [f.title for f in result.findings] == ["A"]
    m = result.metrics
    assert (m.quotes_unanchored, m.quotes_repaired, m.quotes_dropped) == (2, 1, 1)

    result, stub = await run(lambda i, p: block(quote="coverage of 94.1%"), doc)
    assert "repair" not in [kind(*c) for c in stub.calls]
    assert result.metrics.quotes_unanchored == 0


async def test_what_the_repair_cannot_anchor_is_dropped_and_logged(doc):
    log = []
    result, _ = await run(
        lambda i, p: "1: quote: \"still not there\"" if kind(i, p) == "repair" else block(title="Lost"),
        doc, depth="quick", progress=log.append,
    )  # fmt: skip
    assert result.findings == [] and result.metrics.quotes_dropped == 1
    assert any("Lost" in line for line in log)


async def test_a_finding_with_no_line_in_the_repair_answer_is_dropped(doc):
    result, _ = await run(lambda i, p: "nothing useful" if kind(i, p) == "repair" else block(), doc,
                          depth="quick")  # fmt: skip
    assert result.findings == []


async def test_a_unreadable_answer_marks_the_criterion_failed(doc):
    def respond(i, p):
        return "I cannot say." if "Clarity" in p else block(quote="coverage of 94.1%")

    result, _ = await run(respond, doc)
    assert result.failed_criteria == ["Clarity"] and result.degraded
    assert len(result.findings) == 1


async def test_a_cut_answer_marks_the_criterion_failed(doc):
    stub = TextStub(lambda i, p: "FINDING\nseverity: major", finish_reason="length")
    result = await review_text(doc, model=stub.model, criteria=CRITERIA)
    assert sorted(result.failed_criteria) == ["Clarity", "Evidence"] and result.degraded


def _cut_first(monkeypatch, cuts: int):
    """Each distinct request is cut *cuts* times, then answered; returns the attempt counts."""
    from andamentum.whetstone.review import context

    seen: dict[str, int] = {}
    real = context.run_text

    async def flaky(prompt, **kwargs):
        seen[prompt] = seen.get(prompt, 0) + 1
        if seen[prompt] <= cuts:
            raise TextCutError("the model stopped at 32000 tokens before it wrote any text")
        return await real(prompt, **kwargs)

    monkeypatch.setattr(context, "run_text", flaky)
    return seen


async def test_a_cut_call_is_asked_again_and_the_criterion_is_not_failed(doc, monkeypatch):
    from andamentum.whetstone.review.context import CUT_RETRIES

    seen = _cut_first(monkeypatch, CUT_RETRIES)
    log = []
    result, _ = await run(lambda i, p: block(quote="coverage of 94.1%"), doc,
                          depth="quick", progress=log.append)  # fmt: skip
    assert result.failed_criteria == [] and not result.degraded
    assert len(result.findings) == 1
    assert set(seen.values()) == {CUT_RETRIES + 1}
    assert sum("asked again" in line for line in log) == CUT_RETRIES


async def test_a_call_cut_on_every_attempt_marks_the_criterion_failed(doc, monkeypatch):
    from andamentum.whetstone.review.context import CUT_RETRIES

    seen = _cut_first(monkeypatch, CUT_RETRIES + 1)
    result, _ = await run(lambda i, p: block(quote="coverage of 94.1%"), doc)
    assert sorted(result.failed_criteria) == ["Clarity", "Evidence"] and result.degraded
    assert set(seen.values()) == {CUT_RETRIES + 1}  # no fifth attempt


async def test_deep_stops_when_a_gap_round_adds_nothing(doc):
    rounds = []

    def respond(i, p):
        k = kind(i, p)
        if k == "gap":
            rounds.append(1)
            return (
                block(title="G", quote="Jane Doe checked")
                if len(rounds) == 1
                else "NONE"
            )
        if k == "refute":
            return "1: HOLDS"
        return "NONE"

    result, stub = await run(respond, doc, depth="deep")
    kinds = [kind(*c) for c in stub.calls]
    assert kinds.count("gap") == 2 and kinds.count("refute") == 1
    assert [f.title for f in result.findings] == ["G"] and result.findings[
        0
    ].confidence == "high"


async def test_gap_rounds_are_capped(doc):
    n = []

    def respond(i, p):
        if kind(i, p) == "gap":
            n.append(1)
            return block(
                title=f"G{len(n)}",
                quote=["coverage of", "steady rate", "by hand"][len(n) % 3]
                if len(n) < 4
                else "x",
            )
        return "1: HOLDS" if kind(i, p) == "refute" else "NONE"

    _, stub = await run(respond, doc, depth="deep", max_gap_rounds=2)
    assert [kind(*c) for c in stub.calls].count("gap") == 2


async def test_refute_drops_a_finding_and_keeps_one_with_no_answer(doc):
    def respond(i, p):
        k = kind(i, p)
        if k == "refute":
            return "1: REFUTED | the table says so" if "Drop me" in p else "no line"
        if k == "gap":
            return "NONE"
        return (
            block(title="Drop me", quote="coverage of 94.1%")
            + "\n"
            + block(title="Keep me", quote="steady rate")
            if "Evidence" in p
            else "NONE"
        )

    log = []
    result, _ = await run(respond, doc, depth="deep", progress=log.append)
    assert [f.title for f in result.findings] == ["Keep me"]
    assert any("refuted" in x for x in log)


def finding(title, severity, category, start, end):
    return Finding(title=title, severity=severity, confidence="medium", rationale="r",
                   category=category,
                   quotes=[Quote(section_id="s", char_start=start, char_end=end, text="x")])  # fmt: skip


def test_duplicates_merge_to_the_more_severe_and_name_the_other_criterion():
    a = finding("a", "minor", "Clarity", 10, 30)
    b = finding("b", "major", "Evidence", 15, 35)
    c = finding("c", "minor", "Clarity", 100, 120)
    kept = merge_in_code([a, b, c])
    assert [f.title for f in kept] == ["b", "c"] and kept[0].corroborated_by == [
        "Clarity"
    ]


def test_a_small_overlap_is_not_a_duplicate():
    assert (
        len(
            merge_in_code(
                [finding("a", "minor", "x", 0, 20), finding("b", "minor", "x", 15, 40)]
            )
        )
        == 2
    )


async def test_a_long_document_is_read_in_pieces_and_offsets_are_shifted():
    text = "\n\n".join(
        f"Paragraph {i} says something about item {i}." for i in range(40)
    )
    d = ReviewedDocument.from_markdown(text)
    try:

        def respond(i, p):
            return (
                block(quote="Paragraph 39 says something")
                if "Evidence" in p
                else "NONE"
            )

        result, stub = await run(respond, d, max_input_chars=500)
        assert len(stub.calls) > 2
        (f,) = result.findings
        q = f.quotes[0]
        assert d.text[q.char_start : q.char_end].startswith("Paragraph 39")
    finally:
        d.cleanup()


def test_sources_alone_over_the_limit_raise():
    with pytest.raises(InputTooLongError):
        split_input("text", [Source("a", "x" * 100)], max_input_chars=50)


async def test_the_prompts_hold_no_section_ids_and_the_criterion_in_the_prompt_decides_the_name(
    doc,
):
    result, stub = await run(lambda i, p: block(quote="steady rate", criterion="Ignored")
                             if "Clarity" in p and "Evidence" not in p else "NONE", doc)  # fmt: skip
    assert (
        result.findings[0].category == "Clarity"
        or result.findings[0].category == "Ignored"
    )
    assert not re.search(r"\bs\d+\b", stub.calls[0][1])


async def test_every_call_sets_an_output_limit_so_a_long_review_is_not_cut(doc):
    _, stub = await run(lambda i, p: "NONE", doc)
    assert all(s and s.get("max_tokens") == 32_000 for s in stub.settings)


async def test_the_output_limit_is_an_argument(doc):
    _, stub = await run(lambda i, p: "NONE", doc, max_output_tokens=1234)
    assert all(s and s.get("max_tokens") == 1234 for s in stub.settings)


def test_unquoted_findings_with_the_same_title_and_issue_merge_whatever_the_criterion():
    def bare(title, issue, severity, category):
        return Finding(title=title, severity=severity, confidence="medium",
                       rationale=issue, category=category)  # fmt: skip

    a = bare("Sample size  is small", "Only 8 runs.", "minor", "Clarity")
    b = bare("sample size is small!", "only 8 runs", "major", "Evidence")
    c = bare("Sample size is small", "A different issue.", "minor", "Clarity")
    kept = merge_in_code([a, b, c])
    assert len(kept) == 2
    assert b in kept and a not in kept and b.corroborated_by == ["Clarity"]


async def test_the_merge_comes_before_the_repair_call(doc):
    def respond(i, p):
        if kind(i, p) == "repair":
            return '1: quote: "Jane Doe checked every entry"'
        return block(title="Same", issue="Same issue", quote="not in the text")

    result, _ = await run(respond, doc)
    assert len(result.findings) == 1 and result.metrics.quotes_unanchored == 1


async def test_a_gap_round_that_adds_only_unquoted_findings_added_nothing(doc):
    rounds = []

    def respond(i, p):
        k = kind(i, p)
        if k == "gap":
            rounds.append(1)
            return block(title=f"G{len(rounds)}", issue=f"i{len(rounds)}", quote="not in the text")
        return "1: HOLDS" if k == "refute" else "NONE"

    _, stub = await run(respond, doc, depth="deep", max_gap_rounds=3)
    assert [kind(*c) for c in stub.calls].count("gap") == 1


async def test_a_cut_repair_call_drops_its_findings_and_degrades_the_result(doc):
    box = {}

    def respond(i, p):
        if kind(i, p) == "repair":
            box["stub"].finish_reason = "length"
            return "1: quote"
        return block(title="Lost", quote="not in the text")

    stub = TextStub(respond)
    box["stub"] = stub
    result = await review_text(doc, model=stub.model, criteria=CRITERIA, depth="quick")
    assert result.findings == [] and result.metrics.quotes_dropped == 1
    assert result.degraded and "repair" in result.degraded_reason


async def test_a_cut_refute_call_keeps_the_finding_and_degrades_the_result(doc):
    box = {}

    def respond(i, p):
        k = kind(i, p)
        if k == "refute":
            box["stub"].finish_reason = "length"
            return "1: REFUTED"
        return block(title="Keep", quote="steady rate") if k != "gap" else "NONE"

    stub = TextStub(respond)
    box["stub"] = stub
    result = await review_text(doc, model=stub.model, criteria=CRITERIA, depth="deep")
    assert [f.title for f in result.findings] == ["Keep"]
    assert result.degraded and "refute" in result.degraded_reason
