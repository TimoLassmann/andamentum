"""The line format: parser rules 1 to 10 of the design, one by one."""

import pytest

from andamentum.whetstone.errors import ReviewOutputError
from andamentum.whetstone.review.lines import (
    format_findings,
    parse_findings,
    parse_numbered,
    quote_answer,
)
from andamentum.whetstone.schemas import Finding, Quote

BLOCK = """\
FINDING
severity: major
criterion: Evidence
title: Coverage figure does not match the table
quote: "coverage rose to 94.1% in the second run"
source: results/coverage.csv | "run2,0.914"
issue: The text says 94.1%. The table says 91.4%.
fix: Change 94.1% to 91.4%.
END
"""


def test_a_full_block():
    (d,) = parse_findings(BLOCK).drafts
    assert d.severity == "major" and d.criterion == "Evidence"
    assert d.quotes == ["coverage rose to 94.1% in the second run"]
    assert d.source_quotes == [("results/coverage.csv", "run2,0.914")]
    assert d.fix == "Change 94.1% to 91.4%."


def test_markdown_decoration_and_case_are_stripped():
    text = "**FINDING**\n- **Severity:** Moderate\n> `Title`: T\n* ISSUE: bad\nEND"
    (d,) = parse_findings(text).drafts
    assert (d.severity, d.title, d.issue) == ("moderate", "T", "bad")


def test_block_ends_at_end_next_finding_or_end_of_text():
    text = "FINDING 1\nseverity: minor\ntitle: a\nEND\nFINDING 2:\nseverity: minor\ntitle: b\nFINDING\nseverity: minor\ntitle: c"
    assert [d.title for d in parse_findings(text).drafts] == ["a", "b", "c"]


def test_a_line_with_no_known_key_continues_the_field():
    text = "FINDING\nseverity: minor\nissue: first part\nsecond part\nEND"
    assert parse_findings(text).drafts[0].issue == "first part second part"


def test_preamble_and_code_fences_are_ignored():
    text = "Here is my review.\n```text\n" + BLOCK + "```\n"
    assert len(parse_findings(text).drafts) == 1


def test_curly_quotes_and_a_source_without_a_bar():
    text = 'FINDING\nseverity: minor\ntitle: t\nquote: “the words”\nsource: "other words"\nEND'
    (d,) = parse_findings(text).drafts
    assert d.quotes == ["the words", "other words"] and d.source_quotes == []


def test_unknown_severity_or_no_issue_and_title_is_invalid_and_kept_in_the_log():
    text = "FINDING\nseverity: huge\ntitle: x\nEND\nFINDING\nseverity: minor\nEND"
    parsed = parse_findings(text)
    assert parsed.drafts == [] and len(parsed.invalid) == 2


def test_a_block_with_no_quote_is_kept():
    (d,) = parse_findings("FINDING\nseverity: minor\nissue: x\nEND").drafts
    assert d.quotes == [] and d.source_quotes == []


def test_missing_title_comes_from_the_issue_and_missing_fix_is_empty():
    (d,) = parse_findings(
        "FINDING\nseverity: minor\nissue: " + "w" * 120 + "\nEND"
    ).drafts
    assert d.title == "w" * 80 and d.fix == ""


def test_the_default_criterion_is_used_when_the_block_names_none():
    (d,) = parse_findings(
        "FINDING\nseverity: minor\nissue: x\nEND", criterion="Story"
    ).drafts
    assert d.criterion == "Story"


def test_none_alone_is_no_findings_and_nothing_at_all_raises():
    assert parse_findings("NONE").drafts == []
    assert parse_findings("**None**").drafts == []
    with pytest.raises(ReviewOutputError):
        parse_findings("I could not find anything wrong.")


def test_format_findings_round_trips():
    f = Finding(
        title="T", severity="major", confidence="medium", rationale="R", fix="F",
        category="Evidence", quotes=[Quote(section_id="s1", char_start=0, char_end=3, text="abc"),
        Quote(section_id="", char_start=0, char_end=3, text="xyz", source="a.csv")],
    )  # fmt: skip
    (d,) = parse_findings(format_findings([f], numbered=True)).drafts
    assert (d.title, d.issue, d.fix, d.criterion) == ("T", "R", "F", "Evidence")
    assert d.quotes == ["abc"] and d.source_quotes == [("a.csv", "xyz")]


def test_numbered_lines_ignore_the_rest():
    said = parse_numbered(
        'Sure:\n3: quote: "a b"\n- 5: DROP\nnot a line\n3: source: n | "c"'
    )
    assert said == {3: ['quote: "a b"', 'source: n | "c"'], 5: ["DROP"]}
    assert quote_answer('quote: "a b"') == ("", "a b")
    assert quote_answer('source: n | "c"') == ("n", "c")
    assert quote_answer("DROP") is None


def test_numbered_lines_accept_bold_numbers():
    assert parse_numbered('**4**: source: n | "c"\n**5:** DROP') == {
        4: ['source: n | "c"'],
        5: ["DROP"],
    }


def test_extra_keys_are_read_only_when_the_caller_names_them():
    block = (
        "FINDING\nseverity: minor\nmissing: a sample size\n"
        "terms: n = | participants\nissue: Not stated.\nEND\n"
    )
    (d,) = parse_findings(block, extra_keys=("missing", "terms")).drafts
    assert d.extra == {"missing": "a sample size", "terms": "n = | participants"}
    assert d.quotes == []
    # Without the keys the review's own format is read, and nothing extra comes back.
    (plain,) = parse_findings(block).drafts
    assert plain.extra == {}
