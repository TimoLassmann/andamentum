"""The code checks of the revise gate, and the sources they read."""

from __future__ import annotations

import andamentum.whetstone as whetstone
from andamentum.whetstone import (
    Check,
    Source,
    placeholders,
    sources_block,
    unmatched_numbers,
    unsupported_intervals,
)
from andamentum.whetstone.revise.checks import CHECKS


def _src(text: str, name: str = "results/yield.csv") -> list[Source]:
    return [Source(name=name, text=text)]


# ── sources ──────────────────────────────────────────────────────────────


def test_a_source_is_shown_whole_under_its_name():
    block = sources_block(
        [
            Source("brief.md", "# Apollo\n\nDoes SaltLog predict yield?\n"),
            Source("results/yield.csv", "site,rr\nnorth,2.6312\n"),
        ]
    )
    assert block == (
        '<source name="brief.md">\n# Apollo\n\nDoes SaltLog predict yield?\n</source>'
        "\n\n"
        '<source name="results/yield.csv">\nsite,rr\nnorth,2.6312\n</source>'
    )


def test_no_sources_give_an_empty_block():
    assert sources_block([]) == ""


def test_the_public_names_are_exported():
    for name in (
        "Source",
        "sources_block",
        "Check",
        "unmatched_numbers",
        "unsupported_intervals",
        "placeholders",
    ):
        assert name in whetstone.__all__ and hasattr(whetstone, name)


# ── the number check ─────────────────────────────────────────────────────


def test_numbers_match_after_rounding_percent_and_scientific_forms():
    inputs = "rr 2.6312, share 0.143, p 1.2e-05, genes 20097"
    draft = (
        "The ratio was 2.63 and 14.3% of sites; P = 1.2 × 10^-5 over 20,097 genes. "
        "Phase 2 began in 2024. A new value of 3.57 appears."
    )
    assert unmatched_numbers(draft, _src(inputs)) == ["3.57"]


def test_small_integers_and_years_are_not_checked():
    assert unmatched_numbers("In 2019 we ran 3 phases.", []) == []


def test_csv_cells_are_separate_numbers():
    row = "phase,x_yes,n_yes,p\n1,783,1031,5.920611344606371e-08\n"
    draft = "In all, 783 of 1,031 pairs advanced (P = 5.9 × 10⁻⁸)."
    assert unmatched_numbers(draft, _src(row)) == []


def test_forms_scales_and_rounding_are_forgiven():
    inputs = 'share,"count"\n0.2449,"2236441"\nrate 14%\np 1e-300\nrr 2.625\n'
    draft = (
        "24.5% of 2.24 million pairs; a rate of 0.14; P < 10^-300; "
        "RR 2.63 or 2.62 or 2.6."
    )
    assert unmatched_numbers(draft, _src(inputs)) == []


def test_labels_are_not_checked_and_new_values_are_reported():
    draft = "Table 12 and Figure 31 in Section 4.2 (version 11) show 3.57 and 412."
    assert unmatched_numbers(draft, _src("rr 2.63")) == ["3.57", "412"]


def test_a_number_is_looked_for_in_every_source():
    sources = [Source("brief.md", "14 rivers"), Source("results/a.csv", "rr\n2.63\n")]
    assert unmatched_numbers("We saw 2.63 in 14 rivers and 77 lakes.", sources) == [
        "77"
    ]


# ── the interval check ───────────────────────────────────────────────────

TABLE = "site,rr,low,high\nnorth,2.6312,2.1049,3.2051\nsouth,0.143,0.101,0.189\n"


def test_an_interval_on_one_row_is_supported():
    assert unsupported_intervals("The ratio was 2.63 (2.10-3.21).", _src(TABLE)) == []


def test_values_spread_over_two_rows_do_not_support_an_interval():
    # 2.63 and 2.10 are on the north row, 0.189 on the south row.
    text = "The ratio was 2.63 (2.10-0.189)."
    assert unsupported_intervals(text, _src(TABLE)) == ["2.63 (2.10-0.189)"]
    assert unmatched_numbers(text, _src(TABLE)) == []  # each value alone is known


def test_a_changed_bound_is_reported_as_written():
    text = "The ratio was 2.63 (95% CI 2.10, 3.90) in the north."
    assert unsupported_intervals(text, _src(TABLE)) == ["2.63 (95% CI 2.10, 3.90)"]


def test_bounds_match_after_rounding_to_the_places_shown():
    assert unsupported_intervals("RR 2.6 (2.1 to 3.2)", _src(TABLE)) == []
    assert unsupported_intervals("RR 2.6 (2.1 to 3.3)", _src(TABLE)) == [
        "2.6 (2.1 to 3.3)"
    ]


def test_every_form_and_dash_is_read():
    forms = [
        "2.63 (2.10-3.21)",
        "2.63 (2.10–3.21)",
        "2.63 (2.10—3.21)",
        "2.63 (2.10−3.21)",
        "2.63 (2.10 to 3.21)",
        "2.63 (95% CI 2.10, 3.21)",
        "2.63 (95% CI: 2.10–3.21)",
        "2.63 (95% CI, 2.10 to 3.21; P < 0.001)",
        "2.63 (CrI 2.10; 3.21)",
        "2.63 [2.10, 3.21]",
        "2.63 [2.10–3.21]",
    ]
    for form in forms:
        assert unsupported_intervals(f"RR {form}.", _src(TABLE)) == [], form
        broken = form.replace("3.21", "3.91")
        found = unsupported_intervals(f"RR {broken}.", _src(TABLE))
        assert len(found) == 1 and found[0].startswith("2.63"), form


def test_a_percent_interval_matches_a_row_of_proportions():
    text = "In the south 14.3% (10.1%–18.9%) of sites were dry."
    assert unsupported_intervals(text, _src(TABLE)) == []
    assert unsupported_intervals(text.replace("18.9", "28.9"), _src(TABLE)) == [
        "14.3% (10.1%–28.9%)"
    ]


def test_negative_bounds_are_read():
    row = "| drift | 0.12 | -0.05 | 0.30 |"
    assert unsupported_intervals("Drift was 0.12 (-0.05 to 0.30).", _src(row)) == []
    assert unsupported_intervals("Drift was 0.12 (−0.05–0.30).", _src(row)) == []


def test_a_markdown_table_row_and_a_notes_line_are_each_one_line():
    notes = "Jane Doe: the north ratio is 2.63, with bounds 2.10 and 3.21.\n"
    assert unsupported_intervals("RR 2.63 (2.10-3.21)", _src(notes, "notes.md")) == []
    spread = "the north ratio is 2.63\nwith bounds 2.10 and 3.21\n"
    assert len(unsupported_intervals("RR 2.63 (2.10-3.21)", _src(spread))) == 1


def test_an_interval_needs_one_source_not_two():
    sources = [Source("a.csv", "rr\n2.63\n"), Source("b.csv", "low,high\n2.10,3.21\n")]
    assert len(unsupported_intervals("RR 2.63 (2.10-3.21)", sources)) == 1


def test_with_no_sources_every_interval_is_unsupported():
    assert unsupported_intervals("RR 2.63 (2.10-3.21)", []) == ["2.63 (2.10-3.21)"]


def test_what_is_not_an_interval_is_left_alone():
    text = (
        "Accuracy was 0.91 [3, 4]. See Table 2 (3-5). Of 12 (3, 4) pairs, "
        "SaltLog (2021) kept 40 (see Figure 2)."
    )
    assert unsupported_intervals(text, []) == []


def test_a_bracketed_integer_interval_around_its_value_is_read():
    assert unsupported_intervals("Median age 45 [30, 60].", []) == ["45 [30, 60]"]


# ── the placeholder check ────────────────────────────────────────────────


def test_placeholders_closed_or_not_are_found_as_written():
    text = (
        "Yield rose [CITE: a review of SaltLog] in Apollo [TO FILL: sample size].\n"
        "Later work [CITE] and [TO FILL] confirm it.\n"
        "An open marker [TO FILL: the year\n"
        "is cut at the line end.\n"
    )
    assert placeholders(text) == [
        "[CITE: a review of SaltLog]",
        "[TO FILL: sample size]",
        "[CITE]",
        "[TO FILL]",
        "[TO FILL: the year",
    ]


def test_a_marker_wrapped_over_two_lines_is_one_placeholder():
    text = "measured with [TO FILL: the\ninstrument] and [CITE: a\nreview]."
    assert placeholders(text) == ["[TO FILL: the\ninstrument]", "[CITE: a\nreview]"]


def test_an_open_marker_does_not_swallow_the_next_one_or_the_next_paragraph():
    text = (
        "Open [TO FILL: the year and [CITE: a review].\n\nOpen [CITE: this\n\nNext [1]."
    )
    assert placeholders(text) == [
        "[TO FILL: the year and ",
        "[CITE: a review]",
        "[CITE: this",
    ]


def test_windows_line_ends_bound_a_marker_like_plain_ones():
    text = "Open [CITE: this\r\n\r\nNext 1] and [TO FILL: the\r\nyear] and [CITE\r\n"
    assert placeholders(text) == ["[CITE: this", "[TO FILL: the\r\nyear]", "[CITE"]


def test_other_brackets_are_not_placeholders():
    text = "See [1], [CITED work](https://example.org), [to do] and [[f3]]."
    assert placeholders(text) == []


# ── the one shape ────────────────────────────────────────────────────────


def test_every_built_in_check_has_the_one_shape():
    assert [c.name for c in CHECKS] == ["numbers", "intervals", "placeholders"]
    text = "RR 2.63 (2.10-3.91) and 77 lakes [CITE]."
    counts = {c.name: len(c.find(text, _src(TABLE))) for c in CHECKS}
    assert counts == {"numbers": 2, "intervals": 1, "placeholders": 1}


def test_a_caller_adds_a_check_of_its_own():
    shouting = Check(
        "shouting", lambda text, sources: [w for w in text.split() if w.isupper()]
    )
    assert shouting.find("Apollo is VERY good", []) == ["VERY"]
