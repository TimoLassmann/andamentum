"""Tests for the absence rule (pure, deterministic, no model).

An absence finding is verified by FAILING to find any search term in the
document. The conservative rule that a single hit refutes it is what makes an
absence claim trustworthy rather than a free assertion, so it is asserted
explicitly below. Presence findings are not this module's business: the run's
quote check (``review.quotes``) finds their words or drops them.
"""

from __future__ import annotations

from andamentum.whetstone.pipeline.checklist.probes import ProbeFinding
from andamentum.whetstone.pipeline.checklist.verify import verify_absences
from andamentum.whetstone.schemas import Quote

_TEXT = (
    "# Intro\n\nWe used a threshold of 0.5 throughout.\n\n"
    "# Methods\n\nThe cohort had 40 participants.\n"
)


def _presence(*, probe_id: str = "term_drift") -> ProbeFinding:
    return ProbeFinding(
        probe_id=probe_id,
        issue="an issue",
        quotes=(Quote(section_id="s1", char_start=0, char_end=7, text="# Intro"),),
    )


def _absence(*terms: str, probe_id: str = "missing_to_act") -> ProbeFinding:
    return ProbeFinding(
        probe_id=probe_id,
        issue="an issue",
        missing_item="statistical analysis plan",
        search_terms=terms,
    )


def test_absence_finding_survives_when_no_search_term_is_present() -> None:
    kept, dropped = verify_absences([_absence("ANOVA", "regression model")], text=_TEXT)

    assert len(kept) == 1
    assert dropped == {}


def test_absence_finding_is_dropped_when_one_of_several_terms_is_present() -> None:
    """ANY term hitting refutes the finding — this is the conservative rule.

    Requiring every term to be absent would keep findings whose subject is
    demonstrably in the document and merely worded differently from one of the
    probe's guesses. "You never state your sample size", stamped next to the
    paragraph that states it, is the single most damaging thing this mode can
    emit: a dropped true finding is invisible, a surviving false one is not.
    So one hit out of several is enough to drop.
    """
    kept, dropped = verify_absences(
        [_absence("ANOVA", "40 participants", "regression model")], text=_TEXT
    )

    assert kept == []
    assert dropped == {"missing_to_act": 1}


def test_a_term_is_found_through_case_and_markdown() -> None:
    kept, _ = verify_absences([_absence("THE COHORT HAD 40")], text=_TEXT)
    assert kept == []


def test_absence_finding_with_only_blank_terms_is_dropped() -> None:
    """Nothing to check it against — an unverifiable absence is a guess."""
    kept, dropped = verify_absences([_absence("", "   ")], text=_TEXT)

    assert kept == []
    assert dropped == {"missing_to_act": 1}


def test_a_blank_term_does_not_refute_a_finding() -> None:
    """An empty needle matches everywhere; it must be skipped, not searched."""
    kept, _ = verify_absences([_absence("", "ANOVA")], text=_TEXT)
    assert len(kept) == 1


def test_presence_findings_pass_through_and_mixed_order_is_kept() -> None:
    findings = [
        _presence(probe_id="keep_presence"),
        _absence("ANOVA", probe_id="keep_absence"),
        _absence("40 participants", probe_id="drop_absence"),
    ]
    kept, dropped = verify_absences(findings, text=_TEXT)

    assert [f.probe_id for f in kept] == ["keep_presence", "keep_absence"]
    # A probe that lost nothing is absent rather than present with a 0, so a
    # caller cannot mistake "kept everything" for "reported nothing".
    assert dropped == {"drop_absence": 1}


def test_verification_does_not_mutate_the_findings_it_was_given() -> None:
    findings = [_absence("ANOVA"), _absence("40 participants")]
    verify_absences(findings, text=_TEXT)

    assert len(findings) == 2
