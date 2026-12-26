"""What each stop condition adds to a round, and when it holds.

A condition is one of four checks (``RevisionSpec.check``). Each one does two
things, and only these:

* it may add **findings** to the round's review (the reference check's problems,
  the figure check's mismatches) or **one criterion** (the caller's own words);
* it decides, from the round's review and those findings, whether it **holds**.

``structure``  holds when no finding of the review (or of the caller's extra
               findings) is major or moderate.
``judged``     the caller's text becomes one criterion of the review; it holds when
               no major or moderate finding is under that criterion.
``citations``  the reference check's problems are findings; it holds when the check
               reports none.
``figures``    the figure check's mismatches are findings; it holds when every named
               figure matches its caption and the text.

``citations`` and ``figures`` can be unresolvable: there is no reference list to
check against, or a named figure is not in the text. The loop then stops before
it revises anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..pipeline.criteria import Criterion
from ..reviewed_document import ReviewedDocument
from ..schemas import Finding, ReviewResult
from .figures import check_figure_text_match, unmentioned_figures
from .references import check_references_clean
from .spec import RevisionSpec
from .structure import structure_clean

if TYPE_CHECKING:
    from andamentum.core.decisions import DecisionModel

CONDITION_CRITERION = "Condition"
"""The name of the criterion that carries a ``judged`` condition."""


@dataclass(frozen=True)
class Reading:
    """What a check found in one text."""

    findings: list[Finding] = field(default_factory=list)
    satisfied: bool | None = None
    """For ``citations`` and ``figures``: the check's own answer. ``None`` for the rest."""
    reason: str = ""
    unresolvable: str | None = None


def extra_criteria(spec: RevisionSpec) -> list[Criterion]:
    """The criterion the condition adds to the review, if it adds one."""
    if spec.check != "judged":
        return []
    return [
        Criterion(
            name=CONDITION_CRITERION,
            questions=[
                f"Does the document meet this condition: {spec.text.strip()} "
                "Write a finding for each place where it does not; if it is met, "
                "write none."
            ],
        )
    ]


async def read_condition(
    spec: RevisionSpec,
    text: str,
    *,
    model: str,
    opened: ReviewedDocument,
    opened_text: str,
    decision_model: DecisionModel | None,
) -> Reading:
    """The findings and answer of the condition's check for *text*.

    *opened* is the document the run started from, and *opened_text* the text of
    it as the loop reads it: while the text is that one, the check reads the
    file itself, which carries the formatting evidence of a Word file
    (superscript runs, reference-manager fields) that a text does not.
    """
    if spec.check == "citations":
        if text == opened_text:
            document, own = opened, False
        else:
            document, own = ReviewedDocument.from_markdown(text), True
        try:
            report = await check_references_clean(
                document, model=model, decision_model=decision_model
            )
        finally:
            if own:
                document.cleanup()
        return Reading(
            findings=report.findings,
            satisfied=report.satisfied,
            reason=report.reason,
            unresolvable=report.unresolvable,
        )
    if spec.check == "figures":
        missing = unmentioned_figures(text, spec.figures)
        if missing:
            return Reading(
                unresolvable=(
                    f"{', '.join(missing)} never appear in the text (no "
                    '"Figure N" / "Fig. N" match), so there is nothing to '
                    "check them against."
                )
            )
        assert spec.figure_model is not None  # RevisionSpec guarantees it
        report = await check_figure_text_match(
            text, spec.figures, model=spec.figure_model
        )
        findings: list[Finding] = []
        for check in report.checks:
            if check.matched is None:
                why = check.error
            elif not check.matched.matches_description:
                why = "; ".join(check.matched.discrepancies) or "does not match"
            else:
                continue
            findings.append(
                Finding(
                    title=f"{check.label} does not match its caption and the text",
                    severity="major",
                    confidence="medium",
                    rationale=why,
                    fix="Change the caption or the text that names the figure so they agree.",
                    category="Figures",
                    source="investigate",
                )
            )
        return Reading(
            findings=findings,
            satisfied=report.satisfied,
            reason="; ".join(f.rationale for f in findings),
        )
    return Reading()


def holds(
    spec: RevisionSpec, review: ReviewResult, reading: Reading
) -> tuple[bool, str]:
    """Whether the condition holds for this round's review, and why or why not."""
    if spec.check in ("citations", "figures"):
        if reading.satisfied:
            return True, FIXED[spec.check]
        return False, reading.reason or "the check found problems"
    if spec.check == "judged":
        blocking = [
            f
            for f in review.findings
            if f.severity in ("major", "moderate")
            and f.category.strip().lower().startswith(CONDITION_CRITERION.lower())
        ]
        if not blocking:
            return True, f'no major or moderate finding against "{spec.text}"'
        return False, f"{len(blocking)} finding(s) against the condition: " + "; ".join(
            f.title for f in blocking[:5]
        )
    report = structure_clean(review)
    if report.satisfied:
        return True, "no major or moderate finding remains"
    return False, f"{report.blocking_count} major or moderate finding(s): " + "; ".join(
        report.blocking_titles
    )


FIXED = {
    "citations": "every citation points to an entry in the list, and every entry is cited",
    "figures": "every named figure matches its caption and the text",
}
