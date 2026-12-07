"""The absence rule — deterministic, no model, no I/O but logging.

A probe can report a defect in two directions (see :mod:`.probes`), and only
one of them has an anchor to check. A ``presence`` finding quotes the document
and the run's quote check (the reviewer's, with its one repair call) finds the
words or drops the finding. This module is the other direction.

``absence``
    The defect is that something is *missing*. There is nothing to anchor, so
    the finding instead ships the search terms that would appear if the item
    were present. Verified by FAILING to find any of them in the document — a
    hit means the thing is right there and the finding is refuted. An absence
    has no location in the document, and inventing one to satisfy the renderer
    would be a lie about where to look.

Both shapes are checkable against the text, in opposite directions, which is
what makes an absence claim trustworthy at all rather than an unfalsifiable
assertion the model gets to make for free.

**Why ANY term refutes, not ALL of them.** Requiring every term to be absent
before dropping would keep findings whose subject is demonstrably present and
merely phrased differently from one of the probe's guesses. That trade is
deliberately lopsided: checklist output lands in the author's Word file as a
tracked comment, and "you never state your sample size" next to a paragraph
stating the sample size is the single most damaging thing this mode can emit —
it costs the author time, and it costs the whole run its credibility. A
dropped true finding is invisible; a surviving false one is not. So the rule
is the conservative one: one hit and the finding goes.

The corollary is that a probe's ``search_terms`` should be the terms that
would appear if the item were present, NOT synonyms for the defect. Terms that
over-match simply make the probe quiet, which is the safe failure.

The terms are searched in the document only, never in a source: a number the
sources give and the draft never states is still missing from the draft.
"""

from __future__ import annotations

import logging
from collections import Counter

from andamentum.core.text_match import find_span

from .probes import ProbeFinding

logger = logging.getLogger("andamentum.whetstone.pipeline")


def _refuting_term(finding: ProbeFinding, *, text: str) -> str | None:
    """The first search term present in *text*, or ``None`` if none are.

    Blank terms are skipped rather than searched: an empty needle matches
    everywhere, so leaving one in would silently refute every absence finding
    the probe produced. :class:`ProbeFinding` only guarantees the tuple is
    non-empty, not that its members are, so the guard belongs here.
    """
    for term in finding.search_terms:
        needle = term.strip()
        if not needle:
            logger.warning(
                "[verify_absences] %s: blank search term ignored "
                "(missing_item=%r) — an empty term matches everything and "
                "would refute the finding spuriously",
                finding.probe_id,
                finding.missing_item[:60],
            )
            continue
        if find_span(needle, text, fuzzy="off") is not None:
            return needle
    return None


def verify_absences(
    findings: list[ProbeFinding], *, text: str
) -> tuple[list[ProbeFinding], dict[str, int]]:
    """Drop every absence finding whose search terms turn up in *text*.

    Returns ``(kept, dropped_per_probe)``: the survivors, plus how many
    findings each probe lost here, keyed by probe id (a probe that lost none is
    absent from the mapping). The losses travel onward because the coverage
    table cannot tell the truth without them — a probe whose findings were ALL
    discarded would otherwise render as ``0``, the cell that means "this defect
    was looked for and is not there".

    Presence findings pass through unchanged. Nothing the caller passed in is
    mutated, and the order is kept.
    """
    kept: list[ProbeFinding] = []
    dropped: Counter[str] = Counter()
    for finding in findings:
        if finding.shape == "presence":
            kept.append(finding)
            continue
        if not any(term.strip() for term in finding.search_terms):
            # Every term was blank: the claim is unfalsifiable, and an
            # unverifiable absence is indistinguishable from a guess.
            logger.warning(
                "[verify_absences] %s: dropped absence finding with no usable "
                "search terms (missing_item=%r)",
                finding.probe_id,
                finding.missing_item[:60],
            )
            dropped[finding.probe_id] += 1
            continue
        refuted_by = _refuting_term(finding, text=text)
        if refuted_by is not None:
            logger.info(
                "[verify_absences] %s: dropped (refuted, %r is in the document): %r",
                finding.probe_id,
                refuted_by,
                finding.missing_item[:60],
            )
            dropped[finding.probe_id] += 1
            continue
        kept.append(finding)
    absences = sum(f.shape == "absence" for f in findings)
    logger.info(
        "[verify_absences] absence %d kept / %d dropped",
        absences - sum(dropped.values()),
        sum(dropped.values()),
    )
    return kept, dict(dropped)
