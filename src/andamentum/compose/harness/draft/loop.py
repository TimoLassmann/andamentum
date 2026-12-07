"""What the Word draft hands the one revise loop, and what it takes back.

The drafted section bodies are joined under their headings into one markdown
text (``compose.improve.join_sections``); ``whetstone.revise_document`` reviews
it, rewrites it and gates each rewrite; the kept text is split back into the
sections. This module holds the parts that are pure: the two counters a revision
may not raise, the findings the loop's review is given from the harness check
and from typed citations, and the records the report keeps. Nothing here calls
a model.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from andamentum.compose.render import MARKER_RE
from andamentum.whetstone import Check, Finding, RevisionResult
from andamentum.whetstone import Source as TextSource

from ..check import CheckReport
from ..kernel.csl import typed_citations
from .assemble import SectionDraft

BLOCKING = ("major", "moderate")


class RoundNote(BaseModel):
    """One round of the loop: what its review found and what the gate decided."""

    round: int
    findings: int
    blocking: int
    gate: str = ""
    """The gate's reason (``kept``, ``numbers``, ``extra``, ``judge``, ...); empty
    when the round made no revision."""
    gate_detail: str = ""
    kept: bool = False


def typed_citations_check() -> Check:
    """Counts citation-shaped text the drafter typed ("Smith (2020)", "[3]").

    A work is cited only through a ``[[fN]]`` marker on a verified work, so a
    revision may never add one.
    """

    def find(text: str, _sources: Sequence[TextSource]) -> list[str]:
        return [text[a:b] for a, b in typed_citations(text)]

    return Check("typed_citations", find)


def lost_markers_check(first_text: str) -> Check:
    """Counts ``[[fN]]`` markers of the text the loop started from that are gone.

    A marker is what binds a sentence to its fact, and so its numbers to a file;
    a revision that drops one would unbind them.
    """
    first = set(MARKER_RE.findall(first_text))

    def find(text: str, _sources: Sequence[TextSource]) -> list[str]:
        kept = set(MARKER_RE.findall(text))
        return [f"[[{m}]]" for m in sorted(first - kept)]

    return Check("lost_markers", find)


def check_findings(report: CheckReport, owner: dict[str, str]) -> list[Finding]:
    """The harness check's errors inside drafted paragraphs, as findings."""
    return [
        Finding(
            title=d.check.replace("_", " "),
            severity="major",
            confidence="high",
            rationale=d.message + (f" ({d.evidence[0]})" if d.evidence else ""),
            source="deterministic",
            category=d.check,
        )
        for d in report.diagnostics
        if d.severity == "error" and owner.get(d.paragraph_id or "") is not None
    ]


def typed_findings(sections: Sequence[SectionDraft]) -> list[Finding]:
    """One finding per typed citation in the sections' analysis."""
    return [
        Finding(
            title="typed citation",
            severity="major",
            confidence="high",
            rationale=(
                f"{section.title}: the text types the citation {typed.text!r}; works "
                "are cited only with a [[fN]] marker on a fact, never written out. "
                "Remove the typed citation and keep the claim only if a fact supports it"
            ),
            source="deterministic",
            category="typed_citations",
        )
        for section in sections
        for typed in section.analysis.typed
    ]


def round_notes(result: RevisionResult) -> list[RoundNote]:
    """The loop's rounds as the report keeps them."""
    return [
        RoundNote(
            round=r.round,
            findings=len(r.review.findings),
            blocking=sum(1 for f in r.review.findings if f.severity in BLOCKING),
            gate=r.gate.reason if r.gate is not None else "",
            gate_detail=r.gate.detail if r.gate is not None else "",
            kept=r.gate.kept if r.gate is not None else False,
        )
        for r in result.rounds
    ]
