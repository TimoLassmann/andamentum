"""The quote check: every finding quotes the document or a source, and code looks the words up.

A found quote becomes a ``Quote`` with offsets; a finding with no found quote is
kept as unanchored until the one repair call, and dropped (counted, logged) if
that does not anchor it either. The model never writes a section id or an offset.
"""

from __future__ import annotations

import re

from ...core.agents import TextCutError
from ...core.text_match import find_span
from ..schemas import Finding, Quote
from .context import ReviewInput
from .lines import Draft, parse_numbered, quote_answer
from .prompts import REPAIR_INSTRUCTIONS, repair_prompt

_SEVERITY_RANK = {"major": 3, "moderate": 2, "minor": 1}


def _section_of(ctx: ReviewInput, offset: int) -> str:
    for s in ctx.document.sections:
        if s.start <= offset < s.end:
            return s.id
    return "?"


def find_quote(
    ctx: ReviewInput, words: str, *, piece: int, source: str = ""
) -> Quote | None:
    """Look *words* up in the piece (``source == ""``) or in a source by name.

    An unknown name is tried against every source; a hit sets the name.
    """
    if not words:
        return None
    if not source:
        p = ctx.pieces[piece]
        m = find_span(words, p.text)
        if m is None:
            return None
        start = p.start + m.start
        return Quote(
            section_id=_section_of(ctx, start), char_start=start,
            char_end=p.start + m.end, text=words,
        )  # fmt: skip
    named = [s for s in ctx.sources if s.name == source] or ctx.sources
    for s in named:
        m = find_span(words, s.text)
        if m is not None:
            return Quote(
                section_id="",
                char_start=m.start,
                char_end=m.end,
                text=words,
                source=s.name,
            )
    return None


def anchor(ctx: ReviewInput, drafts: list[Draft], *, piece: int) -> list[Finding]:
    """The findings of *drafts*; each holds the quotes that were found, maybe none."""
    findings = []
    for d in drafts:
        quotes = [find_quote(ctx, w, piece=piece) for w in d.quotes]
        quotes += [
            find_quote(ctx, w, piece=piece, source=n) for n, w in d.source_quotes
        ]
        finding = Finding(
            title=d.title, severity=d.severity,  # type: ignore[arg-type]
            confidence="medium", rationale=d.issue, fix=d.fix,
            quotes=[q for q in quotes if q], source="investigate", category=d.criterion,
        )  # fmt: skip
        finding.sections_involved = sorted(
            {q.section_id for q in finding.quotes if q.section_id}
        )
        ctx.piece_of[finding.id] = piece
        findings.append(finding)
    return findings


def has_quote(finding: Finding) -> bool:
    return any(q.char_start < q.char_end for q in finding.quotes)


async def repair(ctx: ReviewInput, findings: list[Finding]) -> list[Finding]:
    """One repair call per piece holding unanchored findings; drop what still fails."""
    lost = [f for f in findings if not has_quote(f)]
    ctx.unanchored = len(lost)
    for piece in sorted({ctx.piece_of.get(f.id, 0) for f in lost}):
        group = [f for f in lost if ctx.piece_of.get(f.id, 0) == piece]
        try:
            answer = await ctx.ask(
                repair_prompt(ctx, piece, group), instructions=REPAIR_INSTRUCTIONS
            )
        except TextCutError as exc:
            if "repair" not in ctx.failed_steps:
                ctx.failed_steps.append("repair")
            ctx.note(f"repair call cut, its findings dropped: {exc}")
            continue
        said = parse_numbered(answer)
        for number, f in enumerate(group, 1):
            for line in said.get(number, []):
                parsed = quote_answer(line)
                q = (
                    find_quote(ctx, parsed[1], piece=piece, source=parsed[0])
                    if parsed
                    else None
                )
                if q:
                    f.quotes.append(q)
            if has_quote(f):
                ctx.repaired += 1
                f.sections_involved = sorted(
                    {q.section_id for q in f.quotes if q.section_id}
                )
    kept = [f for f in findings if has_quote(f)]
    for f in findings:
        if not has_quote(f):
            ctx.dropped += 1
            ctx.note(f"dropped, no quote found: [{f.severity}] {f.title}")
    return kept


def _span_overlap(a: Quote, b: Quote) -> bool:
    if a.source != b.source:
        return False
    shared = min(a.char_end, b.char_end) - max(a.char_start, b.char_start)
    return shared > 0 and shared * 2 > min(
        a.char_end - a.char_start, b.char_end - b.char_start
    )


def _same_words(f: Finding) -> tuple[str, str]:
    """Title and issue, lower case, punctuation and spacing aside; the criterion is not in it."""

    def norm(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.lower()))

    return norm(f.title), norm(f.rationale)


def merge_in_code(findings: list[Finding]) -> list[Finding]:
    """Merge duplicate findings; keep the more severe.

    Duplicates are findings whose quotes overlap by more than half, and findings
    with no found quote that give the same title and issue. The other finding's
    criterion goes into ``corroborated_by``.
    """
    kept: list[Finding] = []
    for f in sorted(findings, key=lambda x: -_SEVERITY_RANK[x.severity]):
        twin = next(
            (
                k
                for k in kept
                if any(_span_overlap(a, b) for a in k.quotes for b in f.quotes)
                or (
                    not has_quote(k)
                    and not has_quote(f)
                    and _same_words(k) == _same_words(f)
                )
            ),
            None,
        )
        if twin is None:
            kept.append(f)
        elif (
            f.category
            and f.category != twin.category
            and f.category not in twin.corroborated_by
        ):
            twin.corroborated_by.append(f.category)
    order = {f.id: i for i, f in enumerate(findings)}
    return sorted(kept, key=lambda x: order[x.id])
