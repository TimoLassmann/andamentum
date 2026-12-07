"""Every prompt of the reviewer. Plain and general: no rule for one model or document type."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..pipeline.criteria import Criterion
from ..pipeline.prompt_blocks import brief_block
from ..schemas import Finding
from .lines import format_findings

if TYPE_CHECKING:
    from .context import ReviewInput

_FORMAT = """\
Answer with one block per finding, exactly in this form:

FINDING
severity: major | moderate | minor
criterion: the name of the criterion
title: the problem in a few words
quote: "words copied exactly from the document"
source: SOURCE NAME | "words copied exactly from that source"
issue: what is wrong and what it costs the reader
fix: one action for the author, starting with a verb
END

Rules:
- severity is major (the document is wrong or misleading), moderate (a reader is held up or misled), or minor.
- quote copies the document's own words, the shortest span that shows the problem (a sentence at most). A finding may have several quote lines. Never paraphrase inside a quote.
- source is for a finding that rests on a source file: give the source's name, a bar, and words copied exactly from it. Leave the line out when no source is involved.
- Every finding needs at least one quote or source line.
- Report only real problems you can point to. Do not praise, summarise or pad. If there is no problem, answer with the single line NONE."""

REVIEW_INSTRUCTIONS = (
    "You review a document its author wants to improve. You read all of it, and "
    "all the source files it was written from when any are given, and report "
    "the problems a careful, critical reader would find.\n\n" + _FORMAT
)

REPAIR_INSTRUCTIONS = (
    "You are given a document, perhaps source files, and findings of a review "
    "that point to no words you can find. For each finding, copy the words that "
    "show the problem, or say DROP when the document does not show it. Write "
    "one line per finding and nothing else, in this form:\n"
    '3: quote: "words copied exactly from the document"\n'
    '4: source: SOURCE NAME | "words copied exactly from that source"\n'
    "5: DROP"
)

GAP_INSTRUCTIONS = REVIEW_INSTRUCTIONS

REFUTE_INSTRUCTIONS = (
    "You are given a document, perhaps source files, and one finding of a "
    "review. Check the finding against the text. Answer with one line and "
    "nothing else, in one of these forms:\n"
    "1: HOLDS\n"
    "1: REFUTED | the reason, from the text, why the finding is wrong"
)


def _material(ctx: ReviewInput, piece: int) -> str:
    parts = [f"<document>\n{ctx.pieces[piece].text.strip()}\n</document>"]
    if ctx.sources_text:
        parts.append(ctx.sources_text)
    return "\n\n".join(parts)


_SOURCE_NOTE = (
    "The sources are what the document was written from. Check every number, "
    "claim, label and comparison in the document against them; for a mismatch, "
    "quote the document and the source."
)


def _criterion_text(c: Criterion) -> str:
    # Questions that tell the reader to call a tool belong to the old reviewer.
    questions = [q for q in c.questions if "read_section" not in q]
    return f"{c.name}\n" + "\n".join(f"- {q}" for q in questions)


def criterion_prompt(ctx: ReviewInput, piece: int, criterion: Criterion) -> str:
    note = f"\n\n{_SOURCE_NOTE}" if ctx.sources_text else ""
    return (
        f"{brief_block(ctx.brief)}{_material(ctx, piece)}\n\nReview the document against this criterion.{note}\n\n"
        f"Criterion: {_criterion_text(criterion)}\n\nWrite findings for this criterion only."
    )


def quick_prompt(ctx: ReviewInput, piece: int) -> str:
    note = f"\n\n{_SOURCE_NOTE}" if ctx.sources_text else ""
    listed = "\n\n".join(f"Criterion: {_criterion_text(c)}" for c in ctx.criteria)
    return (
        f"{brief_block(ctx.brief)}{_material(ctx, piece)}\n\nReview the document against each of these criteria.{note}\n\n"
        f"{listed}\n\nEvery finding names its criterion on the criterion line."
    )


def gap_prompt(ctx: ReviewInput, piece: int, found: list[Finding]) -> str:
    names = ", ".join(c.name for c in ctx.criteria)
    return (
        f"{brief_block(ctx.brief)}{_material(ctx, piece)}\n\nThese findings were already reported:\n\n"
        f"{format_findings(found)}\n\nLook again for real problems that none of them covers, "
        f"under any of these criteria: {names}. Do not repeat a reported finding. "
        "If nothing is missing, answer NONE."
    )


def refute_prompt(ctx: ReviewInput, piece: int, finding: Finding) -> str:
    return (
        f"{_material(ctx, piece)}\n\nFinding:\n\n{format_findings([finding], numbered=True)}\n\n"
        "Does the finding hold against the text?"
    )


def repair_prompt(ctx: ReviewInput, piece: int, findings: list[Finding]) -> str:
    items = "\n\n".join(
        f"{n}: [{f.severity}] {f.title}\n{f.rationale}"
        for n, f in enumerate(findings, 1)
    )
    return f"{_material(ctx, piece)}\n\nFindings with no quote found:\n\n{items}"
