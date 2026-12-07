"""The passes of a review. Each is ``async (ReviewInput, list[Finding]) -> list[Finding]``
and returns the whole list after the pass."""

from __future__ import annotations

from ...core.agents import TextCutError, gather_llm, llm_concurrency
from ..errors import ReviewOutputError
from ..schemas import Finding
from .context import ReviewInput
from .lines import parse_findings, parse_numbered
from .prompts import (
    GAP_INSTRUCTIONS,
    REFUTE_INSTRUCTIONS,
    REVIEW_INSTRUCTIONS,
    criterion_prompt,
    gap_prompt,
    quick_prompt,
    refute_prompt,
)
from .quotes import anchor


async def _findings_call(
    ctx: ReviewInput,
    prompt: str,
    *,
    name: str,
    piece: int,
    instructions: str,
    criterion: str,
) -> list[Finding]:
    """One call that answers in blocks. A cut or unreadable answer marks *name* failed."""
    try:
        text = await ctx.ask(prompt, instructions=instructions)
        parsed = parse_findings(text, criterion=criterion)
    except (TextCutError, ReviewOutputError) as exc:
        if name not in ctx.failed:
            ctx.failed.append(name)
        ctx.note(f"call failed ({name}): {exc}")
        return []
    for raw in parsed.invalid:
        ctx.note(f"dropped, invalid block ({name}): {raw[:200]}")
    return anchor(ctx, parsed.drafts, piece=piece)


async def _run_all(ctx: ReviewInput, calls: list) -> list[Finding]:
    done = await gather_llm(calls, concurrency=llm_concurrency(ctx.model))
    return [f for found in done for f in found]


async def criteria_pass(ctx: ReviewInput, found: list[Finding]) -> list[Finding]:
    """One call per criterion and piece, all at once."""
    calls = [
        _findings_call(
            ctx, criterion_prompt(ctx, i, c), name=c.name, piece=i,
            instructions=REVIEW_INSTRUCTIONS, criterion=c.name,
        )
        for c in ctx.criteria
        for i in range(len(ctx.pieces))
    ]  # fmt: skip
    return [*found, *await _run_all(ctx, calls)]


async def quick_pass(ctx: ReviewInput, found: list[Finding]) -> list[Finding]:
    """One call per piece for all criteria."""
    calls = [
        _findings_call(
            ctx, quick_prompt(ctx, i), name="all criteria", piece=i,
            instructions=REVIEW_INSTRUCTIONS, criterion="Other",
        )
        for i in range(len(ctx.pieces))
    ]  # fmt: skip
    return [*found, *await _run_all(ctx, calls)]


async def gap_pass(ctx: ReviewInput, found: list[Finding]) -> list[Finding]:
    """One call per piece: what do the findings so far miss?"""
    calls = [
        _findings_call(
            ctx, gap_prompt(ctx, i, [f for f in found if ctx.piece_of.get(f.id) == i]),
            name="gap", piece=i, instructions=GAP_INSTRUCTIONS, criterion="Other",
        )
        for i in range(len(ctx.pieces))
    ]  # fmt: skip
    return [*found, *await _run_all(ctx, calls)]


async def refute_pass(ctx: ReviewInput, found: list[Finding]) -> list[Finding]:
    """One call per finding. A refuted finding is dropped; one that holds gets high confidence.

    A finding with no answer line, or whose call is cut, is kept.
    """

    async def one(f: Finding) -> bool:
        piece = ctx.piece_of.get(f.id, 0)
        try:
            answer = await ctx.ask(
                refute_prompt(ctx, piece, f), instructions=REFUTE_INSTRUCTIONS
            )
        except TextCutError as exc:
            if "refute" not in ctx.failed_steps:
                ctx.failed_steps.append("refute")
            ctx.note(f"refute call cut, finding kept: [{f.severity}] {f.title}: {exc}")
            return True
        line = " ".join(parse_numbered(answer).get(1, [])).strip()
        if line.upper().startswith("REFUTED"):
            ctx.note(
                f"dropped, refuted: [{f.severity}] {f.title} {line[7:].strip(' |')}"
            )
            return False
        if line.upper().startswith("HOLDS"):
            f.confidence = "high"
        return True

    keep = await gather_llm(
        [one(f) for f in found], concurrency=llm_concurrency(ctx.model)
    )
    return [f for f, k in zip(found, keep) if k]
