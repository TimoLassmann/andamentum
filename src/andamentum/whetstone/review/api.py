"""``review_text``: the whole document and all sources in each call, findings that quote.

Internal until stage 5 wires it in: only its tests and the benchmark call it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from ..pipeline.criteria import Criterion
from ..reviewed_document import ReviewedDocument
from ..schemas import Finding, ReviewMetrics, ReviewResult, SectionCard
from ..sources import Source
from .context import ReviewInput, make_input
from .passes import criteria_pass, gap_pass, quick_pass, refute_pass
from .quotes import has_quote, merge_in_code, repair

Depth = Literal["quick", "standard", "deep"]


async def _find(ctx: ReviewInput, depth: Depth, max_gap_rounds: int) -> list[Finding]:
    if depth == "quick":
        return merge_in_code(await quick_pass(ctx, []))
    found = merge_in_code(await criteria_pass(ctx, []))
    if depth == "deep":
        for _ in range(max_gap_rounds):
            more = merge_in_code(await gap_pass(ctx, found))
            if sum(map(has_quote, more)) <= sum(map(has_quote, found)):
                break  # the round added no finding with a found quote
            found = more
        found = await refute_pass(ctx, found)
    return found


def _summary(findings: list[Finding]) -> str:
    if not findings:
        return "No findings."
    counts = {
        s: sum(f.severity == s for f in findings)
        for s in ("major", "moderate", "minor")
    }
    return (
        f"{len(findings)} findings: "
        + ", ".join(f"{n} {s}" for s, n in counts.items() if n)
        + "."
    )


async def review_text(
    document: ReviewedDocument,
    *,
    model: Any,
    sources: Sequence[Source] = (),
    criteria: Sequence[Criterion],
    depth: Depth = "standard",
    max_gap_rounds: int = 3,
    max_input_chars: int = 400_000,
    max_output_tokens: int = 32_000,
    progress: Callable[[str], None] | None = None,
) -> ReviewResult:
    """Review *document* against *criteria*, with every call seeing the whole text and sources.

    ``quick`` is one call for all criteria, ``standard`` one per criterion,
    ``deep`` adds gap rounds (until one adds nothing, at most *max_gap_rounds*)
    and one refute call per finding. One repair call then looks for the quotes of
    findings that have none; what still has none is dropped, counted in the
    metrics and written to *progress*. A call whose answer is cut or unreadable
    marks its criterion in ``failed_criteria`` and the result ``degraded``.
    A repair call that is cut drops its findings; a refute call that is cut keeps
    its finding; either marks the result ``degraded``. Every call may write at most
    *max_output_tokens* tokens. Text longer than *max_input_chars* (with the
    sources) is read in pieces.
    """
    start = time.monotonic()
    ctx = make_input(
        document, model=model, sources=sources, criteria=criteria,
        max_input_chars=max_input_chars, max_output_tokens=max_output_tokens,
        progress=progress,
    )  # fmt: skip
    found = await _find(ctx, depth, max_gap_rounds)
    findings = await repair(ctx, found)
    return ReviewResult(
        summary=_summary(findings),
        findings=findings,
        failed_criteria=ctx.failed,
        degraded=bool(ctx.failed or ctx.failed_steps),
        degraded_reason=f"no usable answer for: {', '.join(ctx.failed + ctx.failed_steps)}"
        if ctx.failed or ctx.failed_steps
        else "",
        document_map=[
            SectionCard(section_id=s.id, title=s.title) for s in document.sections
        ],
        metrics=ReviewMetrics(
            llm_calls=ctx.requests,
            wall_seconds=round(time.monotonic() - start, 1),
            investigated_findings_count=len(findings),
            sections_processed=len(document.sections),
            quotes_unanchored=ctx.unanchored,
            quotes_repaired=ctx.repaired,
            quotes_dropped=ctx.dropped,
        ),
    )
