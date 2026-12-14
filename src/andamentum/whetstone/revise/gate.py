"""The gate: a revision is kept only when it is no worse in code and better to a judge.

Code first, cheapest first, and no model is called for what code can refuse:

1. the text is not the same text;
2. the length is inside ``target_words``, or, with no target, within a share
   (:data:`LENGTH_SLACK`) of the text before (``target_words`` alone decides when given);
3. every counter of :data:`~andamentum.whetstone.revise.checks.CHECKS` and of the
   caller's own checks is no higher than it was (a revision may leave a problem
   in place; it may not add one).

Only then ``llm_judge.judge_compare(before, after, ...)`` reads both texts, in
both orders, with the sources as its context. The revision is kept only when
the judge prefers it in both orders; a tie, or a win in one order only, is not kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from ...core.agents import ThinkingLevel
from ..sources import Source, sources_block
from .checks import CHECKS, Check

if TYPE_CHECKING:
    from andamentum.llm_judge import Criterion as JudgeCriterion

#: With no ``target_words``, the revision may be this share longer or shorter.
#: A first rewrite that answers findings grows, so the share is wide.
LENGTH_SLACK = 0.5

_JUDGE_CONTEXT = "The task was to write the document from these inputs:"

GateReason = Literal[
    "kept",
    "unchanged",
    "length",
    "numbers",
    "intervals",
    "placeholders",
    "extra",
    "judge",
    "judge_order",
]


class GateResult(BaseModel):
    """What the gate decided about one revision, and on what."""

    kept: bool
    reason: GateReason
    detail: str = ""
    """What refused the revision, in words (the check's name and the items it added)."""
    counts_before: dict[str, int]
    counts_after: dict[str, int]
    words_before: int
    words_after: int
    judge_winner: Literal["a", "b", "tie"] | None = None
    """``a`` is the text before, ``b`` the revision; ``None`` when no judge was called."""
    judge_confidence: float | None = None
    order_consistent: bool | None = None


def words(text: str) -> int:
    return len(text.split())


def _length_refusal(
    before: int,
    after: int,
    *,
    target_words: tuple[int, int] | None,
    slack: float,
) -> str:
    if target_words is not None:
        low, high = target_words
        if low <= after <= high:
            return ""
        return f"{after} words, the target is {low} to {high}"
    if before == 0 or abs(after - before) <= slack * before:
        return ""
    return f"{after} words against {before} before; the limit is {slack:.0%} either way"


def judge_context(sources: Sequence[Source]) -> str | None:
    """What the judge is told the task was; ``None`` when there are no sources."""
    return f"{_JUDGE_CONTEXT}\n\n{sources_block(sources)}" if sources else None


async def gate(
    before: str,
    after: str,
    *,
    sources: Sequence[Source],
    judge_model: str,
    target_words: tuple[int, int] | None = None,
    extra_checks: Sequence[Check] = (),
    judge_criteria: Sequence[JudgeCriterion] | None = None,
    length_slack: float = LENGTH_SLACK,
    thinking: ThinkingLevel | None = None,
) -> GateResult:
    """Decide whether *after* replaces *before*."""
    checks = (*CHECKS, *extra_checks)
    names = [check.name for check in checks]
    if len(set(names)) != len(names):
        raise ValueError(f"the names of the checks must differ: {names}")
    found_before = {c.name: c.find(before, sources) for c in checks}
    found_after = {c.name: c.find(after, sources) for c in checks}
    base = {
        "counts_before": {n: len(items) for n, items in found_before.items()},
        "counts_after": {n: len(items) for n, items in found_after.items()},
        "words_before": words(before),
        "words_after": words(after),
    }

    def refused(reason: GateReason, detail: str) -> GateResult:
        return GateResult(kept=False, reason=reason, detail=detail, **base)

    if after.strip() == before.strip():
        return refused("unchanged", "the revision is the text it started from")
    why = _length_refusal(
        base["words_before"],
        base["words_after"],
        target_words=target_words,
        slack=length_slack,
    )
    if why:
        return refused("length", why)
    for check in checks:
        if base["counts_after"][check.name] > base["counts_before"][check.name]:
            old = set(found_before[check.name])
            added = [i for i in found_after[check.name] if i not in old]
            core = check in CHECKS
            detail = (
                ("" if core else f"{check.name}: ")
                + f"{base['counts_before'][check.name]} before, "
                f"{base['counts_after'][check.name]} after"
                + (f"; new: {'; '.join(added[:5])}" if added else "")
            )
            reason: GateReason = check.name if core else "extra"  # type: ignore[assignment]
            return refused(reason, detail)

    from andamentum.llm_judge import judge_compare

    verdict = await judge_compare(
        before,
        after,
        criteria=list(judge_criteria) if judge_criteria is not None else None,
        context=judge_context(sources),
        model=judge_model,
        thinking=thinking,
    )
    judged = {
        "judge_winner": verdict.winner,
        "judge_confidence": verdict.confidence,
        "order_consistent": verdict.order_consistent,
    }
    if verdict.winner == "b" and not verdict.order_consistent:
        return GateResult(
            kept=False,
            reason="judge_order",
            detail="the judge preferred the revision in one order only; counted as a tie",
            **base,
            **judged,
        )
    if verdict.winner == "b":
        return GateResult(kept=True, reason="kept", **base, **judged)
    return GateResult(
        kept=False,
        reason="judge",
        detail="the judge preferred the text before"
        if verdict.winner == "a"
        else "the judge found no difference",
        **base,
        **judged,
    )
