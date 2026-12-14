"""``write_paper``: draft the whole paper, then hand it to the one revise loop.

1. One call writes the whole paper from every input of the project.
2. ``whetstone.revise_document`` reviews it against the inputs, revises the
   whole paper, and keeps a revision only when the gate passes (the code
   checks, then a judge that reads both versions in both orders). It stops when
   the review has no major or moderate finding, when a revision is not kept, or
   after ``max_rounds``.

The draft is written to ``draft.md``, each round to ``rounds/round-NN/``, the
final paper to ``paper.md`` and the run to ``result.json``. One model does
every job. Calls are sequential.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from andamentum.core.agents import ThinkingLevel, run_text
from andamentum.whetstone import unmatched_numbers

from .project import PaperError, read_project
from .prompts import RULES, WRITE_INSTRUCTIONS

DEFAULT_MAX_ROUNDS = 4

Depth = Literal["quick", "standard", "deep"]


class RoundRecord(BaseModel):
    round: int
    findings: int  # findings of the round's review
    condition_holds: bool  # no major or moderate finding remained
    kept: bool | None  # None when no revision was made
    gate: dict[str, Any] | None  # the gate's record of the revision, as written


class PaperResult(BaseModel):
    out: Path
    paper: Path  # the final version
    stop_reason: str  # condition_met, rounds_done, no_gain, cap_reached or unresolvable
    reason: str
    rounds: list[RoundRecord]
    open_findings: list[str]  # the last review's findings, when it was not clean
    unmatched_numbers: list[str]  # numbers of the final paper not in the inputs
    seconds: float

    def summary_lines(self) -> list[str]:
        kept = sum(bool(r.kept) for r in self.rounds)
        return [
            f"paper: {self.paper}",
            f"stop: {self.stop_reason} after {len(self.rounds)} round(s), "
            f"{kept} revision(s) kept",
            f"open findings: {len(self.open_findings)}",
            f"numbers not in the inputs: {len(self.unmatched_numbers)}",
            f"time: {self.seconds:.0f} s",
        ]


def _prepare(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise PaperError(f"{out} already exists and is not an empty folder")
    out.mkdir(parents=True, exist_ok=True)


async def write_paper(
    project: str | Path,
    *,
    out: str | Path,
    model: str,
    depth: Depth = "standard",
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    thinking: ThinkingLevel | None = None,
    progress: Callable[[str], None] | None = None,
) -> PaperResult:
    """Write a paper from *project* into the new folder *out* with *model*.

    *depth* is the review depth of the loop: ``quick``, ``standard`` or ``deep``.
    *thinking* is the thinking level asked of the model in every call
    (``none``, ``low``, ``medium``, ``high``); ``None`` asks for none, so the
    model's own default applies.
    """
    from andamentum.whetstone import ReviewedDocument, RevisionSpec, revise_document

    say = progress or (lambda line: None)
    folder = Path(out)
    inputs = await read_project(project)
    _prepare(folder)
    started = time.monotonic()
    sources = inputs.sources()

    say("draft: writing the whole paper")
    drafted = await run_text(
        inputs.as_prompt(),
        model=model,
        instructions=WRITE_INSTRUCTIONS,
        thinking=thinking,
    )
    draft = drafted.text.strip()
    (folder / "draft.md").write_text(draft, encoding="utf-8")

    # Text, never a path: a whole paper is far longer than a file name.
    document = ReviewedDocument.from_markdown(draft)
    try:
        revision = await revise_document(
            document,
            model=model,
            sources=sources,
            spec=RevisionSpec(check="structure", max_rounds=max_rounds),
            instructions=RULES,
            depth=depth,
            thinking=thinking,
            confirm_own_draft=True,  # the authors' own draft
            out=folder / "rounds",
            progress=say,
        )
    finally:
        document.cleanup()

    final = folder / "paper.md"
    final.write_text(revision.text, encoding="utf-8")
    result = PaperResult(
        out=folder,
        paper=final,
        stop_reason=revision.stop,
        reason=revision.reason,
        rounds=[
            RoundRecord(
                round=r.round,
                findings=len(r.review.findings),
                condition_holds=r.condition_holds,
                kept=None if r.gate is None else r.gate.kept,
                gate=None if r.gate is None else r.gate.model_dump(mode="json"),
            )
            for r in revision.rounds
        ],
        open_findings=[f.title for f in revision.open_findings],
        unmatched_numbers=unmatched_numbers(revision.text, sources),
        seconds=round(time.monotonic() - started, 1),
    )
    (folder / "result.json").write_text(
        result.model_dump_json(indent=2), encoding="utf-8"
    )
    return result


__all__ = ["DEFAULT_MAX_ROUNDS", "PaperResult", "RoundRecord", "write_paper"]
