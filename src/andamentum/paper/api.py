"""``write_paper``: draft the whole paper, then review, revise and keep only gains.

1. One call writes the whole paper from every input of the project.
2. Each round: whetstone reviews the paper; one call revises the whole paper
   with the findings; ``llm_judge.judge_compare`` compares the two versions in
   both orders. The revision is kept only when the judge prefers it and it has
   no more numbers that the inputs do not hold (a check in code). Otherwise the
   run stops: the review found nothing the reviser could improve.
3. The run also stops when a review has no major or moderate finding, or after
   ``max_rounds``.

Every version, review and comparison is written into *out*, and every step to
``log.jsonl``, so a run can be read and measured afterwards. One model does
every job. Calls are sequential.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ._log import RunLog, write_text
from .numbers import unmatched_numbers
from .project import PaperError, Project, read_project
from .prompts import (
    CRITERIA,
    REVIEW_INSTRUCTIONS,
    REVISE_INSTRUCTIONS,
    WRITE_INSTRUCTIONS,
)

DEFAULT_MAX_ROUNDS = 4
ACTIONABLE = ("major", "moderate")

StopReason = Literal["review_clean", "no_gain", "cap_reached"]
#: ``single``: one call reads the paper with the project data and lists findings.
#: ``whetstone``: the whetstone review of the paper alone (about 32 calls).
Review = Literal["single", "whetstone"]


class RoundRecord(BaseModel):
    round: int
    findings: int  # major and moderate findings of the review
    winner: Literal["a", "b", "tie"] | None  # a = the paper before, b = the revision
    confidence: float | None
    unmatched_before: int
    unmatched_after: int | None
    kept: bool


class PaperResult(BaseModel):
    out: Path
    paper: Path  # the final version
    stop_reason: StopReason
    rounds: list[RoundRecord]
    open_findings: list[str]  # the last review's major and moderate findings
    unmatched_numbers: list[str]  # numbers of the final paper not in the inputs
    seconds: float

    def summary_lines(self) -> list[str]:
        kept = sum(r.kept for r in self.rounds)
        return [
            f"paper: {self.paper}",
            f"stop: {self.stop_reason} after {len(self.rounds)} round(s), "
            f"{kept} revision(s) kept",
            f"open findings: {len(self.open_findings)}",
            f"numbers not in the inputs: {len(self.unmatched_numbers)}",
            f"time: {self.seconds:.0f} s",
        ]


def _finding_lines(review: object) -> list[str]:
    lines = []
    for f in getattr(review, "findings", []):
        if f.severity not in ACTIONABLE:
            continue
        quote = f' Quote: "{f.quotes[0].text}"' if f.quotes else ""
        fix = f" Fix: {f.fix}" if f.fix else ""
        lines.append(f"[{f.severity}] {f.title}: {f.rationale}{fix}{quote}")
    return lines


async def _review_single(
    paper: str, *, project: Project, model: str, log: RunLog, path: Path
) -> list[str]:
    """One call over the paper and the project data; findings are lines that
    start with their severity, read by code (no schema)."""
    text = await write_text(
        model,
        instructions=REVIEW_INSTRUCTIONS,
        prompt=f"{project.as_prompt()}\n\n# PAPER\n\n{paper}",
        step="review",
        log=log,
    )
    path.write_text(text, encoding="utf-8")
    lines = [
        line.strip().lstrip("-* ").strip()
        for line in text.splitlines()
        if line.strip().lstrip("-* ").lower().startswith(("[major]", "[moderate]"))
    ]
    log.write(step="review_findings", actionable=len(lines))
    return lines


async def _review(paper: str, *, model: str, log: RunLog, path: Path) -> list[str]:
    from andamentum.whetstone import run_review

    start = time.monotonic()
    result = await run_review(
        paper,
        model=model,
        cap=2,
        document_type="academic",
        confirm_own_draft=True,
        editor=False,
        check_novelty=False,
        flag_novelty=False,
    )
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    lines = _finding_lines(result)
    log.write(
        step="review",
        model=model,
        seconds=round(time.monotonic() - start, 1),
        findings=len(result.findings),
        actionable=len(lines),
    )
    return lines


async def _compare(
    before: str, after: str, *, brief: str, model: str, log: RunLog, path: Path
) -> tuple[Literal["a", "b", "tie"], float]:
    from andamentum.llm_judge import judge_compare

    start = time.monotonic()
    result = await judge_compare(
        before, after, criteria=CRITERIA, context=brief, model=model
    )
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    log.write(
        step="compare",
        model=model,
        seconds=round(time.monotonic() - start, 1),
        winner=result.winner,
        confidence=result.confidence,
        order_consistent=result.order_consistent,
    )
    return result.winner, result.confidence


def _revise_prompt(project: Project, paper: str, findings: list[str]) -> str:
    listed = "\n".join(f"- {line}" for line in findings)
    return (
        f"{project.as_prompt()}\n\n# CURRENT PAPER\n\n{paper}\n\n"
        f"# REVIEWER FINDINGS\n\n{listed}"
    )


def _prepare(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise PaperError(f"{out} already exists and is not an empty folder")
    out.mkdir(parents=True, exist_ok=True)


async def write_paper(
    project: str | Path,
    *,
    out: str | Path,
    model: str,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    review: Review = "single",
    progress: Callable[[str], None] | None = None,
) -> PaperResult:
    """Write a paper from *project* into the new folder *out* with *model*.

    *review* chooses the review of each round: ``single`` (one call that also
    reads the project data) or ``whetstone`` (the whetstone review of the paper).
    """
    say = progress or (lambda line: None)
    folder = Path(out)
    inputs = await read_project(project)
    _prepare(folder)
    log = RunLog(folder / "log.jsonl")
    started = time.monotonic()
    source = inputs.input_text()

    say("draft: writing the whole paper")
    paper = await write_text(
        model,
        instructions=WRITE_INSTRUCTIONS,
        prompt=inputs.as_prompt(),
        step="draft",
        log=log,
    )
    (folder / "paper-00.md").write_text(paper, encoding="utf-8")

    rounds: list[RoundRecord] = []
    open_findings: list[str] = []
    stop: StopReason = "cap_reached"
    for n in range(1, max_rounds + 1):
        say(f"round {n}: review")
        if review == "single":
            open_findings = await _review_single(
                paper,
                project=inputs,
                model=model,
                log=log,
                path=folder / f"review-{n:02d}.md",
            )
        else:
            open_findings = await _review(
                paper, model=model, log=log, path=folder / f"review-{n:02d}.json"
            )
        before = len(unmatched_numbers(paper, inputs=source))
        if not open_findings:
            rounds.append(
                RoundRecord(
                    round=n,
                    findings=0,
                    winner=None,
                    confidence=None,
                    unmatched_before=before,
                    unmatched_after=None,
                    kept=False,
                )
            )
            stop = "review_clean"
            break
        say(f"round {n}: revise ({len(open_findings)} findings)")
        revised = await write_text(
            model,
            instructions=REVISE_INSTRUCTIONS,
            prompt=_revise_prompt(inputs, paper, open_findings),
            step="revise",
            log=log,
        )
        (folder / f"paper-{n:02d}.md").write_text(revised, encoding="utf-8")
        after = len(unmatched_numbers(revised, inputs=source))
        say(f"round {n}: compare")
        winner, confidence = await _compare(
            paper,
            revised,
            brief=inputs.brief,
            model=model,
            log=log,
            path=folder / f"compare-{n:02d}.json",
        )
        kept = winner == "b" and after <= before
        rounds.append(
            RoundRecord(
                round=n,
                findings=len(open_findings),
                winner=winner,
                confidence=confidence,
                unmatched_before=before,
                unmatched_after=after,
                kept=kept,
            )
        )
        log.write(
            step="decision",
            round=n,
            kept=kept,
            winner=winner,
            unmatched_before=before,
            unmatched_after=after,
        )
        say(
            f"round {n}: {'kept' if kept else 'not kept'} "
            f"(judge: {winner}, numbers not in inputs {before} -> {after})"
        )
        if not kept:
            stop = "no_gain"
            break
        paper = revised

    final = folder / "paper.md"
    final.write_text(paper, encoding="utf-8")
    result = PaperResult(
        out=folder,
        paper=final,
        stop_reason=stop,
        rounds=rounds,
        open_findings=open_findings,
        unmatched_numbers=unmatched_numbers(paper, inputs=source),
        seconds=round(time.monotonic() - started, 1),
    )
    (folder / "result.json").write_text(
        result.model_dump_json(indent=2), encoding="utf-8"
    )
    log.write(step="stop", reason=stop, rounds=len(rounds))
    return result


__all__ = ["DEFAULT_MAX_ROUNDS", "PaperResult", "RoundRecord", "write_paper"]
