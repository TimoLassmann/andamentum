"""The revision loop: review, revise the whole document, gate, repeat.

A plain bounded loop (dialect Law 5: the bound is ``RevisionSpec.max_rounds``,
the stop is a function of typed state). Each round:

1. **Review** the current text with ``review_document`` (no editor), with the
   findings of the condition's check merged in (:mod:`.conditions`).
2. **Stop** when the condition holds: ``condition_met``.
3. **Revise**: one call that writes the whole document again
   (:mod:`.reviser`), from the sources, the text and the findings.
4. **Gate** the revision (:mod:`.gate`): the code checks, then the judge. A
   revision that passes replaces the text and the loop goes back to 1; one that
   does not stops the loop: ``no_gain``. When a code check refuses the rewrite
   the reviser is called once more, told the refusal, and the retry is gated in
   full; a judge refusal gets no retry.

``max_rounds`` is the most revisions made; the text after the last one is
reviewed once more, so ``condition_met`` can still be the answer at the cap.
Under ``check="structure"`` the cap is a normal end: the loop is a fixed number
of rounds, the gate keeps only a better text, and the findings of the last review
are left for the authors (``rounds_done``). The other checks end at the cap with
``cap_reached``, which is a failure to meet the condition.
A condition that cannot be checked at all (no reference list, a figure the
text never names) stops before any revision: ``unresolvable``.

The text the loop works on is the input's own text. For a markdown input it is
the markdown, which the reviser reads and returns, so headings, lists, tables and
code fences come back as written. For a ``.docx`` input it is the text form of
the file (:mod:`.word_text`): headings as ``#`` lines, tables as pipe rows, one
line per paragraph. The edits that turn the first text into the final one are made
by :mod:`.diff`, in the coordinates of the file, so that the tracked-change writer
can write them; for a markdown input they are made between the text forms of the
baseline files of the first and the final markdown.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from ...core.agents import ThinkingLevel
from ..pipeline.criteria import Criterion
from ..reviewed_document import ReviewedDocument, open_source
from ..review import Depth, review_document
from ..schemas import Edit, Finding, ReviewResult
from ..sources import Source
from .checks import CHECKS, Check
from .conditions import extra_criteria, holds, read_condition
from .diff import diff_word_text
from .gate import LENGTH_SLACK, GateResult, gate
from .reviser import Revision, revise_text
from .spec import RevisionSpec
from .structure import structure_clean
from .word_text import read_word_text

if TYPE_CHECKING:
    from andamentum.core.decisions import DecisionModel

    from ..pipeline.reviewers import ReviewerProfile

StoppedReason = Literal[
    "condition_met", "rounds_done", "no_gain", "cap_reached", "unresolvable"
]


class RoundRecord(BaseModel):
    """What happened in one round, kept in full."""

    round: int
    review: ReviewResult
    quotes_dropped: int
    condition_holds: bool
    condition_reason: str
    gate: GateResult | None = None
    """``None`` when no revision was made (the condition held, or the cap was reached)."""
    revise_requests: int = 0
    revise_seconds: float = 0.0
    revise_input_tokens: int = 0
    revise_output_tokens: int = 0
    retried: bool = False
    """True when a code check refused the first rewrite and a second one was made;
    ``gate`` and the revise counts then cover both attempts."""


class RevisionResult(BaseModel):
    """What a revision did: the text it ended on, why it stopped, every round."""

    spec: RevisionSpec
    first_text: str
    text: str
    """The final text, in the form of the input: markdown for a markdown input, the
    text form of the file for a ``.docx``."""
    stop: StoppedReason
    reason: str
    rounds: list[RoundRecord]
    edits: list[Edit]
    """The edits that turn the file into :attr:`text`, in the coordinates of its
    projection (``diff.diff_word_text``); what ``write_tracked_changes`` writes into
    ``document.docx_path``."""
    unhandled: list[str]
    """Changes of the final text that the edits do not make (a new heading, a table
    that changed shape, a changed heading level). Never left out of a report."""
    open_findings: list[Finding]
    """The findings of the review of the final text; empty when it was clean."""
    left_for_authors: list[str]
    """What the code checks still find in the final text: numbers no source gives,
    intervals no source line holds, placeholders. ``check: item``."""

    @property
    def condition_met(self) -> bool:
        return self.stop == "condition_met"

    @property
    def finished(self) -> bool:
        """True for a normal end: the condition held, or the ``structure`` rounds were done."""
        return self.stop in ("condition_met", "rounds_done")

    @property
    def revisions_kept(self) -> int:
        return sum(1 for r in self.rounds if r.gate is not None and r.gate.kept)


def _loop_allowed(count: int, cap: int) -> bool:
    """True while a bounded loop may run again (dialect Law 5)."""
    return count < cap


_JUDGE_REASONS = ("judge", "judge_order")


def _refusal_statement(verdict: GateResult) -> str:
    """What the retry is told: the refusal in words and what to do about it."""
    return (
        f"Your previous revision of this document was refused: {verdict.reason}"
        + (f" ({verdict.detail})" if verdict.detail else "")
        + ". Write the revision again without that defect: a number that is not "
        "in the previous text or the sources must not appear."
    )


def _write_round(
    out: Path,
    record: RoundRecord,
    revision: str | None,
    refused: tuple[str, GateResult] | None = None,
) -> None:
    folder = out / f"round-{record.round:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "review.json").write_text(
        record.review.model_dump_json(indent=2), encoding="utf-8"
    )
    if revision is not None:
        (folder / "revision.md").write_text(revision, encoding="utf-8")
    if record.gate is not None:
        (folder / "gate.json").write_text(
            record.gate.model_dump_json(indent=2), encoding="utf-8"
        )
    if refused is not None:
        (folder / "revision-refused.md").write_text(refused[0], encoding="utf-8")
        (folder / "gate-refused.json").write_text(
            refused[1].model_dump_json(indent=2), encoding="utf-8"
        )


def _form_of_file(markdown: str) -> str:
    """The text form of the baseline file of *markdown*: what the file holds once
    the change is made, in the form ``diff_word_text`` compares."""
    final = ReviewedDocument.from_markdown(markdown)
    try:
        return read_word_text(final.docx_path).text
    finally:
        final.cleanup()


async def revise_document(
    document: str | ReviewedDocument,
    *,
    model: str,
    sources: Sequence[Source] = (),
    spec: RevisionSpec | None = None,
    criteria: Sequence[Criterion] | None = None,
    depth: Depth = "standard",
    reviewer: ReviewerProfile | None = None,
    document_type: str = "auto",
    guidelines_text: str | None = None,
    confirm_own_draft: bool = False,
    instructions: str = "",
    target_words: tuple[int, int] | None = None,
    judge_model: str | None = None,
    length_slack: float = LENGTH_SLACK,
    word_output: bool = False,
    extra_findings: Callable[[str], Awaitable[list[Finding]]] | None = None,
    extra_checks: Sequence[Check] = (),
    decision_model: DecisionModel | None = None,
    max_output_tokens: int = 32_000,
    thinking: ThinkingLevel | None = None,
    out: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> RevisionResult:
    """Review *document*, rewrite it and review it again, until the condition holds.

    Under ``check="structure"`` the loop makes at most ``max_rounds`` revisions and
    ends there normally (``stop == "rounds_done"``, :attr:`RevisionResult.finished`);
    the findings still open are ``open_findings``. The other checks end at the
    limit with ``cap_reached``.

    *document* is a path, a URL, markdown text or a document already opened (the
    caller then owns it). *spec* is the condition, fixed for the run; ``None``
    stops when the review has no major or moderate finding. *sources* are what
    the draft was written from: the reviewer, the reviser and the judge read them.
    *instructions* are the writer's own rules, which the reviser keeps.
    *target_words* is the length the revision must have; without it a revision
    may be 50% longer or shorter than the text before. *judge_model* is the
    model of the gate's judge (``None``: *model*). *length_slack* is the share a
    revision may differ in length when there is no *target_words*. *word_output* says a
    ``.docx`` will be written from the result, so the reviser is held to what a Word
    file can carry (as it is for a Word input). *extra_findings* is called
    with each round's text and adds findings to its review; *extra_checks* are
    counters that a revision must not raise, beside the numbers, intervals and
    placeholders. *out* is a folder that gets one sub-folder per round (the
    review, the revision, the gate record); ``None`` writes nothing.

    Raises ``ConfidentialityMarkerError`` for a text that looks like peer-review
    material, and whatever the model calls raise (a revision cut at
    *max_output_tokens* raises ``TextCutError``). *thinking* is the thinking
    level asked of the model in the review calls, the rewrite and the judge
    calls of the gate; ``None`` asks for none, so each model's own default
    applies.
    """
    spec = spec if spec is not None else RevisionSpec(check="structure")
    owned = not isinstance(document, ReviewedDocument)
    opened = await open_source(document) if isinstance(document, str) else document
    try:
        return await _revise(
            opened, model=model, sources=sources, spec=spec, criteria=criteria,
            depth=depth, reviewer=reviewer, document_type=document_type,
            guidelines_text=guidelines_text, confirm_own_draft=confirm_own_draft,
            instructions=instructions, target_words=target_words,
            judge_model=judge_model or model, length_slack=length_slack,
            word_output=word_output, extra_findings=extra_findings,
            extra_checks=extra_checks, decision_model=decision_model,
            max_output_tokens=max_output_tokens, thinking=thinking, out=out,
            progress=progress,
        )  # fmt: skip
    finally:
        if owned:
            opened.cleanup()


async def _revise(
    opened: ReviewedDocument,
    *,
    model: str,
    sources: Sequence[Source],
    spec: RevisionSpec,
    criteria: Sequence[Criterion] | None,
    depth: Depth,
    reviewer: ReviewerProfile | None,
    document_type: str,
    guidelines_text: str | None,
    confirm_own_draft: bool,
    instructions: str,
    target_words: tuple[int, int] | None,
    judge_model: str,
    length_slack: float,
    word_output: bool,
    extra_findings: Callable[[str], Awaitable[list[Finding]]] | None,
    extra_checks: Sequence[Check],
    decision_model: DecisionModel | None,
    max_output_tokens: int,
    thinking: ThinkingLevel | None,
    out: Path | None,
    progress: Callable[[str], None] | None,
) -> RevisionResult:
    if not confirm_own_draft:
        from .._confidentiality import check_confidentiality

        check_confidentiality(opened.confidentiality_text)

    def say(line: str) -> None:
        if progress:
            progress(line)

    # The one seam: the loop holds "the text". A markdown input is its own text;
    # a .docx is read into the text form of the file.
    word_text = read_word_text(opened.docx_path)
    markdown_input = opened.markdown is not None
    first_text = opened.markdown if opened.markdown is not None else word_text.text
    text = first_text
    word_input = word_output or not opened.docx_is_temp
    rounds: list[RoundRecord] = []
    last_review = ReviewResult()
    stop: StoppedReason
    reason: str
    revisions = 0

    while True:
        number = len(rounds) + 1
        reading = await read_condition(
            spec, text, model=model, opened=opened, opened_text=first_text,
            decision_model=decision_model,
        )  # fmt: skip
        if reading.unresolvable is not None:
            stop, reason = "unresolvable", reading.unresolvable
            break
        added = list(reading.findings)
        if extra_findings is not None:
            added += await extra_findings(text)

        say(f"round {number}: review ({depth})")
        current = ReviewedDocument.from_markdown(text)
        try:
            review = await review_document(
                current, model=model, sources=sources, criteria=criteria,
                depth=depth, reviewer=reviewer, document_type=document_type,
                guidelines_text=guidelines_text,
                confirm_own_draft=True,  # checked once, above, for the file as a whole
                editor=False, extra_findings=added,
                extra_criteria=extra_criteria(spec),
                decision_model=decision_model, max_output_tokens=max_output_tokens,
                thinking=thinking, progress=progress,
            )  # fmt: skip
        finally:
            current.cleanup()
        last_review = review
        document_type = review.document_type  # classified once, in the first round
        holding, why = holds(spec, review, reading)
        record = RoundRecord(
            round=number,
            review=review,
            quotes_dropped=review.metrics.quotes_dropped,
            condition_holds=holding,
            condition_reason=why,
        )
        rounds.append(record)

        if holding:
            stop, reason = "condition_met", why
        elif not _loop_allowed(revisions, spec.max_rounds) and spec.check == "structure":
            stop, reason = (
                "rounds_done",
                f"{revisions} revision(s) made; {structure_clean(review).blocking_count} "
                "major or moderate finding(s) are left for the authors",
            )
        elif not _loop_allowed(revisions, spec.max_rounds):
            stop, reason = (
                "cap_reached",
                f"{spec.max_rounds} revision(s) made and the condition does not hold: {why}",
            )
        elif not review.findings:
            stop, reason = (
                "no_gain",
                f"the condition does not hold ({why}) and the review has no finding to revise",
            )
        else:
            say(f"round {number}: revise ({len(review.findings)} findings)")
            revision = await revise_text(
                text, review.findings, model=model, sources=sources,
                word_input=word_input, markdown=markdown_input, length_slack=length_slack, rules=instructions,
                target_words=target_words, max_output_tokens=max_output_tokens,
                thinking=thinking,
            )  # fmt: skip
            say(f"round {number}: gate")
            verdict = await gate(
                text, revision.text, sources=sources, judge_model=judge_model,
                target_words=target_words, extra_checks=extra_checks,
                length_slack=length_slack, thinking=thinking,
            )  # fmt: skip
            refused: tuple[str, GateResult] | None = None
            usage = revision
            if not verdict.kept and verdict.reason not in _JUDGE_REASONS:
                # A code check refused the rewrite: one more attempt, told why.
                say(f"round {number}: retry ({verdict.reason})")
                refused = (revision.text, verdict)
                retry = await revise_text(
                    text, review.findings, model=model, sources=sources,
                    word_input=word_input, markdown=markdown_input,
                    length_slack=length_slack, rules=instructions,
                    target_words=target_words, max_output_tokens=max_output_tokens,
                    refusal=_refusal_statement(verdict), thinking=thinking,
                )  # fmt: skip
                verdict = await gate(
                    text, retry.text, sources=sources, judge_model=judge_model,
                    target_words=target_words, extra_checks=extra_checks,
                    length_slack=length_slack, thinking=thinking,
                )  # fmt: skip
                usage = Revision(
                    text=retry.text,
                    requests=revision.requests + retry.requests,
                    seconds=revision.seconds + retry.seconds,
                    input_tokens=revision.input_tokens + retry.input_tokens,
                    output_tokens=revision.output_tokens + retry.output_tokens,
                )
                revision = retry
            record = record.model_copy(
                update={
                    "gate": verdict,
                    "retried": refused is not None,
                    "revise_requests": usage.requests,
                    "revise_seconds": usage.seconds,
                    "revise_input_tokens": usage.input_tokens,
                    "revise_output_tokens": usage.output_tokens,
                }
            )
            rounds[-1] = record
            if out is not None:
                _write_round(out, record, revision.text, refused)
            if verdict.kept:
                text = revision.text
                revisions += 1
                say(f"round {number}: kept")
                continue
            stop = "no_gain"
            reason = (
                f"the revision was not kept ({verdict.reason}"
                + (f": {verdict.detail}" if verdict.detail else "")
                + ")"
            )
            break
        if out is not None:
            _write_round(out, record, None)
        break

    edits: list[Edit] = []
    unhandled: list[str] = []
    if text != first_text:
        after = _form_of_file(text) if markdown_input else text
        difference = diff_word_text(word_text, after)
        edits, unhandled = difference.edits, difference.unhandled
    return RevisionResult(
        spec=spec,
        first_text=first_text,
        text=text,
        stop=stop,
        reason=reason,
        rounds=rounds,
        edits=edits,
        unhandled=unhandled,
        open_findings=[] if stop == "condition_met" else list(last_review.findings),
        left_for_authors=[
            f"{check.name}: {item}"
            for check in (*CHECKS, *extra_checks)
            for item in check.find(text, sources)
        ],
    )
