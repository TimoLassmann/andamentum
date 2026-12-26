"""``review_document`` and ``review_text``: the whole document and all sources in each call,
findings that quote.

``review_text`` is the reviewer: criteria in, findings out. ``review_document`` is the
public function around it: it opens the document, checks confidentiality, resolves the
reviewer profile and the criteria, then adds the optional parts (novelty check, editor).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

from ...core.agents import ThinkingLevel
from ..pipeline.criteria import Criterion
from ..reviewed_document import ReviewedDocument, open_source
from ..schemas import (
    DeclinedFinding,
    Finding,
    NoveltyClaim,
    ReviewMetrics,
    ReviewResult,
    SectionCard,
)
from ..sources import Source
from .context import ReviewInput, make_input
from .passes import criteria_pass, gap_pass, quick_pass, refute_pass
from .quotes import has_quote, merge_in_code, repair

if TYPE_CHECKING:
    from andamentum.core.decisions import DecisionModel
    from andamentum.deep_research import NoveltyResearch

    from ..pipeline.reviewers import ReviewerProfile

logger = logging.getLogger("andamentum.whetstone")

Depth = Literal["quick", "standard", "deep"]


async def _find(ctx: ReviewInput, depth: Depth, max_gap_rounds: int) -> list[Finding]:
    if not ctx.criteria:
        return []  # nothing to review against: no call can look for anything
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
    brief: str = "",
    thinking: ThinkingLevel | None = None,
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
    sources) is read in pieces. *brief* is the reviewer's stance, put at the top of
    every call that looks for findings.
    """
    start = time.monotonic()
    ctx = make_input(
        document, model=model, sources=sources, criteria=criteria,
        max_input_chars=max_input_chars, max_output_tokens=max_output_tokens,
        brief=brief, progress=progress, thinking=thinking,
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


async def review_document(
    document: str | ReviewedDocument,
    *,
    model: str,
    sources: Sequence[Source] = (),
    criteria: Sequence[Criterion] | None = None,
    extra_criteria: Sequence[Criterion] = (),
    depth: Depth = "standard",
    reviewer: ReviewerProfile | None = None,
    document_type: str = "auto",
    guidelines_text: str | None = None,
    confirm_own_draft: bool = False,
    editor: bool = True,
    editor_criteria: list[str] | None = None,
    check_novelty: bool = False,
    novelty_research: NoveltyResearch | None = None,
    extra_findings: Sequence[Finding] = (),
    patch_author: str | None = None,
    decision_model: DecisionModel | None = None,
    max_gap_rounds: int = 3,
    max_input_chars: int = 400_000,
    max_output_tokens: int = 32_000,
    thinking: ThinkingLevel | None = None,
    progress: Callable[[str], None] | None = None,
) -> ReviewResult:
    """Review a draft: the main entry point of whetstone.

    Reads the draft (and the *sources* it was written from, when given), checks
    it against the criteria, quotes the words every finding rests on, and
    returns the findings and, with *editor*, suggested rewrites. The three
    renderers (``render_markdown``, ``render_html``, ``render_docx``) turn the
    result into a report or a tracked-changes copy.

    Args:
        document: A file path, a URL, markdown text, or a document already
            opened with ``open_source`` (the command line opens it itself so
            the annotated file is provably the one that was reviewed).
        model: The model that reviews the draft. Required.
        sources: Texts the draft was written from (a table, notes, a brief).
            Every call sees all of them; a finding may quote one.
        criteria: Your own criteria, used as given.
        extra_criteria: Criteria added to whichever set is in use (the reviewer's, the
            document type's, or ``criteria``).
        depth: ``quick`` (one call for all criteria), ``standard`` (one call per
            criterion), ``deep`` (also gap rounds and one refute call per
            finding).
        reviewer: A reviewer profile (stance, criteria, editor criteria).
        document_type: ``"auto"`` lets a classifier pick one of six types
            (academic, external_communication, essay, tutorial, creative,
            general); name one to skip that call.
        guidelines_text: Free-text reviewer guidelines, turned into criteria by
            one model call. Not together with ``criteria``.
        confirm_own_draft: Proceed although the text carries a peer-review
            marker; only for a false positive in your own draft.
        editor: Also propose edits for the findings.
        editor_criteria: Restrict the editor to these criteria.
        check_novelty: List the claims the draft stakes as new and check them
            against the literature (a search that sends those sentences to the
            scholarly sources).
        novelty_research: Sources and store for the novelty check; needs
            ``check_novelty=True``.
        extra_findings: Findings you already hold, answered by the editor
            beside the review's own and listed after them.
        patch_author: The author name the tracked changes will carry; recorded
            in the report header.
        decision_model: An opened decision model that may answer the
            document-type question instead of the classifier.
        max_gap_rounds: Most gap rounds of a ``deep`` review.
        max_input_chars: Text longer than this, with the sources, is read in
            pieces.
        max_output_tokens: The most one call may write.
        thinking: The thinking level asked of the model in each review call
            (``none``, ``low``, ``medium``, ``high``). ``None`` asks for none,
            so the model's own default applies. Only Ollama and OpenAI models
            read it.
        progress: Receives one line for each finding dropped and each call
            that failed.

    Returns:
        A ``ReviewResult``.

    Raises:
        ConfidentialityMarkerError: The text looks like peer-review material
            (checked before any model call).
        InputTooLongError: The sources alone are longer than *max_input_chars*.
        DocumentReviewError: The draft could not be read.
    """
    if criteria is not None and guidelines_text is not None:
        raise ValueError(
            "review_document: pass either `criteria=` (pre-decomposed) or "
            "`guidelines_text=` (free-text to extract from), not both."
        )
    if novelty_research is not None and not check_novelty:
        raise ValueError(
            "review_document: `novelty_research` configures the novelty check; "
            "pass `check_novelty=True` with it"
        )
    owned = not isinstance(document, ReviewedDocument)
    opened = await open_source(document) if owned else document
    assert isinstance(opened, ReviewedDocument)
    try:
        return await _review_opened(
            opened, model=model, sources=sources, criteria=criteria,
            extra_criteria=extra_criteria, depth=depth,
            reviewer=reviewer, document_type=document_type,
            guidelines_text=guidelines_text, confirm_own_draft=confirm_own_draft,
            editor=editor, editor_criteria=editor_criteria,
            check_novelty=check_novelty, novelty_research=novelty_research,
            extra_findings=extra_findings, patch_author=patch_author,
            decision_model=decision_model, max_gap_rounds=max_gap_rounds,
            max_input_chars=max_input_chars, max_output_tokens=max_output_tokens,
            thinking=thinking, progress=progress,
        )  # fmt: skip
    finally:
        if owned:
            opened.cleanup()


async def _review_opened(
    document: ReviewedDocument,
    *,
    model: str,
    sources: Sequence[Source],
    criteria: Sequence[Criterion] | None,
    extra_criteria: Sequence[Criterion],
    depth: Depth,
    reviewer: ReviewerProfile | None,
    document_type: str,
    guidelines_text: str | None,
    confirm_own_draft: bool,
    editor: bool,
    editor_criteria: list[str] | None,
    check_novelty: bool,
    novelty_research: NoveltyResearch | None,
    extra_findings: Sequence[Finding],
    patch_author: str | None,
    decision_model: DecisionModel | None,
    max_gap_rounds: int,
    max_input_chars: int,
    max_output_tokens: int,
    thinking: ThinkingLevel | None,
    progress: Callable[[str], None] | None,
) -> ReviewResult:
    from .._confidentiality import check_confidentiality
    from .._document_type import classify
    from ..pipeline._metrics import current, increment_llm_calls, start_run
    from ..pipeline.editor import run_editor
    from ..pipeline.extract_criteria import extract_criteria_from_guidelines
    from ..pipeline.reviewers import DEFAULT_PROFILE, may_misfit, resolve

    if not confirm_own_draft:
        check_confidentiality(document.confidentiality_text)

    start = time.monotonic()
    start_run()
    profile = reviewer if reviewer is not None else DEFAULT_PROFILE

    # Classify only when the answer is consumed: by the criterion set, when
    # neither the caller nor the profile supplied one, or by the fit check, for
    # a reviewer that some document type could fail.
    type_decides_criteria = (
        criteria is None and guidelines_text is None and profile.criteria is None
    )
    if document_type == "auto" and (
        type_decides_criteria or may_misfit(profile=profile)
    ):
        document_type = await classify(
            model=model,
            section_titles=[s.title for s in document.sections],
            markdown=document.text,
            decision_model=decision_model,
        )
        if decision_model is None:  # a decision model makes no LLM call
            increment_llm_calls(1)

    resolved = resolve(
        profile=profile,
        document_type=document_type,
        criteria=list(criteria) if criteria is not None else None,
        guidelines_text=guidelines_text,
        editor_criteria=editor_criteria,
        patch_author=patch_author,
    )
    if resolved.criteria is None:
        # The one answer resolution defers, because it needs a model.
        assert guidelines_text is not None
        active = await extract_criteria_from_guidelines(guidelines_text, model=model)
    else:
        active = resolved.criteria
    active = [*active, *extra_criteria]
    if resolved.fit_warning:
        logger.warning("[review] %s", resolved.fit_warning)

    result = await review_text(
        document, model=model, sources=sources, criteria=active, depth=depth,
        max_gap_rounds=max_gap_rounds, max_input_chars=max_input_chars,
        max_output_tokens=max_output_tokens, brief=resolved.brief,
        thinking=thinking, progress=progress,
    )  # fmt: skip

    novelty_claims: list[NoveltyClaim] = []
    novelty_findings: list[Finding] = []
    not_assessed: list[str] = []
    if check_novelty:
        novelty_claims, novelty_findings, not_assessed = await _novelty(
            document, model=model, research=novelty_research
        )
    findings = [*result.findings, *novelty_findings, *extra_findings]

    edits: list[Any] = []
    declined: list[DeclinedFinding] = []
    if editor:
        edits, declined_by_editor = await run_editor(
            document.sections,
            criteria=resolved.editor_criteria,
            agent_model=model,
            findings=findings,
            brief=resolved.brief,
        )
        declined = [
            DeclinedFinding(
                criterion=d.criterion, issue=d.issue, why=d.why,
                section_id=d.section_id, finding_id=d.finding_id,
            )
            for d in declined_by_editor
        ]  # fmt: skip

    counters = current()
    metrics = result.metrics.model_copy(
        update={
            "llm_calls": result.metrics.llm_calls + (counters.llm_calls if counters else 0),
            "wall_seconds": round(time.monotonic() - start, 1),
            "investigated_findings_count": len(findings),
            "edits_count": len(edits),
        }
    )
    return result.model_copy(
        update={
            "summary": _summary(findings),
            "findings": findings,
            "failed_criteria": [*result.failed_criteria, *not_assessed],
            "edits": edits,
            "declined_findings": declined,
            "novelty_claims": novelty_claims,
            "novelty_checked": check_novelty,
            "reviewer_header": resolved.header,
            "document_type": document_type,
            "metrics": metrics,
        }
    )


async def _novelty(
    document: ReviewedDocument, *, model: str, research: NoveltyResearch | None
) -> tuple[list[NoveltyClaim], list[Finding], list[str]]:
    """The novelty check: list what the draft claims as new, search the literature
    for each claim, judge. Returns the claims, the findings for the claims the
    literature contradicts, and a line for each claim the check could not assess."""
    from ..pipeline.novelty import (
        flag_novelty_targets,
        judge_novelty,
        run_novelty_searches,
        verdicts_to_findings,
    )

    targets = await flag_novelty_targets(
        document.sections, document.text, agent_model=model
    )
    claims = [
        NoveltyClaim(
            claim_text=t.claim_text,
            short_summary=t.short_summary,
            why_load_bearing=t.why_load_bearing,
            section_id=t.origin_section_id or "",
        )
        for t in targets
    ]
    evidence = await run_novelty_searches(targets, agent_model=model, research=research)
    # A claim the check could not assess is not a novel one: name it, so the
    # reader can tell "novel" (silence) from "not assessed" (listed).
    not_assessed = [
        f"novelty: '{ev.target.short_summary[:60]}' not assessed ({ev.error[:200]})"
        for ev in evidence
        if ev.error is not None
    ]
    return claims, verdicts_to_findings(judge_novelty(evidence)), not_assessed
