"""The checklist run — quota-driven defect extraction over the whole document.

No graph and no loop. The part of the cost this mode owns is known from the bank
alone: one plain-text call per probe (one per probe and piece when the text and
the sources do not fit one call), each reading the WHOLE document and every
source, plus one repair call for the presence findings whose quote was not
found, and one classifier call when the caller asks for ``document_type="auto"``
(which is what the command line passes). Review mode cannot promise that, and it
is the reason this mode exists beside it.

The run is the reviewer's own parts with a small seam for what a probe needs and
a criterion does not: the context and the material block, the line parser (two
extra keys), the quote check and its repair call, and ``run_text``. A probe call
that is cut, unreadable or fails marks that probe ``not run`` and the run goes
on.

**Three things the review does are deliberately absent here. Do not add them
back.**

merging
    The review merges duplicate findings in code, which is right when the
    deliverable is a readable list of comments. Here the fixed slot structure IS
    the deliverable: a merger makes per-probe counts wobble between runs of an
    unchanged document and destroys the comparability the mode is built for. A
    passage that more than one check landed on is worth reading first —
    :func:`.corroborate.corroborate` records that as ``corroborated_by`` and keeps
    both findings.

gap rounds and refute calls
    Demand-driven: whether a round fires at all depends on what the first pass
    happened to return, so two runs of an unchanged document cost differently.
    Predictability is the product. For the same reason there is no ``depth``.

a written summary
    The summary is :func:`~.summary.coverage_table`, computed from the bank and
    the verified findings. The same findings produce byte-identical summaries,
    which is what makes ``diff`` a usable review tool here. What it will not do is
    round a bad run up to a clean one: a probe that failed reads ``not run``, and a
    probe whose findings were all discarded reads ``0 (n unverifiable)``, never a
    bare ``0``.

Entry points: :func:`run_checklist` (already-harvested markdown) and
:func:`checklist_document` (a path or URL, harvested first).
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import ValidationError

from ....core.agents import gather_llm, llm_concurrency
from ...review.context import ReviewInput, split_input
from ...review.lines import Draft, Parsed, parse_findings
from ...review.quotes import anchor, repair
from ...schemas import Finding, ReviewMetrics, ReviewResult
from ...sources import Source
from ..model import Section
from ..sectionize import sectionize
from .build_result import build_checklist_result
from .corroborate import corroborate
from .probes import Probe, ProbeFinding, normalise_tag
from .prompts import instructions_for, probe_prompt
from .verify import verify_absences

if TYPE_CHECKING:
    from andamentum.core.decisions import DecisionModel

    from ...reviewed_document import ReviewedDocument
    from ..reviewers import ReviewerProfile

logger = logging.getLogger("andamentum.whetstone.pipeline")

# The limits of one call. The checklist exposes no argument for them: a probe's
# answer is a few blocks, and a text longer than this is read in pieces.
_MAX_INPUT_CHARS = 400_000
_MAX_OUTPUT_TOKENS = 32_000

_TERM_SEPARATORS = re.compile(r"[|;,]")


@dataclass
class ProbeRun:
    """What the probe calls produced, before the absence rule and cross-linking."""

    findings: list[ProbeFinding] = field(default_factory=list)  # bank order
    failed: list[str] = field(default_factory=list)  # probes that checked nothing
    unverifiable: Counter[str] = field(default_factory=Counter)  # dropped, by probe


def _extra_keys(probe: Probe) -> tuple[str, ...]:
    keys = ("missing", "terms") if probe.shape == "absence" else ()
    return (*keys, "tag") if probe.tags else keys


async def _ask(ctx: ReviewInput, probe: Probe, piece: int) -> Parsed | None:
    """One probe call over one piece. ``None`` when it was cut, unreadable or failed."""
    try:
        text = await ctx.ask(
            probe_prompt(ctx, piece, probe), instructions=instructions_for(probe.shape)
        )
        return parse_findings(text, criterion=probe.id, extra_keys=_extra_keys(probe))
    except Exception as exc:  # noqa: BLE001 - one probe failing must not end the run
        ctx.note(f"call failed ({probe.id}): {type(exc).__name__}: {exc}")
        return None


def _absence(probe: Probe, draft: Draft) -> ProbeFinding | None:
    """The absence finding of *draft*, or ``None`` when it names nothing or no terms."""
    terms = tuple(
        t.strip()
        for t in _TERM_SEPARATORS.split(draft.extra.get("terms", ""))
        if t.strip()
    )
    try:
        return ProbeFinding(
            probe_id=probe.id,
            issue=draft.issue,
            severity=draft.severity,  # type: ignore[arg-type]
            fix=draft.fix,
            tag=normalise_tag(draft.extra.get("tag", ""), probe.tags),
            missing_item=draft.extra.get("missing", "").strip(),
            search_terms=terms,
        )
    except ValidationError:
        return None


async def run_probes(ctx: ReviewInput, probes: Sequence[Probe]) -> ProbeRun:
    """Run the bank: one call per probe and piece, then the quote check.

    Probes are independent: nothing from one probe's answer reaches another's
    prompt. That looks like a missing feature; it is the feature — a probe's
    output must depend only on the document and the probe, or the same bank run
    twice stops producing the same table. The calls run at the model's
    concurrency (one at a time for a local model).

    A presence finding keeps the quotes that were found; the ones with none go
    to the reviewer's one repair call, and what it cannot anchor is dropped and
    counted against its probe. An absence finding is returned unchecked: the
    caller applies :func:`.verify.verify_absences`.
    """
    pairs = [(p, i) for p in probes for i in range(len(ctx.pieces))]
    answers = await gather_llm(
        [_ask(ctx, p, i) for p, i in pairs], concurrency=llm_concurrency(ctx.model)
    )
    run = ProbeRun()
    failed = {p.id for (p, _), a in zip(pairs, answers) if a is None}
    run.failed = [p.id for p in probes if p.id in failed]

    presence: list[Finding] = []
    origin: dict[str, tuple[Probe, Draft]] = {}
    absences: list[ProbeFinding] = []
    for (probe, piece), parsed in zip(pairs, answers):
        if parsed is None or probe.id in failed:
            continue
        for raw in parsed.invalid:
            ctx.note(f"dropped, invalid block ({probe.id}): {raw[:200]}")
        run.unverifiable[probe.id] += len(parsed.invalid)
        if probe.shape == "presence":
            found = anchor(ctx, parsed.drafts, piece=piece)
            origin.update({f.id: (probe, d) for d, f in zip(parsed.drafts, found)})
            presence.extend(found)
            continue
        for draft in parsed.drafts:
            finding = _absence(probe, draft)
            if finding is None:
                ctx.note(
                    f"dropped, no missing item or terms ({probe.id}): {draft.issue[:200]}"
                )
                run.unverifiable[probe.id] += 1
            else:
                absences.append(finding)

    kept = {f.id for f in await repair(ctx, presence)}
    by_probe: dict[str, list[ProbeFinding]] = {p.id: [] for p in probes}
    for f in presence:
        probe, draft = origin[f.id]
        if f.id not in kept:
            run.unverifiable[probe.id] += 1
            continue
        by_probe[probe.id].append(
            ProbeFinding(
                probe_id=probe.id,
                issue=f.rationale,
                severity=f.severity,
                fix=f.fix,
                tag=normalise_tag(draft.extra.get("tag", ""), probe.tags),
                quotes=tuple(f.quotes),
            )
        )
    for a in absences:
        by_probe[a.probe_id].append(a)
    run.findings = [f for p in probes for f in by_probe[p.id]]
    return run


async def run_checklist(
    markdown: str,
    *,
    model: str,
    sources: Sequence[Source] = (),
    sections: list[Section] | None = None,
    confidentiality_text: str | None = None,
    document_type: str = "auto",
    probes: list[Probe] | None = None,
    confirm_own_draft: bool = False,
    reviewer: "ReviewerProfile | None" = None,
    patch_author: str | None = None,
    decision_model: "DecisionModel | None" = None,
) -> ReviewResult:
    """Run the checklist bank over already-harvested markdown.

    Returns a `ReviewResult` the existing renderers consume unchanged. Its
    ``summary`` is the deterministic coverage table rather than synthesised
    prose, and every finding carries ``source="checklist"`` plus the probe id
    in ``category``.

    Parameters
    ----------
    markdown:
        Pre-harvested document body (use `harvest.extract` to get this from a
        PDF / DOCX / URL, or call :func:`checklist_document`).
    model:
        pydantic-ai model id (e.g. "openai:gpt-5.4-nano",
        "ollama:gemma4:31b").
    sources:
        Texts the document was written from (a table, notes, a brief). Every
        probe call reads all of them and a finding may quote one; the absence
        rule still searches the document only. The sources alone longer than
        one call raise ``InputTooLongError``.
    sections:
        Pre-resolved sections, when the caller knows the document's structure.
        A Word document declares its headings in their paragraph styles, which
        the ``#``-line sectioniser cannot see; see
        :func:`~andamentum.whetstone.reviewed_document.open_source`.
    confidentiality_text:
        What the marker scan reads, when that is more than the reviewed text —
        a Word document's running headers and footnotes are outside the body
        projection, and a "CONFIDENTIAL" stamp usually lives in a header.
    document_type:
        Selects the probe bank via :func:`~.bank.probe_bank_for`. Defaults to
        ``"auto"``, the same as review mode and the command line: a one-shot
        classifier picks the bank (one extra call, counted in the metrics).
        Pass a type such as ``"general"`` to skip the classifier and keep the
        cost fixed. Ignored when *probes* is given.
    probes:
        An explicit bank, bypassing document-type routing entirely. This is the
        supported way to run a house checklist: the machinery is fixed and the
        probe list is data (see :mod:`.bank`).
    reviewer:
        The reviewer profile whose probe selection and stance this run uses
        (see :mod:`..reviewers`). ``None`` means the default reviewer, which
        selects no probes of its own and therefore leaves the document-type
        bank in place. A profile holds probe **ids**, and the same id names a
        differently-worded probe on different document types, so the profile is
        resolved here rather than by the caller: the type has to be known first.
    patch_author:
        The tracked-change author the caller will render with, recorded in the
        reviewer header so the report names the same author the ``.docx`` will
        carry. It configures nothing else.
    decision_model:
        An opened ``core.decisions.DecisionModel`` that may answer the
        document-type question under ``document_type="auto"`` before the LLM
        classifier is asked, instead of the LLM classifier. ``None`` leaves the run
        as it was.
    confirm_own_draft:
        Bypasses the confidentiality-marker tripwire. Checklist mode gets the
        same gate review mode has and for the same reason — the tool is for
        drafts you wrote — but NOT panel mode's mandatory authorship
        affirmation, which exists because panel output is shaped like a journal
        peer-review report and checklist output is not. The check runs BEFORE
        any LLM call.
    """
    if not confirm_own_draft:
        from ..._confidentiality import check_confidentiality

        check_confidentiality(
            markdown if confidentiality_text is None else confidentiality_text
        )

    start = time.monotonic()
    # Per-run counters live in a contextvar; the classifier call is counted
    # there because it does not go through the context's own counter.
    from .._metrics import current, increment_llm_calls, start_run

    start_run()

    from ..reviewers import DEFAULT_PROFILE, may_misfit, resolve

    profile = reviewer if reviewer is not None else DEFAULT_PROFILE
    sections = list(sections) if sections else sectionize(markdown)

    # Only classify when the answer is consumed. Two things consume it: the
    # bank — whether it comes from the document type or from the profile's
    # probe ids, both of which need the type — and the fit check, but only for
    # a reviewer some document type could fail.
    if document_type == "auto" and (probes is None or may_misfit(profile=profile)):
        from ..._document_type import classify

        document_type = await classify(
            model=model,
            section_titles=[s.title for s in sections],
            markdown=markdown,
            decision_model=decision_model,
        )
        if decision_model is None:  # a decision model makes no LLM call
            increment_llm_calls(1)

    resolved = resolve(
        profile=profile,
        document_type=document_type,
        probes=probes,
        patch_author=patch_author,
    )
    if resolved.fit_warning:
        # The run proceeds; the same line goes into the report header. See
        # ``reviewers.fits`` for why a miss is not a refusal.
        logger.warning("[checklist] %s", resolved.fit_warning)
    bank = resolved.probes
    if not bank:
        logger.warning(
            "[checklist] probe bank is empty — nothing will be checked and the "
            "coverage table will have no rows"
        )

    pieces, block = split_input(markdown, sources, max_input_chars=_MAX_INPUT_CHARS)
    ctx = ReviewInput(
        model=model,
        sections=sections,
        pieces=pieces,
        sources=list(sources),
        sources_text=block,
        criteria=[],
        max_output_tokens=_MAX_OUTPUT_TOKENS,
        brief=resolved.brief,
        progress=lambda line: logger.info("[checklist] %s", line),
    )
    run = await run_probes(ctx, bank) if bank else ProbeRun()
    logger.info("[checklist] %d probe(s) ran, %d failed", len(bank), len(run.failed))

    findings, refuted = verify_absences(run.findings, text=markdown)
    unverifiable = run.unverifiable + Counter(refuted)
    findings = corroborate(findings)
    counters = current()
    result = build_checklist_result(
        sections,
        findings,
        bank,
        failed_probe_ids=run.failed,
        unverifiable_counts=dict(unverifiable),
        metrics=ReviewMetrics(
            llm_calls=ctx.requests + (counters.llm_calls if counters else 0),
            wall_seconds=round(time.monotonic() - start, 1),
            quotes_unanchored=ctx.unanchored,
            quotes_repaired=ctx.repaired,
            quotes_dropped=ctx.dropped,
        ),
    )
    # Assigned rather than threaded through build_checklist_result: which
    # reviewer ran is configuration, not a property of the coverage table.
    result.reviewer_header = resolved.header
    if ctx.failed_steps:
        # A cut repair call dropped the findings that needed it; they are counted
        # against their probes in the table, and the result says so too.
        reason = (
            f"the {', '.join(ctx.failed_steps)} call was cut; its findings were dropped"
        )
        result.degraded = True
        result.degraded_reason = (
            f"{result.degraded_reason}; {reason}" if result.degraded_reason else reason
        )
    return result


async def checklist_document(
    source: "str | ReviewedDocument",
    *,
    model: str,
    sources: Sequence[Source] = (),
    document_type: str = "auto",
    probes: list[Probe] | None = None,
    confirm_own_draft: bool = False,
    reviewer: "ReviewerProfile | None" = None,
    patch_author: str | None = None,
    decision_model: "DecisionModel | None" = None,
) -> ReviewResult:
    """Checklist entry from a path / URL / markdown blob, or an open document.

    Thin wrapper over :func:`run_checklist`; see it for argument semantics.
    Source resolution is
    :func:`~andamentum.whetstone.reviewed_document.open_source`, shared with
    review mode, so a ``.docx`` is sectionised by its own heading styles here
    too and a missing path loud-fails identically.
    """
    from ...reviewed_document import ReviewedDocument as _Opened
    from ...reviewed_document import open_source

    owned = not isinstance(source, _Opened)
    document = await open_source(source) if owned else source
    assert isinstance(document, _Opened)
    try:
        return await run_checklist(
            document.text,
            model=model,
            sources=sources,
            sections=document.sections,
            confidentiality_text=document.confidentiality_text,
            document_type=document_type,
            probes=probes,
            confirm_own_draft=confirm_own_draft,
            reviewer=reviewer,
            patch_author=patch_author,
            decision_model=decision_model,
        )
    finally:
        if owned:
            document.cleanup()
