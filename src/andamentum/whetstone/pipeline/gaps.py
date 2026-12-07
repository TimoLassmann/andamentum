"""The gap re-examination loop — re-grounds the review in the real source.

Reviewing the digest alone is unsafe (a missed claim is invisible from inside
the representation). This bounded loop re-reads the ORIGINAL source to (a)
re-check existing findings' veracity against the text and (b) surface issues
the forward pass missed. Demand-routed and capped (the termination guarantee),
in the spirit of deep_research / epistemic lazy escalation.

Functions here; the graph nodes wrap them in Phase 5. Deterministic pieces
(coverage summary, loop control, verify) are separated from the agent pieces
(gap analysis, satisfy).
"""

from __future__ import annotations

import logging
from typing import Literal, cast

from pydantic import BaseModel, Field

from andamentum.core.agents import AgentDefinition, build_pydantic_ai_agent
from andamentum.core.models import resolve_model

from .checklist.model import DocumentModel
from .prompt_blocks import (
    ACTIONABILITY_BAR,
    FIX_FIELD,
    HEADLINE_FIELD,
    ISSUE_FIELD,
    QUOTE_FIELD,
    SEVERITY_RUBRIC,
    WRITING_RULES,
    split_fix,
)
from .recheck_question import RecheckShadow
from .review import Finding, Severity, make_anchor_validator, verify_findings

logger = logging.getLogger("andamentum.whetstone.pipeline")

_DEFAULT_CAP = 2

# Per-round demand cap. analyze_gaps may emit any number of demands;
# we truncate to this many before satisfying them. Structural ceiling
# on LLM calls in the loop: _DEFAULT_CAP rounds * _DEFAULT_PER_ROUND_DEMANDS
# demands per round = 6 calls. With both reexamine (full agent) and
# recheck (single-call) demands costing seconds each, this keeps the
# loop's wall-clock contribution bounded.
_DEFAULT_PER_ROUND_DEMANDS = 3


class Demand(BaseModel):
    """A pull request for more work, routed to its minimal satisfier."""

    kind: Literal["reexamine", "recheck"]
    detail: str = ""  # what to look for (reexamine) / why (recheck)
    target_section_id: str | None = None  # for reexamine
    finding_index: int | None = None  # for recheck (index into the numbered list shown)

    def signature(self) -> str:
        return f"{self.kind}|{self.target_section_id}|{self.finding_index}|{self.detail[:40]}"


class _DemandList(BaseModel):
    demands: list[Demand] = Field(default_factory=list)


class _Holds(BaseModel):
    holds: bool = Field(
        description="True if the finding is genuinely supported by the text."
    )
    reason: str = ""


class _ReexamineFinding(BaseModel):
    """The cascade's finding shape plus the criterion to file it under.

    The field descriptions are the cascade's own, from ``prompt_blocks``: a finding the gap loop adds reaches the author in the same
    margin as a cascade finding, and was once held to a lower bar there —
    no actionability rule, no severity rubric, a one-line issue field.
    """

    quote: str = Field(description=QUOTE_FIELD)
    issue: str = Field(description=ISSUE_FIELD)
    fix: str = Field(default="", description=FIX_FIELD)
    headline: str = Field(default="", description=HEADLINE_FIELD)
    severity: Severity = "moderate"
    criterion: str = Field(
        description="Which review criterion this problem falls under "
        "(use one of the names provided, verbatim)."
    )


class _ReexamineFindings(BaseModel):
    findings: list[_ReexamineFinding] = Field(default_factory=list)


def _snap_criterion(value: str, names: list[str]) -> str:
    """Map the agent's criterion onto the active set (case-insensitive) so a
    re-examined finding lands under a real criterion rather than a generic
    label. Falls back to the first criterion if nothing matches.

    With no active set there is nothing to snap to, and the finding gets the
    neutral label rather than a criterion name from somewhere else — a
    finding filed under a criterion nobody selected is a wrong answer that
    reads like a right one.
    """
    v = value.strip().lower()
    for n in names:
        if n.lower() == v:
            return n
    for n in names:
        if n.lower() in v or v in n.lower():
            return n
    return names[0] if names else "Gap"


# ── Deterministic: coverage summary + loop control ──────────────────────────


def coverage_summary(findings: list[Finding], model: DocumentModel) -> str:
    """Light reflection input: findings per criterion + which sections have any."""
    by_crit: dict[str, int] = {}
    for f in findings:
        by_crit[f.criterion] = by_crit.get(f.criterion, 0) + 1
    touched = {f.span.section_id for f in findings if f.span}
    crit_line = ", ".join(f"{k}:{v}" for k, v in sorted(by_crit.items())) or "(none)"
    untouched = [s.id for s in model.sections if s.id not in touched]
    return (
        f"findings by criterion: {crit_line}\n"
        f"sections with no finding yet: {', '.join(untouched) or '(none)'}"
    )


# ── Agents: gap analysis + satisfy ──────────────────────────────────────────

_GAP_PROMPT = """You are re-examining a review before it is finalised. Your job \
is NOT to re-list every section — it is to find what is worth a second look:
  • findings that should be re-checked against the real text (they may be wrong
    or overstated) → emit a "recheck" demand with the finding's index;
  • places the review likely MISSED something worth raising → emit a "reexamine"
    demand naming the section and what to look for.

Be sparing. Emit only high-value demands. If nothing needs a second look, emit
an empty list. Do NOT repeat demands already listed as previously requested."""


async def analyze_gaps(
    model: DocumentModel,
    findings: list[Finding],
    prior: set[str],
    *,
    agent_model: str,
) -> list[Demand]:
    defn = AgentDefinition(
        name="gap_analysis",
        prompt=_GAP_PROMPT,
        output_model=_DemandList,
        retries=2,
        output_retries=2,
    )
    agent = build_pydantic_ai_agent(defn, resolve_model(agent_model))
    numbered = (
        "\n".join(
            f"  [{i}] ({f.criterion}/{f.severity}) {f.issue} — quote: {f.quote!r}"
            for i, f in enumerate(findings)
        )
        or "  (no findings yet)"
    )
    gists = "\n".join(f"  - {g.section_id} {g.title}: {g.gist}" for g in model.gists)
    prior_block = "\n".join(f"  - {p}" for p in sorted(prior)) or "  (none)"
    result = await agent.run(
        f"CURRENT FINDINGS:\n{numbered}\n\n"
        f"COVERAGE:\n{coverage_summary(findings, model)}\n\n"
        f"SECTIONS:\n{gists}\n\n"
        f"PREVIOUSLY REQUESTED (do not repeat):\n{prior_block}\n\n"
        f"What is worth a second look?"
    )
    from ._metrics import bump_from_result

    bump_from_result(result)
    demands = cast(_DemandList, result.output).demands
    return [d for d in demands if d.signature() not in prior]


async def _satisfy_reexamine(
    demand: Demand,
    model: DocumentModel,
    *,
    agent_model: str,
    criterion_names: list[str],
    prior_findings: list[Finding] | None = None,
) -> list[Finding]:
    section = model.section_by_id(demand.target_section_id or "")
    if section is None:
        return []
    # output_retries=3 makes room for the anchor validator's two re-quote
    # attempts plus one reserve for pydantic-ai's own structured-output
    # coercion — matches the cascade's _build_agent.
    defn = AgentDefinition(
        name="reexamine",
        prompt=(
            "Re-read this section of the document and report any real problems "
            "matching the request. Quote VERBATIM (non-verbatim quotes are "
            "dropped). Classify each problem under one of the review criteria "
            "listed. Report nothing if there is no real problem.\n\n"
            "If the request points at a section that has already been reviewed "
            "and the PRIOR FINDINGS block lists issues there, do NOT re-raise "
            "those — only surface NEW issues the cascade missed. If everything "
            "worth flagging in this section is already in PRIOR FINDINGS, "
            "return an empty list.\n\n"
            f"{ACTIONABILITY_BAR}\n\n{WRITING_RULES}\n\n{SEVERITY_RUBRIC}"
        ),
        output_model=_ReexamineFindings,
        retries=2,
        output_retries=3,
    )
    agent = build_pydantic_ai_agent(defn, resolve_model(agent_model))

    # Attach the lock-and-refine anchor validator (same one the cascade
    # uses). Locked findings accumulate across retry attempts; on
    # exhaustion the accumulated lock is returned. verify_findings below
    # is the deterministic floor.
    agent.output_validator(make_anchor_validator(model.source, _ReexamineFindings))

    # PRIOR FINDINGS block: shows the model what the cascade already raised
    # (and what earlier gap rounds added), so it can focus on new issues
    # rather than re-flagging known ones. Format chosen for token economy
    # per audit 8B: criterion/severity/issue without quotes — the section
    # text is already in the prompt below, the model can re-anchor itself.
    prior_block = ""
    if prior_findings:
        prior_lines = "\n".join(
            f"  - [{f.criterion}/{f.severity}] {f.issue}" for f in prior_findings
        )
        prior_block = (
            f"\n\nPRIOR FINDINGS (already raised — do not re-list these):\n"
            f"{prior_lines}"
        )
    res = await agent.run(
        f"REQUEST: {demand.detail}\n\n"
        f"CRITERIA (classify each problem as one of these): "
        f"{', '.join(criterion_names)}{prior_block}\n\n"
        f"SECTION ({section.title}):\n{section.text}"
    )
    from ._metrics import bump_from_result

    bump_from_result(res)
    raw = cast(_ReexamineFindings, res.output).findings
    findings: list[Finding] = []
    for r in raw:
        issue, fix = split_fix(r.issue, r.fix)
        findings.append(
            Finding(
                criterion=_snap_criterion(r.criterion, criterion_names),
                issue=issue,
                quote=r.quote,
                severity=r.severity,
                headline=r.headline,
                fix=fix,
            )
        )
    return findings


def _recheck_target(
    demand: Demand, findings: list[Finding], model: DocumentModel
) -> tuple[Finding, str] | None:
    """The finding a recheck demand names and the text it is checked against
    (its section, else the whole source); None when the demand names none."""
    if demand.finding_index is None or not (0 <= demand.finding_index < len(findings)):
        return None
    f = findings[demand.finding_index]
    return f, _recheck_context(f, model)


def _recheck_context(f: Finding, model: DocumentModel) -> str:
    section = model.section_by_id(f.span.section_id) if f.span else None
    return section.text if section else model.source


async def _satisfy_recheck(
    demand: Demand, findings: list[Finding], model: DocumentModel, *, agent_model: str
) -> bool:
    """Re-verify a finding against its real section text. Returns True to KEEP."""
    target = _recheck_target(demand, findings, model)
    if target is None:
        return True
    f, context = target
    defn = AgentDefinition(
        name="recheck",
        prompt=(
            "Decide whether a review finding is genuinely supported by the "
            "document text shown. Answer holds=true only if the text really "
            "bears out the finding; otherwise holds=false."
        ),
        output_model=_Holds,
        retries=2,
        output_retries=2,
    )
    agent = build_pydantic_ai_agent(defn, resolve_model(agent_model))
    res = await agent.run(
        f"FINDING: {f.issue}\nQUOTE: {f.quote!r}\n\nDOCUMENT TEXT:\n{context}"
    )
    from ._metrics import bump_from_result

    bump_from_result(res)
    return bool(cast(_Holds, res.output).holds)


# ── Orchestration (the loop) ────────────────────────────────────────────────


async def gap_loop(
    model: DocumentModel,
    findings: list[Finding],
    *,
    agent_model: str,
    cap: int = _DEFAULT_CAP,
    per_round_demand_cap: int = _DEFAULT_PER_ROUND_DEMANDS,
    criterion_names: list[str] | None = None,
    shadow: RecheckShadow | None = None,
) -> list[Finding]:
    """Re-examine findings + surface misses against the source, bounded by *cap*
    rounds and *per_round_demand_cap* demands per round.

    *shadow* (default None: nothing is asked or written) records a decision
    model's answer to the recheck question beside each production recheck
    verdict, and, once the loop ends, alone for every remaining finding no
    recheck covered. It decides nothing: the returned findings are the same
    with or without it. A decision-model failure raises out of the loop.

    Timing instrumentation: each round logs start, demands fired, findings
    added, and wall-clock duration. The audit found no timing data was
    being emitted; the logs here let future audits see if the cap is the
    right number.
    """
    import time

    from ._metrics import increment_gap_rounds

    # The caller's own set, and nothing else. The predecessor fell back to the
    # academic criterion names whenever the list came in empty, so a run with
    # no criteria produced findings labelled "Story" — a criterion the caller
    # never selected, on a document that was never reviewed against it.
    names = list(criterion_names or [])
    current = list(findings)
    prior: set[str] = set()
    # Every finding the LLM recheck verdicted. The objects are kept, and compared
    # by identity: id() of a freed finding can be reused by a later one, and
    # Finding.id is short enough to repeat.
    rechecked: list[Finding] = []
    for round_idx in range(1, cap + 1):
        round_start = time.monotonic()
        increment_gap_rounds()
        try:
            demands = await analyze_gaps(model, current, prior, agent_model=agent_model)
        except Exception as exc:
            logger.warning("[gaps] round %d — analysis crashed: %s", round_idx, exc)
            break
        if not demands:
            logger.info(
                "[gaps] round %d — no demands, exiting (%.1fs)",
                round_idx,
                time.monotonic() - round_start,
            )
            break
        # Per-round cap. analyze_gaps' prompt says "Be sparing" but doesn't
        # enforce a number; truncate here so a chatty round can't dominate
        # the loop's wall-clock budget.
        if len(demands) > per_round_demand_cap:
            logger.info(
                "[gaps] round %d — %d demand(s) emitted, truncating to %d",
                round_idx,
                len(demands),
                per_round_demand_cap,
            )
            demands = demands[:per_round_demand_cap]
        else:
            logger.info("[gaps] round %d — %d demand(s)", round_idx, len(demands))
        for d in demands:
            prior.add(d.signature())
        drop_idxs: set[int] = set()
        new: list[Finding] = []
        for d in demands:
            verdict: tuple[Finding, str, bool] | None = None
            try:
                if d.kind == "reexamine":
                    # Pass the accumulated findings as prior context so the
                    # reexamine agent doesn't re-flag known issues
                    # (audit 8A found strong cross-run topical overlap on
                    # the same section issues). `new` is included: two
                    # demands in one round often point at the same section,
                    # and the second must see what the first just raised.
                    new += await _satisfy_reexamine(
                        d,
                        model,
                        agent_model=agent_model,
                        criterion_names=names,
                        prior_findings=current + new,
                    )
                elif d.kind == "recheck":
                    keep = await _satisfy_recheck(
                        d, current, model, agent_model=agent_model
                    )
                    if not keep and d.finding_index is not None:
                        drop_idxs.add(d.finding_index)
                    target = _recheck_target(d, current, model)
                    if target is not None:
                        verdict = (*target, keep)
            except Exception as exc:
                logger.warning("[gaps] satisfy crashed: %s", exc)
            # Outside the try above: a failing decision model must raise, not
            # be logged and skipped like a crashed satisfier.
            if shadow is not None and verdict is not None:
                finding, context, keep_verdict = verdict
                await shadow.note(
                    finding.issue, finding.quote, context, llm_keep=keep_verdict
                )
                rechecked.append(finding)
        current = [f for i, f in enumerate(current) if i not in drop_idxs]
        added_anchored = verify_findings(new, model)
        current += added_anchored
        logger.info(
            "[gaps] round %d — added %d finding(s), dropped %d, total %d (%.1fs)",
            round_idx,
            len(added_anchored),
            len(drop_idxs),
            len(current),
            time.monotonic() - round_start,
        )
    if shadow is not None:
        for finding in current:
            if not any(seen is finding for seen in rechecked):
                await shadow.note(
                    finding.issue,
                    finding.quote,
                    _recheck_context(finding, model),
                    llm_keep=None,
                )
    return current
