"""Improve: the whole document goes through the one revise loop.

The sections are joined under their headings into one text; ``revise_document``
reviews it, rewrites it and gates the rewrite; the final text is split back into
the sections by the same headings. Nothing here calls a model itself.

What the loop is given beyond the text: the brief, the facts and the source
texts as its sources; the writer's marker rules as instructions; the brief's
word range as the target length; three counters a revision may not raise
(``missing_sections``, ``unknown_markers``, ``missing_must_include``); and the
compose checks that fail as findings of every round's review. A revision that
changes the set of section headings fails ``missing_sections``, so it is never
kept.

The text form of the loop turns each blank-line separated block into one
paragraph, so a list or a table written one item per line would be read as one
line. ``join_sections`` therefore puts a blank line between list items and
table rows, and ``split_sections`` takes them out again.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel

from andamentum.compose.bundle import Bundle, Section
from andamentum.whetstone import (
    Check,
    Finding,
    ReviewedDocument,
    ReviewResult,
    RevisionResult,
    RevisionSpec,
    reviewer_profile,
    review_document,
    revise_document,
    unmatched_numbers,
    unsupported_intervals,
)
from andamentum.whetstone import Source as TextSource

from .checks.deterministic import errors, run_deterministic_checks
from .evidence import stored_source_path
from .genres import Genre
from .log import ActionLog
from .render import MARKER_RE
from .schemas import (
    Brief,
    CheckResult,
    Fact,
    Improvement,
    Outline,
    Roles,
    RoundRecord,
    Source,
    StopReason,
)
from .steps import keep_figures

BLOCKING = ("major", "moderate")

RULES = """\
The text is one whole document: a title line, then one heading for each section. \
Keep the title and every section heading exactly as written, in the same order; \
do not add, remove, rename or reorder a heading, and do not write a heading \
inside a section.

Facts and markers. Each fact in the facts source has an id such as f12. Right \
after any sentence that relies on a fact, its marker stands as [[f12]] (several: \
[[f3]][[f7]]). Keep the markers of the sentences you keep, and give a marker only \
to a fact that is listed. Never state a specific (number, name, date, claim) that \
no source supports: write [TO FILL: what is needed] instead. Never type a \
citation yourself ("Smith (2020)", "(Smith, 2020)", "[3]"): a marker is the only \
way to cite, and the citation is made from it. Keep every figure line \
(an image line ending in {#fig:...}) as it is. Plain paragraphs, "- " bullets, \
"1. " numbered lists and pipe tables are allowed; keep each list item and each \
table row on a line of its own."""

_HEADING = re.compile(r"^(#{1,9})[ \t]+(.*\S)[ \t]*$")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_BULLET = re.compile(r"^\s{0,3}[-*+][ \t]+\S")
_NUMBERED = re.compile(r"^\s{0,3}\d{1,3}[.)][ \t]+\S")
_ROW = re.compile(r"^\s{0,3}\|")
_ESCAPED_START = re.compile(r"^\\(?=#{1,9}[ \t]|\||\\)")


# ---------------------------------------------------------------- the text form


def _kind(line: str) -> str:
    """``bullet``, ``numbered``, ``row`` or ``""`` for a line of a list or a table."""
    for kind, pattern in (("bullet", _BULLET), ("numbered", _NUMBERED), ("row", _ROW)):
        if pattern.match(line):
            return kind
    return ""


def _spread(body: str) -> str:
    """Put a blank line before every list item and table row that follows a line."""
    lines: list[str] = []
    for line in body.strip().splitlines():
        if _kind(line) and lines and lines[-1].strip():
            lines.append("")
        lines.append(line.rstrip())
    return "\n".join(lines)


def _gather(body: str) -> str:
    """The inverse of ``_spread``: lines that start like a heading or a table row
    lose the backslash the text form put in front, and blank lines between list
    items, and between table rows, go."""
    lines = [_ESCAPED_START.sub("", line) for line in body.strip().splitlines()]
    out: list[str] = []
    for index, line in enumerate(lines):
        if not line.strip():
            before = next((x for x in reversed(out) if x.strip()), "")
            after = next((x for x in lines[index + 1 :] if x.strip()), "")
            if _kind(before) and _kind(before) == _kind(after):
                continue
        out.append(line)
    return "\n".join(out).strip()


def join_sections(title: str, sections: Sequence[Section]) -> str:
    """The document as one text: the title, then each section under its heading."""
    parts = [f"# {title}"]
    for section in sorted(sections, key=lambda s: s.order):
        parts.append(f"## {section.title}")
        if section.body.strip():
            parts.append(_spread(section.body))
    return "\n\n".join(parts) + "\n"


class Split(BaseModel):
    """A joined text taken apart: each section's body and what did not fit."""

    bodies: dict[str, str]
    """Section id to body, for each section whose heading was found in its place."""
    problems: list[str]
    """Headings missing, moved, repeated, renamed or at another level, and headings
    that are none of the document's."""


def split_sections(text: str, *, title: str, sections: Sequence[Section]) -> Split:
    """Take *text* apart by the headings ``join_sections`` wrote.

    The headings are matched by their words, in order, at whatever level the text
    holds them: the loop's text form shifts every level by one. A heading that is
    not the next expected one stays in the body it stands in and is a problem.
    """
    ordered = sorted(sections, key=lambda s: s.order)
    expected = [("", title), *[(s.id, s.title) for s in ordered]]
    known = {t.casefold() for _, t in expected}
    problems: list[str] = []
    bodies: dict[str, list[str]] = {}
    pointer = 0
    current: str | None = None
    fenced = False
    levels: list[int] = []
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if match is None:
            if current is not None:
                bodies[current].append(line)
            continue
        level, words = len(match.group(1)), match.group(2).strip()
        if pointer < len(expected) and words.casefold() == expected[pointer][1].casefold():
            levels.append(level)
            section_id = expected[pointer][0]
            pointer += 1
            if len(levels) > 1 and (
                levels[-1] <= levels[0] or levels[-1] != levels[1]
            ):
                problems.append(f"heading level changed: {words}")
            current = section_id or None
            if current is not None:
                bodies[current] = []
            continue
        if words.casefold() in known:
            problems.append(f"heading out of order or repeated: {words}")
        else:
            problems.append(f"unexpected heading: {words}")
        if current is not None:
            bodies[current].append(line)
    problems += [f"missing heading: {t}" for _, t in expected[pointer:]]
    return Split(
        bodies={sid: _gather("\n".join(lines)) for sid, lines in bodies.items()},
        problems=problems,
    )


# ------------------------------------------------------------------- the inputs


def brief_text(brief: Brief, genre: Genre) -> str:
    """The brief as a source: what the document is for, who reads it, the rules."""
    lines = [
        f"DOCUMENT: {brief.title} ({genre.name})",
        f"TASK: {brief.task}",
        f"AUDIENCE: {brief.audience}",
        f"PURPOSE: {brief.purpose}",
        "KEY MESSAGES:",
        *[f"- {m}" for m in brief.key_messages],
        "MUST INCLUDE: " + ("; ".join(brief.must_include) or "nothing named"),
        "CONSTRAINTS: " + ("; ".join(brief.constraints) or "none"),
        f"WORD RANGE: {brief.word_range[0]} to {brief.word_range[1]}",
        f"STYLE: {genre.style_notes}",
        f"GUIDELINES: {brief.guidelines or 'none'}",
        "MARKERS: a marker such as [[f3]] after a sentence names the fact (in the "
        "facts source) that the sentence rests on. Markers are working notes: they "
        "are turned into citations, or removed, when the document is rendered, so "
        "they are no defect of the text.",
    ]
    return "\n".join(lines)


def facts_text(facts: Sequence[Fact]) -> str:
    return "\n".join(f'{f.id}: {f.statement}  (quote: "{f.quote}")' for f in facts)


def loop_sources(
    folder: Path,
    *,
    brief: Brief,
    genre: Genre,
    facts: Sequence[Fact],
    sources: Sequence[Source],
) -> list[TextSource]:
    """What the loop reads beside the text: the brief, the facts, each source text."""
    out = [TextSource("brief", brief_text(brief, genre))]
    if facts:
        out.append(TextSource("facts", facts_text(facts)))
    for source in sources:
        text = stored_source_path(folder, source).read_text(encoding="utf-8")
        out.append(TextSource(source.label or source.title, text))
    return out


# ------------------------------------------------------------------- the counters


def headings_check(title: str, sections: Sequence[Section]) -> Check:
    """Counts the headings that are not the document's, in its order."""

    def find(text: str, _sources: Sequence[TextSource]) -> list[str]:
        return split_sections(text, title=title, sections=sections).problems

    return Check("missing_sections", find)


def markers_check(facts: Sequence[Fact]) -> Check:
    """Counts ``[[fN]]`` markers that name no fact."""
    known = {f.id for f in facts}

    def find(text: str, _sources: Sequence[TextSource]) -> list[str]:
        return [f"[[{m}]]" for m in MARKER_RE.findall(text) if m not in known]

    return Check("unknown_markers", find)


def must_include_check(brief: Brief) -> Check:
    """Counts the items the brief says the text must name that it does not."""

    def find(text: str, _sources: Sequence[TextSource]) -> list[str]:
        folded = text.casefold()
        return [i for i in brief.must_include if i.casefold() not in folded]

    return Check("missing_must_include", find)


def counters(
    *, brief: Brief, facts: Sequence[Fact], title: str, sections: Sequence[Section]
) -> list[Check]:
    return [
        headings_check(title, sections),
        markers_check(facts),
        must_include_check(brief),
    ]


# ------------------------------------------------------------------- the checks


def _sections_of(text: str, *, title: str, sections: Sequence[Section]) -> list[Section]:
    """The sections as the text holds them (a section whose heading is gone is empty)."""
    split = split_sections(text, title=title, sections=sections)
    return [s.model_copy(update={"body": split.bodies.get(s.id, "")}) for s in sections]


def check_sections(
    sections: Sequence[Section],
    *,
    brief: Brief,
    genre: Genre,
    outline: Outline | None,
    facts: Sequence[Fact],
    sources: Sequence[TextSource],
) -> list[CheckResult]:
    """The deterministic checks of compose, plus the numbers and intervals of the
    text that no source backs (advisory)."""
    results = run_deterministic_checks(
        sections, brief=brief, genre=genre, outline=outline, facts=facts
    )
    text = "\n\n".join(s.body for s in sorted(sections, key=lambda s: s.order))
    for name, find in (("numbers", unmatched_numbers), ("intervals", unsupported_intervals)):
        items = find(text, sources)
        results.append(CheckResult(name=name, passed=not items, details=items))
    return results


def findings_from(results: Sequence[CheckResult]) -> list[Finding]:
    """The failed error-level checks as findings of the review, for the reviser."""
    return [
        Finding(
            title=check.name.replace("_", " "),
            severity="major",
            confidence="high",
            rationale=detail,
            source="deterministic",
            category=check.name,
        )
        for check in errors(results)
        for detail in (check.details or [check.name])
    ]


def finding_line(finding: Finding) -> str:
    return f"[{finding.severity}] {finding.title}: {finding.rationale}"


# ------------------------------------------------------------------------ Improve

_STOP: dict[str, StopReason] = {
    "condition_met": "goal_met",
    "no_gain": "no_progress",
    "cap_reached": "cap_reached",
    "unresolvable": "unresolvable",
}


def _rounds(result: RevisionResult) -> list[RoundRecord]:
    records: list[RoundRecord] = []
    for r in result.rounds:
        records.append(
            RoundRecord(
                round=r.round,
                findings=len(r.review.findings),
                blocking=sum(1 for f in r.review.findings if f.severity in BLOCKING),
                goal_met=r.condition_holds,
                reason=r.condition_reason,
                gate=(r.gate.reason if r.gate is not None else ""),
                gate_detail=(r.gate.detail if r.gate is not None else ""),
            )
        )
    return records


async def improve(
    bundle: Bundle,
    *,
    brief: Brief,
    genre: Genre,
    outline: Outline | None,
    facts: Sequence[Fact],
    sources: Sequence[Source],
    roles: Roles,
    max_rounds: int,
    log: ActionLog,
    progress: Callable[[str], None],
) -> Improvement:
    """Run the revise loop over the whole document and write back what it kept."""
    title = bundle.title
    sections = sorted(bundle.sections(), key=lambda s: s.order)
    text = join_sections(title, sections)
    text_sources = loop_sources(
        bundle.path, brief=brief, genre=genre, facts=facts, sources=sources
    )

    async def extra_findings(current: str) -> list[Finding]:
        found = _sections_of(current, title=title, sections=sections)
        return findings_from(
            check_sections(
                found,
                brief=brief,
                genre=genre,
                outline=outline,
                facts=facts,
                sources=text_sources,
            )
        )

    # A text is read as a path or a web address by ``revise_document``; the
    # document is opened from the markdown here, and cleaned up here.
    document = ReviewedDocument.from_markdown(text)
    try:
        result = await revise_document(
            document,
            model=roles.critic,
            sources=text_sources,
            spec=RevisionSpec(check="structure", max_rounds=max_rounds),
            reviewer=reviewer_profile(genre.reviewer) if genre.reviewer else None,
            document_type=genre.whetstone_document_type,
            confirm_own_draft=True,  # compose wrote the text from sources it admitted
            instructions=RULES,
            target_words=brief.word_range,
            judge_model=roles.judge,
            extra_findings=extra_findings,
            extra_checks=counters(
                brief=brief, facts=facts, title=title, sections=sections
            ),
            out=bundle.path / "reviews",
            progress=progress,
        )
    finally:
        document.cleanup()
    for r in result.rounds:
        log.call(
            node="Improve",
            role="critic",
            model=roles.critic,
            prompt="review_document",
            input_text=f"round {r.round}",
            output_text=f"{len(r.review.findings)} findings",
        )
        if r.gate is not None:
            log.call(
                node="Improve",
                role="drafter",
                model=roles.critic,
                prompt="revise_text",
                input_text=f"round {r.round}",
                output_text=r.gate.reason,
                input_tokens=r.revise_input_tokens,
                output_tokens=r.revise_output_tokens,
            )
            log.event(
                node="Improve",
                event="gate",
                round=r.round,
                kept=r.gate.kept,
                reason=r.gate.reason,
                detail=r.gate.detail,
            )

    changed = _write_back(
        bundle, result, title=title, sections=sections, progress=progress
    )
    final = Bundle.open(bundle.path).sections()
    checks = check_sections(
        final,
        brief=brief,
        genre=genre,
        outline=outline,
        facts=facts,
        sources=text_sources,
    )
    log.event(
        node="Improve",
        event="stop",
        stop=result.stop,
        reason=result.reason,
        rounds=len(result.rounds),
        kept=result.revisions_kept,
        changed=changed,
    )
    return Improvement(
        stop_reason=_STOP[result.stop],
        reason=result.reason,
        rounds=_rounds(result),
        changed_sections=changed,
        checks=checks,
        open_findings=[finding_line(f) for f in result.open_findings],
        left_for_authors=result.left_for_authors,
    )


def _write_back(
    bundle: Bundle,
    result: RevisionResult,
    *,
    title: str,
    sections: Sequence[Section],
    progress: Callable[[str], None],
) -> list[str]:
    """Write the sections the kept revisions changed. Returns their ids."""
    if result.text == result.first_text:
        return []
    first = split_sections(result.first_text, title=title, sections=sections)
    last = split_sections(result.text, title=title, sections=sections)
    if last.problems:  # the counter should have refused it; never write a half split
        raise ValueError(
            "the final text does not split into the document's sections: "
            + "; ".join(last.problems)
        )
    changed: list[str] = []
    for section in sections:
        new = last.bodies[section.id]
        if new == first.bodies.get(section.id, ""):
            continue
        current = bundle.section(section.id)
        body = keep_figures(section.body, new)
        bundle.write_section(
            section.id,
            body=body,
            expected_revision=current.revision,
            status="revised",
        )
        changed.append(section.id)
    progress(f"Improve: {len(changed)} section(s) changed")
    return changed


# ------------------------------------------------------------------------- Check


class Assessment(BaseModel):
    """One check of a finished document: the deterministic checks and one review."""

    checks: list[CheckResult]
    findings: list[Finding]
    goal_met: bool


async def assess(
    bundle: Bundle,
    *,
    brief: Brief,
    genre: Genre,
    outline: Outline | None,
    facts: Sequence[Fact],
    sources: Sequence[Source],
    roles: Roles,
    log: ActionLog,
) -> Assessment:
    """The deterministic checks plus one ``review_document``; nothing is revised.

    The goal holds when no error-level check failed and the review holds no
    major or moderate finding, the rule the loop stops on.
    """
    title = bundle.title
    sections = sorted(bundle.sections(), key=lambda s: s.order)
    text_sources = loop_sources(
        bundle.path, brief=brief, genre=genre, facts=facts, sources=sources
    )
    checks = check_sections(
        sections,
        brief=brief,
        genre=genre,
        outline=outline,
        facts=facts,
        sources=text_sources,
    )
    document = ReviewedDocument.from_markdown(join_sections(title, sections))
    try:
        review: ReviewResult = await review_document(
            document,
            model=roles.critic,
            sources=text_sources,
            reviewer=reviewer_profile(genre.reviewer) if genre.reviewer else None,
            document_type=genre.whetstone_document_type,
            confirm_own_draft=True,
            editor=False,
            extra_findings=findings_from(checks),
        )
    finally:
        document.cleanup()
    log.call(
        node="Check",
        role="critic",
        model=roles.critic,
        prompt="review_document",
        input_text=title,
        output_text=f"{len(review.findings)} findings",
    )
    blocking = [f for f in review.findings if f.severity in BLOCKING]
    return Assessment(checks=checks, findings=review.findings, goal_met=not blocking)
