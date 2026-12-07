"""Grounding check: does each cited fact support the sentence that cites it?

One judge-role call per section whose content changed. Results are cached by
section content hash, so an unchanged section costs nothing on a later pass.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel

from andamentum.core.agents import run_agent_with_usage, thinking_settings
from andamentum.compose.bundle import Section

from ..claim_kinds import kind_lines
from ..log import ActionLog
from ..render import MARKER_RE
from ..schemas import JUDGE_THINKING, CheckResult, Fact

GROUNDING_INSTRUCTIONS = (
    "You check whether sentences are supported by the evidence they cite. "
    "You are given numbered sentences. Each lists the cited facts as an id, a "
    "statement and a verbatim quote from the source. A sentence is supported "
    "when the cited quotes state what the sentence claims, including any number, "
    "name, date or direction of change in it. A sentence is unsupported when a "
    "claim in it goes beyond the quotes, contradicts them, or the cited facts "
    "are about something else. Judge only the claims that rely on the cited "
    "facts. List only unsupported sentences; if all are supported, return an "
    "empty list. For each, give the marker (for example f3), the sentence, and "
    "a short reason."
)

# The labelling tie-break ("mixes kinds, pick interpretation") is not used here:
# in a support check it would let a result inside a judgement pass unchecked.
UNMARKED_INSTRUCTIONS = (
    "Some messages also list SENTENCES WITHOUT A MARKER, numbered u1, u2 and so "
    "on. These cite no evidence. Judge each by what kind of claim it makes:\n"
    f"{kind_lines()}\n"
    "A sentence that states a result or background in any part needs a marker, "
    "so it is unsupported without one. A sentence that is only method or "
    "interpretation needs no marker. List each unsupported unmarked sentence "
    "with the marker none."
)

UNMARKED = "none"


class Unsupported(BaseModel):
    marker: str
    sentence: str
    reason: str


class GroundingVerdict(BaseModel):
    unsupported: list[Unsupported]


def sentences(body: str) -> list[tuple[str, list[str]]]:
    """Every sentence of *body* with the fact ids it cites (none for an unmarked one).

    A marker belongs to the sentence before it: ``Sales rose. [[f3]]`` and
    ``Sales rose [[f3]].`` both attach f3 to "Sales rose". A full stop followed
    by a lower-case word does not end a sentence, so "e.g. the" stays whole.
    """
    pieces = [
        p for p in re.split(r"(?<=[.!?])\s+(?![a-z])|\n{2,}", body) if p and p.strip()
    ]
    merged: list[str] = []
    for piece in pieces:
        lead = re.match(r"\s*((?:\[\[f\d+\]\]\s*)+)", piece)
        if lead and merged:
            merged[-1] = f"{merged[-1]} {lead.group(1).strip()}"
            piece = piece[lead.end() :]
            if not piece.strip():
                continue
        merged.append(piece)
    out: list[tuple[str, list[str]]] = []
    for sentence in merged:
        ids = MARKER_RE.findall(sentence)
        clean = MARKER_RE.sub("", sentence)
        clean = re.sub(r"\s+", " ", clean).strip()
        clean = re.sub(r" ([.,;:!?])", r"\1", clean)
        out.append((clean, list(dict.fromkeys(ids))))
    return out


def cited_sentences(body: str) -> list[tuple[str, list[str]]]:
    """Sentences of *body* that carry markers, with the fact ids each cites."""
    return [(text, ids) for text, ids in sentences(body) if ids]


#: A placeholder the authors still have to fill: ``[TO FILL: what is needed]``.
PLACEHOLDER_RE = re.compile(r"\[TO FILL[^\]]*\]")


def unmarked_sentences(body: str) -> list[str]:
    """Sentences of *body* with no marker at all that could state a claim.

    Table rows and figure lines are dropped before splitting, so a lead-in line
    above a table is judged on its own. A placeholder is removed and the rest of
    its sentence is judged: a claim with a ``[TO FILL]`` beside it is still a
    claim (one writer added a placeholder to every sentence the judge had
    rejected, and all of them then passed). A sentence that is only a
    placeholder claims nothing and is not judged.
    """
    body = "\n".join(
        line for line in body.splitlines() if not line.lstrip().startswith(("|", "!["))
    )
    out: list[str] = []
    for text, ids in sentences(body):
        if ids:
            continue
        rest = re.sub(r"\s+", " ", PLACEHOLDER_RE.sub("", text)).strip()
        rest = re.sub(r" ([.,;:!?])", r"\1", rest)
        if re.search(r"[A-Za-z]{2}", rest):
            out.append(rest)
    return out


def _user_message(
    cited: Sequence[tuple[str, list[str]]],
    *,
    by_id: dict[str, Fact],
    unmarked: Sequence[str] = (),
) -> str:
    lines: list[str] = []
    for i, (sentence, ids) in enumerate(cited, 1):
        lines.append(f"{i}. {sentence}")
        for fact_id in ids:
            fact = by_id[fact_id]
            lines.append(f"   [{fact.id}] {fact.statement} | quote: {fact.quote}")
    if unmarked:
        lines.append("SENTENCES WITHOUT A MARKER:")
        lines += [f"u{i}. {sentence}" for i, sentence in enumerate(unmarked, 1)]
    return "\n".join(lines)


def _detail(item: Unsupported) -> str:
    label = "unmarked" if item.marker.strip().lower() == UNMARKED else item.marker
    return f"{label}: {item.sentence} ({item.reason})".strip()


async def check_grounding(
    sections: Sequence[Section],
    *,
    facts: Sequence[Fact],
    model: str,
    log: ActionLog,
    cache: dict[str, list[Unsupported]],
    require_support: bool,
) -> list[CheckResult]:
    """One ``grounding`` CheckResult per section that cites facts.

    With *require_support* (the genre cites its sources) a sentence with no
    marker is judged too: one that reports a result or states background is
    unsupported. Such a section is judged even when it cites nothing.

    *cache* maps a section's content hash to its verdict and is owned by the
    caller (the run state); an unchanged section is never judged twice.
    Sentences citing an id that is not a known fact are left to the
    deterministic ``fact_markers`` check. Sequential: one call at a time.
    """
    by_id = {f.id: f for f in facts}
    results: list[CheckResult] = []
    for section in sorted(sections, key=lambda s: s.order):
        cited = [
            (text, [i for i in ids if i in by_id])
            for text, ids in cited_sentences(section.body)
        ]
        cited = [(text, ids) for text, ids in cited if ids]
        unmarked = unmarked_sentences(section.body) if require_support else []
        if not cited and not unmarked:
            continue
        key = section.content_hash
        if key not in cache:
            message = _user_message(cited, by_id=by_id, unmarked=unmarked)
            instructions = GROUNDING_INSTRUCTIONS
            if unmarked:
                instructions = f"{instructions}\n\n{UNMARKED_INSTRUCTIONS}"
            verdict, usage = await run_agent_with_usage(
                model,
                instructions=instructions,
                output_type=GroundingVerdict,
                user_message=message,
                model_settings=thinking_settings(JUDGE_THINKING, model=model) or None,
            )
            log.call(
                node="Check",
                role="judge",
                model=model,
                prompt=instructions,
                input_text=message,
                output_text=verdict.model_dump_json(),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )
            cache[key] = list(verdict.unsupported)
        bad = cache[key]
        results.append(
            CheckResult(
                name="grounding",
                passed=not bad,
                details=[_detail(u) for u in bad],
                section_id=section.id,
            )
        )
    return results
