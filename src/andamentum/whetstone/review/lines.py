"""The line format the reviewer writes, and the code that reads it.

A finding is a block of ``key: value`` lines between ``FINDING`` and ``END``;
no finding is the single line ``NONE``. The repair and refute calls answer
one numbered line per finding. Everything here is pure code: no model, no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..errors import ReviewOutputError
from ..schemas import Finding

_SEVERITIES = ("major", "moderate", "minor")
_KEYS = ("severity", "criterion", "title", "quote", "source", "issue", "fix")
_DECORATION = re.compile(r"^[\s#*>\-`]+")
_BLOCK_START = re.compile(r"^finding\**\s*\d*\s*:?\**\s*$", re.IGNORECASE)
_BLOCK_END = re.compile(r"^end\**$", re.IGNORECASE)
_NONE = re.compile(r"^none\**\.?$", re.IGNORECASE)
_NUMBERED = re.compile(r"^[\s#*>\-`]*(\d+)[*`]*\s*[:.)][*`]*\s*(.*)$")
_QUOTE_MARKS = "\"'“”‘’"


def _key_line(extra_keys: tuple[str, ...]) -> re.Pattern[str]:
    keys = "|".join((*_KEYS, *extra_keys))
    return re.compile(rf"^({keys})[*`]*\s*:[*`]*\s*(.*)$", re.IGNORECASE)


@dataclass
class Draft:
    """One parsed block, before its quotes are looked up."""

    severity: str
    criterion: str
    title: str
    issue: str
    fix: str
    quotes: list[str] = field(default_factory=list)  # words of the document
    source_quotes: list[tuple[str, str]] = field(default_factory=list)  # (name, words)
    extra: dict[str, str] = field(default_factory=dict)  # the caller's extra keys


@dataclass
class Parsed:
    drafts: list[Draft]
    invalid: list[str]  # the raw text of each dropped block


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] in _QUOTE_MARKS and value[-1] in _QUOTE_MARKS:
        value = value[1:-1]
    return value.strip()


def _severity(value: str) -> str | None:
    words = re.sub(r"[\[\]()*`]", " ", value).split()
    word = words[0].lower().strip(".,:;") if words else ""
    return word if word in _SEVERITIES else None


def _draft(
    fields: list[tuple[str, str]],
    default_criterion: str,
    extra_keys: tuple[str, ...],
) -> Draft | None:
    one: dict[str, str] = {}
    quotes: list[str] = []
    sources: list[tuple[str, str]] = []
    for key, value in fields:
        if key == "quote":
            quotes.append(_unquote(value))
        elif key == "source":
            name, bar, words = value.partition("|")
            if bar:
                sources.append((name.strip(), _unquote(words)))
            else:
                quotes.append(_unquote(value))  # no name: a quote of the document
        else:
            one[key] = value.strip()
    severity = _severity(one.get("severity", "")) if "severity" in one else None
    if severity is None or not (one.get("issue") or one.get("title")):
        return None
    issue = one.get("issue", "")
    return Draft(
        severity=severity,
        criterion=one.get("criterion") or default_criterion,
        title=one.get("title") or issue[:80],
        issue=issue or one["title"],
        fix=one.get("fix", ""),
        quotes=[q for q in quotes if q],
        source_quotes=[(n, w) for n, w in sources if w],
        extra={k: one[k] for k in extra_keys if k in one},
    )


def parse_findings(
    text: str, *, criterion: str = "", extra_keys: tuple[str, ...] = ()
) -> Parsed:
    """Read the blocks of *text*.

    *criterion* names the criterion of a block that writes none. *extra_keys*
    are further ``key: value`` lines a caller's format has; their values come
    back in ``Draft.extra``. Raises ``ReviewOutputError`` when *text* holds
    neither a block nor ``NONE``.
    """
    key_line = _key_line(extra_keys)
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
    blocks: list[list[str]] = []
    current: list[str] | None = None
    saw_none = False
    for line in lines:
        bare = _DECORATION.sub("", line).strip()
        if _BLOCK_START.match(bare):
            current = []
            blocks.append(current)
        elif _BLOCK_END.match(bare):
            current = None
        elif current is not None:
            current.append(line)
        elif _NONE.match(bare):
            saw_none = True
    if not blocks and not saw_none:
        raise ReviewOutputError("the answer holds no FINDING block and no NONE line")
    drafts: list[Draft] = []
    invalid: list[str] = []
    for body in blocks:
        fields: list[tuple[str, str]] = []
        for line in body:
            match = key_line.match(_DECORATION.sub("", line).strip())
            if match:
                fields.append((match.group(1).lower(), match.group(2)))
            elif line.strip() and fields:
                key, value = fields[-1]
                fields[-1] = (key, f"{value} {line.strip()}")
        draft = _draft(fields, criterion, extra_keys)
        if draft is None:
            invalid.append("\n".join(body).strip())
        else:
            drafts.append(draft)
    return Parsed(drafts, invalid)


def format_findings(findings: list[Finding], *, numbered: bool = False) -> str:
    """*findings* in the format the model writes (a number heads each block)."""
    blocks = []
    for number, f in enumerate(findings, 1):
        rows = [f"FINDING {number}" if numbered else "FINDING"]
        rows += [
            f"severity: {f.severity}",
            f"criterion: {f.category}",
            f"title: {f.title}",
        ]
        for q in f.quotes:
            rows.append(
                f'quote: "{q.text}"'
                if not q.source
                else f'source: {q.source} | "{q.text}"'
            )
        rows += [f"issue: {f.rationale}", *([f"fix: {f.fix}"] if f.fix else []), "END"]
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


def parse_numbered(text: str) -> dict[int, list[str]]:
    """The lines of *text* that start ``<number>:``, by number (several may share one).

    Anything else is ignored.
    """
    answers: dict[int, list[str]] = {}
    for line in text.splitlines():
        match = _NUMBERED.match(line)
        if match:
            answers.setdefault(int(match.group(1)), []).append(match.group(2).strip())
    return answers


def quote_answer(value: str) -> tuple[str, str] | None:
    """A repair answer ``quote: "words"`` or ``source: NAME | "words"`` as (name, words).

    The name is ``""`` for the document; ``None`` for anything else (``DROP``).
    """
    key, _, rest = value.partition(":")
    key = key.strip().strip("*").lower()
    if key == "quote":
        return "", _unquote(rest)
    if key == "source":
        name, bar, words = rest.partition("|")
        return (name.strip(), _unquote(words)) if bar else ("", _unquote(rest))
    return None
