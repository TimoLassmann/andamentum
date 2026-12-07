"""The code checks of the gate: what a text holds that its sources do not back.

Every check has one shape (``Check``): a name and a function
``(text, sources) -> list[str]`` that returns the offending items as written.
The count is the length of that list. A revision whose count for any check is
higher than the count of the text before it is not kept. No model is called.

- ``unmatched_numbers``: numbers of the text that no number of the sources gives.
- ``unsupported_intervals``: an estimate with its interval, ``X (L-U)``, where
  no single line of a source holds all three values.
- ``placeholders``: ``[TO FILL ...]`` and ``[CITE ...]`` markers left in the text.

**Numbers.** The check is deliberately forgiving about form and strict about
value. A number of the text matches when some number of the sources gives it:

- in any layout of the sources: prose, CSV or TSV cells (a comma between digits
  is read both as a thousands separator and as a column break), quoted cells;
- after rounding to the decimal places the text shows (up or down);
- as written, as a percentage of a proportion (x 100), as a proportion of a
  percentage (/ 100), or with a scale word (thousand, million, billion);
- in any scientific form: ``5.9e-08``, ``5.9 x 10^-8``, ``5.9×10⁻⁸``, ``10^-300``;
- with either sign.

Labels and counts of the text itself are not checked: years (1900 to 2100),
integers below 10, and a number after Table, Figure, Section, phase, version and
the like. A number the writer computed (a difference, a new ratio) is reported,
so the count is an upper bound on invented numbers, not a proof of one.

**Intervals.** The forms read are ``X (L-U)``, ``X (L to U)``,
``X (95% CI L, U)`` and ``X [L, U]``, with any dash, with or without percent
signs, with ``CI`` or ``CrI`` and an optional level before the bounds. Each of
the three values is matched by the number rule above, and all three must be
found on one line of one source: a CSV row, a markdown table row and a line of
notes are each one line, so no table is parsed. Two things follow. A source
that spreads the three values over several lines (a pretty-printed JSON file)
supports no interval, and a source that is one long line (a minified JSON
file) supports any interval whose values it holds anywhere. And an estimate
with a unit between it and the bracket (``12.4 kg (10.1-14.2)``) is not read
as an interval.

**Placeholders.** One pattern, closed or not: a closed marker may be wrapped
over the lines of its paragraph, an unclosed one ends at the end of its line.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..sources import Source

_SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUPER_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+")
_MINUS = "-−–"
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}

_NUMBER_RE = re.compile(
    rf"(?<![\w.])(?:"
    # 10^-8 with no mantissa
    rf"(?P<bare>10\s*\^\s*\{{?(?P<bx>[{_MINUS}+]?\d+)\}}?)"
    rf"|(?P<m>\d{{1,3}}(?:[,  ]\d{{3}})+(?!\d)|\d+(?:\.\d+)?)"
    rf"(?:\s*[×x·]\s*10\s*\^\s*\{{?(?P<x>[{_MINUS}+]?\d+)\}}?|[eE](?P<e>[{_MINUS}+]?\d+))?"
    rf"(?:\s+(?P<w>thousand|million|billion)\b)?"
    rf")"
)
_LABEL_BEFORE = re.compile(
    r"(?:\b(?:Tables?|Fig(?:ure)?s?\.?|Sections?|Supplementary|Eq(?:uation)?\.?|"
    r"[Pp]hases?|[Ss]teps?|[Rr]ounds?|[Vv]ersions?|[Ll]evels?)|\bv)\s*$"
)


def _normalise(text: str) -> str:
    return _SUPER_RUN.sub(lambda m: "^" + m.group().translate(_SUPER), text)


def _exponent(raw: str) -> int:
    return int(re.sub(f"[{_MINUS}]", "-", raw))


@dataclass(frozen=True)
class Number:
    written: str
    value: float  # absolute value
    tolerance: float  # half a unit of the last place shown
    is_plain_integer: bool
    is_label: bool


def numbers(text: str) -> list[Number]:
    """Every number in *text*, with the precision it is written to."""
    text = _normalise(text)
    found: list[Number] = []
    for m in _NUMBER_RE.finditer(text):
        label = bool(_LABEL_BEFORE.search(text[max(0, m.start() - 24) : m.start()]))
        if m.group("bare"):
            exp = _exponent(m.group("bx"))
            value = 10.0**exp
            found.append(Number(m.group(0), value, value * 0.5, False, label))
            continue
        mantissa = re.sub(r"[,  ]", "", m.group("m"))
        places = len(mantissa.split(".")[1]) if "." in mantissa else 0
        unit = 10.0**-places
        value = float(mantissa)
        raw_exp = m.group("x") or m.group("e")
        if raw_exp is not None:
            factor = 10.0 ** _exponent(raw_exp)
            value, unit = value * factor, unit * factor
        if m.group("w"):
            factor = _SCALE[m.group("w")]
            value, unit = value * factor, unit * factor
        plain = places == 0 and raw_exp is None and not m.group("w")
        found.append(Number(m.group(0), abs(value), unit / 2, plain, label))
    return found


def _skipped(n: Number) -> bool:
    if n.is_label:
        return True
    return n.is_plain_integer and (n.value < 10 or 1900 <= n.value <= 2100)


def known_values(inputs: str) -> list[float]:
    """Every number of the inputs, read as prose and with commas as column breaks."""
    values = {n.value for n in numbers(inputs)}
    values |= {n.value for n in numbers(re.sub(r"(?<=\d),(?=\d)", " ", inputs))}
    return sorted(values)


def _given(n: Number, known: list[float]) -> bool:
    slack = n.tolerance + 1e-9 * max(1.0, n.value)
    for scale in (1.0, 100.0, 0.01):
        low = bisect.bisect_left(known, (n.value - slack) / scale)
        if low < len(known) and known[low] <= (n.value + slack) / scale:
            return True
    return False


def unmatched_numbers(text: str, sources: Sequence[Source]) -> list[str]:
    """The numbers of *text* that no number of *sources* gives, as written."""
    known = known_values("\n".join(s.text for s in sources))
    return [
        n.written for n in numbers(text) if not _skipped(n) and not _given(n, known)
    ]


# ── intervals ────────────────────────────────────────────────────────────

_VALUE = (
    rf"[{_MINUS}+]?(?:\d{{1,3}}(?:,\d{{3}})+(?!\d)|\d+)(?:\.\d+)?"
    rf"(?:[eE][{_MINUS}+]?\d+)?(?:\s?%)?"
)
_INTERVAL_RE = re.compile(
    rf"(?<![\w.])(?P<x>{_VALUE})\s*(?P<open>[(\[])\s*"
    # an optional level and name before the bounds: "95% CI", "95% CI:", "CrI,"
    rf"(?P<ci>(?:\d+(?:\.\d+)?\s?%\s*)?(?:CI|CrI|confidence\s+interval|"
    rf"credible\s+interval)\s*[:,=]?\s*)?"
    rf"(?P<low>{_VALUE})"
    rf"\s*(?P<sep>to|[{_MINUS}—,;])\s*"
    rf"(?P<high>{_VALUE})"
    rf"\s*(?:[)\]]|;)",
    re.IGNORECASE,
)


def _value(written: str) -> Number:
    return numbers(written.replace("%", ""))[0]


def _is_interval(m: re.Match[str], text: str) -> bool:
    if _LABEL_BEFORE.search(text[max(0, m.start() - 24) : m.start()]):
        return False  # "Table 2 (3-5)"
    if m.group("ci"):
        return True
    if m.group("sep") in {",", ";"} and m.group("open") == "(":
        return False  # "12 (3, 4)" is a list; a comma needs "CI" or square brackets
    if m.group("open") == "[":
        # "0.91 [3, 4]" is a numbered citation: two plain integers that do not
        # enclose the value before them.
        x, low, high = (_value(m.group(k)) for k in ("x", "low", "high"))
        if low.is_plain_integer and high.is_plain_integer:
            return low.value <= x.value <= high.value
    return True


def unsupported_intervals(text: str, sources: Sequence[Source]) -> list[str]:
    """The intervals of *text* whose three values no one source line holds, as written."""
    text = _normalise(text)
    rows = [
        known
        for source in sources
        for line in source.text.splitlines()
        if len(known := known_values(line)) >= 2
    ]
    found: list[str] = []
    for m in _INTERVAL_RE.finditer(text):
        if not _is_interval(m, text):
            continue
        values = [_value(m.group(k)) for k in ("x", "low", "high")]
        if not any(all(_given(v, row) for v in values) for row in rows):
            found.append(m.group(0).rstrip(";").rstrip())
    return found


# ── placeholders ─────────────────────────────────────────────────────────

# Closed inside its paragraph (a marker may be wrapped over lines), else open
# to the end of its line. Neither holds a "[", so a marker never swallows the
# next one.
_PLACEHOLDER_RE = re.compile(
    r"\[(?:TO FILL|CITE)\b(?:(?:(?!\r?\n[ \t]*\r?\n)[^\[\]]){0,300}?\]|[^\[\]\r\n]*)"
)


def placeholders(text: str, sources: Sequence[Source] = ()) -> list[str]:
    """The ``[TO FILL ...]`` and ``[CITE ...]`` markers of *text*, closed or not.

    *sources* is not read; it is there because every check has one shape.
    """
    return _PLACEHOLDER_RE.findall(text)


# ── the one shape ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Check:
    """One code check of the gate: the offending items of a text, as written."""

    name: str
    find: Callable[[str, Sequence[Source]], list[str]]


#: The checks every gate runs. A caller adds its own ``Check``s beside them.
CHECKS: tuple[Check, ...] = (
    Check("numbers", unmatched_numbers),
    Check("intervals", unsupported_intervals),
    Check("placeholders", placeholders),
)
