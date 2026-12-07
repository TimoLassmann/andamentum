"""Numbers in a draft that are not in the inputs: a check in code, no model.

The check is deliberately forgiving about form and strict about value. A number
of the draft matches when some number of the inputs gives it:

- in any layout of the inputs: prose, CSV or TSV cells (a comma between digits
  is read both as a thousands separator and as a column break), quoted cells;
- after rounding to the decimal places the draft shows (up or down);
- as written, as a percentage of a proportion (x 100), as a proportion of a
  percentage (/ 100), or with a scale word (thousand, million, billion);
- in any scientific form: ``5.9e-08``, ``5.9 x 10^-8``, ``5.9×10⁻⁸``, ``10^-300``;
- with either sign.

Labels and counts of the text itself are not checked: years (1900 to 2100),
integers below 10, and a number after Table, Figure, Section, phase, version and
the like. A number the writer computed (a difference, a new ratio) is reported,
so the count is an upper bound on invented numbers, not a proof of one.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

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


def unmatched_numbers(draft: str, *, inputs: str) -> list[str]:
    """The numbers of *draft* that no number of *inputs* gives, as written."""
    known = known_values(inputs)
    return [
        n.written for n in numbers(draft) if not _skipped(n) and not _given(n, known)
    ]
