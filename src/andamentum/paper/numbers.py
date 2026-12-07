"""Numbers in a draft that are not in the inputs: a check in code, no model.

A number in the draft matches when some input number gives it after rounding to
the draft's decimal places, either as it is or times 100 (a proportion written
as a percentage). Integers below 10 and years (1900 to 2100) are not checked:
they count sections, phases and citations more often than they report results.
A number the writer computed (a difference, a ratio) also counts as unmatched,
so the count is an upper bound on invented numbers, not a proof of one.
"""

from __future__ import annotations

import math
import re

_MINUS = "-−–"
# 5×10−8, 5 x 10^-8, 1.2e-05, 20,097, 0.14, 92%
_NUMBER_RE = re.compile(
    rf"(?<![\w.])(?P<m>\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?)"
    rf"(?:\s*[×x]\s*10\^?\{{?(?P<x>[{_MINUS}+]?\d+)\}}?|[eE](?P<e>[{_MINUS}+]?\d+))?"
)


def _value(match: re.Match[str]) -> tuple[float, int]:
    """The value and the decimal places of the mantissa as written."""
    mantissa = match.group("m").replace(",", "")
    places = len(mantissa.split(".")[1]) if "." in mantissa else 0
    exponent = match.group("x") or match.group("e")
    value = float(mantissa)
    if exponent is not None:
        value *= 10.0 ** int(re.sub(f"[{_MINUS}]", "-", exponent))
    return value, places


def numbers(text: str) -> list[tuple[str, float, int]]:
    """Every number in *text*: (as written, value, decimal places)."""
    return [(m.group(0), *_value(m)) for m in _NUMBER_RE.finditer(text)]


def _checked(value: float, places: int, written: str) -> bool:
    if places == 0 and "e" not in written.lower() and "10" not in written[1:]:
        return not (value < 10 or 1900 <= value <= 2100)
    return True


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def unmatched_numbers(draft: str, *, inputs: str) -> list[str]:
    """The numbers of *draft* that no number in *inputs* gives, as written."""
    known = [value for _, value, _ in numbers(inputs)]
    missing: list[str] = []
    for written, value, places in numbers(draft):
        if not _checked(value, places, written):
            continue
        scientific = "e" in written.lower() or "×" in written or " x " in written
        if scientific:
            hit = any(math.isclose(value, k, rel_tol=0.051) for k in known)
        else:
            hit = any(
                _same(round(k, places), value) or _same(round(k * 100, places), value)
                for k in known
            )
        if not hit:
            missing.append(written)
    return missing
