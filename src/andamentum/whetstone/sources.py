"""Sources: the texts a document is written from and checked against.

A ``Source`` is a name and a text: a result table, the authors' notes, a
brief. The reviewer, the reviser and the judge read the same block
(``sources_block``); the code checks of the gate (``revise/checks.py``) read
the texts directly. A source has no kind: the name says what the file is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str  # e.g. ``results/coverage.csv``
    text: str


def sources_block(sources: Sequence[Source]) -> str:
    """The prompt text for *sources*: each whole, under its name; ``""`` for none.

    A source may hold headings, code fences and tables of its own, so each one
    sits between a ``<source name="...">`` line and a ``</source>`` line and
    not under a heading.
    """
    return "\n\n".join(
        f'<source name="{s.name}">\n{s.text.strip()}\n</source>' for s in sources
    )
