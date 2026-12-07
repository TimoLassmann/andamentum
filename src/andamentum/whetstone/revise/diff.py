"""The difference between a Word file's text and a rewrite of it, as edits.

A reviser gets the whole document as text (:mod:`.word_text`) and returns the
whole text again. This module turns the two texts into the review's ``Edit``
type, in the coordinates of the reviewed text, so that the existing
tracked-change code can write them.

What one ``Edit`` can say, as the tracked-change code reads it:

* **A changed paragraph** is one edit over the paragraph. Only the changed
  words are marked; the other words keep their formatting.
* **A new paragraph** cannot be an edit of its own, because an edit must cover
  at least one character. It is added to the edit of a neighbour:
  ``P`` becomes ``P\\nNEW``. The new paragraph gets the neighbour's paragraph
  style, so a neighbour of the same kind is chosen (a body paragraph for a
  body paragraph).
* **A deleted paragraph** is an edit to empty text over the paragraph and the
  paragraph break after it. Without the break an empty paragraph would stay.
  The break is left alone when no paragraph follows, or when a table follows.
* **A table** is compared cell by cell when the rewrite has the same rows and
  cells. A table that is added, removed or changes shape cannot be written
  as edits.
* **A heading** is paired with the heading at the same place in the rewrite.
  A new heading, a changed level and a heading turned into a paragraph need
  a change of paragraph style, which an edit does not carry.

Whatever could not be written is listed in ``WordDiff.unhandled``. The edits
never claim more than they do.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Sequence

from andamentum.core.text_match import fold_typography

from ..schemas import Edit
from .word_text import CELL_PARAGRAPH_BREAK, Block, WordText, parse_word_text


@dataclass(frozen=True)
class WordDiff:
    """The edits that turn the document into the rewrite, and what is missing."""

    edits: list[Edit]
    unhandled: list[str] = field(default_factory=list)
    """Changes of the rewrite that the edits do not make, one line each."""


def diff_word_text(before: WordText, after: str) -> WordDiff:
    """Edits that turn *before* into the rewritten text *after*.

    Offsets are positions in ``before.projection``. The edits do not overlap.
    """
    return _Diff(before, parse_word_text(after)).run()


def _key(block: Block) -> tuple:
    if block.kind == "table":
        return ("table", tuple(tuple(_fold(c.text) for c in row) for row in block.rows))
    return (block.kind, block.level, _fold(block.text))


def _fold(text: str) -> str:
    return fold_typography(text.strip())


def _short(text: str) -> str:
    text = text.strip()
    return text if len(text) <= 60 else text[:57] + "..."


class _Diff:
    def __init__(self, before: WordText, new: Sequence[Block]) -> None:
        self.source = before.projection
        self.old = before.blocks
        self.new = new
        self.unhandled: list[str] = []
        # Per old block: its new text, and new paragraphs to put before and
        # after it. One edit is built from the three, so that a new paragraph
        # and a change to its neighbour never make two overlapping edits.
        self.replaced: dict[int, str] = {}
        self.before: dict[int, list[str]] = {}
        self.after: dict[int, list[str]] = {}
        # (start, end, new text, title) for edits over several paragraphs
        # and over table cells.
        self.spans: list[tuple[int, int, str, str]] = []

    def run(self) -> WordDiff:
        matcher = difflib.SequenceMatcher(
            None,
            [_key(block) for block in self.old],
            [_key(block) for block in self.new],
            autojunk=False,
        )
        for kind, i1, i2, j1, j2 in matcher.get_opcodes():
            if kind != "equal":
                self._segment(i1, i2, j1, j2)

        for index in sorted(set(self.replaced) | set(self.before) | set(self.after)):
            block = self.old[index]
            lines = [
                *self.before.get(index, []),
                self.replaced.get(index, block.text),
                *self.after.get(index, []),
            ]
            added = len(lines) - 1
            if index in self.replaced:
                title = "Paragraph changed" + (
                    f", {added} added beside it" if added else ""
                )
            else:
                title = f"{added} paragraph(s) added"
            self.spans.append((block.start, block.end, "\n".join(lines), title))

        edits = [
            Edit(
                title=title,
                rationale="From the rewrite of the whole document.",
                section_id="",
                char_start=start,
                char_end=end,
                original_text=self.source[start:end],
                new_text=new_text,
            )
            for start, end, new_text, title in sorted(self.spans)
        ]
        return WordDiff(edits=edits, unhandled=self.unhandled)

    # ── one changed stretch: old[i1:i2] becomes new[j1:j2] ──────────────

    def _segment(self, i1: int, i2: int, j1: int, j2: int) -> None:
        """Cut the stretch at its tables, then at its headings, then compare."""
        for anchor in ("table", "heading"):
            old_at = [i for i in range(i1, i2) if self.old[i].kind == anchor]
            new_at = [j for j in range(j1, j2) if self.new[j].kind == anchor]
            if not old_at and not new_at:
                continue
            if len(old_at) != len(new_at):
                if anchor == "table":
                    self.unhandled.append(
                        f"tables: the rewrite has {len(new_at)} where the document "
                        f"has {len(old_at)}; this stretch of {i2 - i1} block(s) "
                        f"is left as it is"
                    )
                    return
                if j1 == j2:
                    break  # the whole stretch is deleted, headings and all
                self.unhandled.append(
                    f"headings: the rewrite has {len(new_at)} where the document "
                    f"has {len(old_at)}; the text is changed, but each paragraph "
                    f"keeps the style it has in the document"
                )
                break
            i, j = i1, j1
            for a, b in zip(old_at, new_at):
                self._segment(i, a, j, b)
                if anchor == "table":
                    self._table(a, b)
                else:
                    self._heading(a, b)
                i, j = a + 1, b + 1
            self._segment(i, i2, j, j2)
            return
        self._paragraphs(i1, i2, j1, j2)

    def _heading(self, a: int, b: int) -> None:
        old, new = self.old[a], self.new[b]
        if old.level != new.level:
            self.unhandled.append(
                f"heading level: {_short(old.text)!r} stays at level {old.level} "
                f"(the rewrite has level {new.level})"
            )
        if _fold(old.text) != _fold(new.text):
            self.replaced[a] = _keep_edges(old.text, new.text)

    def _table(self, a: int, b: int) -> None:
        old, new = self.old[a], self.new[b]
        if [len(row) for row in old.rows] != [len(row) for row in new.rows]:
            self.unhandled.append(
                "table shape: the rewrite has other rows or cells; the table "
                "is left as it is"
            )
            return
        for old_row, new_row in zip(old.rows, new.rows):
            for old_cell, new_cell in zip(old_row, new_row):
                if _fold(old_cell.text) == _fold(new_cell.text):
                    continue
                filled = [(s, e) for s, e in old_cell.spans if e > s]
                if len(filled) != 1 or CELL_PARAGRAPH_BREAK in new_cell.text:
                    self.unhandled.append(
                        f"table cell {_short(old_cell.text)!r}: only a cell with "
                        f"one paragraph of text can be changed"
                    )
                    continue
                if not new_cell.text.strip():
                    self.unhandled.append(
                        f"table cell {_short(old_cell.text)!r}: not emptied"
                    )
                    continue
                start, end = filled[0]
                self.spans.append(
                    (
                        start,
                        end,
                        _keep_edges(self.source[start:end], new_cell.text),
                        "Table cell changed",
                    )
                )

    def _paragraphs(self, i1: int, i2: int, j1: int, j2: int) -> None:
        """A stretch with no table, and with headings only when unpaired."""
        old, new = self.old[i1:i2], self.new[j1:j2]
        if not old and not new:
            return
        if not old:
            self._insert(i1, new)
        elif not new:
            last = old[-1]
            self.spans.append(
                (
                    old[0].start,
                    last.end + (1 if last.break_after else 0),
                    "",
                    f"{len(old)} paragraph(s) deleted",
                )
            )
        elif len(old) == len(new):
            for index, (was, now) in enumerate(zip(old, new), start=i1):
                if _fold(was.text) != _fold(now.text):
                    self.replaced[index] = _keep_edges(was.text, now.text)
        else:
            self._uneven(i1, i2, j1, j2)

    def _uneven(self, i1: int, i2: int, j1: int, j2: int) -> None:
        """Other numbers of paragraphs before and after: pair the alike ones.

        A paragraph and its reworded form are one edit each. What is left
        between two pairs is a deletion, an insertion, or, when both sides
        have paragraphs left, one edit over the stretch.
        """
        pairs = _alike_pairs(
            [self.old[i].text for i in range(i1, i2)],
            [self.new[j].text for j in range(j1, j2)],
        )
        i, j = i1, j1
        for a, b in [*((i1 + a, j1 + b) for a, b in pairs), (i2, j2)]:
            if a > i and b > j:
                self.spans.append(
                    (
                        self.old[i].start,
                        self.old[a - 1].end,
                        "\n".join(self.new[n].text.strip() for n in range(j, b)),
                        f"{a - i} paragraph(s) rewritten as {b - j}",
                    )
                )
            else:
                self._paragraphs(i, a, j, b)
            if a < i2:
                self._paragraphs(a, a + 1, b, b + 1)
            i, j = a + 1, b + 1

    def _insert(self, at: int, new: Sequence[Block]) -> None:
        """Add *new* between ``old[at - 1]`` and ``old[at]``, on a neighbour."""
        texts = [block.text.strip() for block in new]
        previous = at - 1 if at > 0 and self.old[at - 1].kind != "table" else None
        following = at if at < len(self.old) and self.old[at].kind != "table" else None
        wanted = "paragraph" if all(b.kind == "paragraph" for b in new) else None
        # After the paragraph before is the first choice: the new text then
        # takes no run formatting. Before the paragraph after, it takes the
        # formatting of that paragraph's first run.
        if previous is not None and self.old[previous].kind == wanted:
            self.after.setdefault(previous, []).extend(texts)
        elif following is not None and self.old[following].kind == wanted:
            self.before[following] = texts + self.before.get(following, [])
        elif previous is not None or following is not None:
            host = previous if previous is not None else following
            assert host is not None
            self.unhandled.append(
                f"style: {len(texts)} new block(s) starting {_short(texts[0])!r} "
                f"take the style of the {self.old[host].kind} beside them"
            )
            if host == previous:
                self.after.setdefault(host, []).extend(texts)
            else:
                self.before[host] = texts + self.before.get(host, [])
        else:
            self.unhandled.append(
                f"{len(texts)} new block(s) starting {_short(texts[0])!r}: no "
                f"paragraph beside them to carry the change"
            )


# Two paragraphs with at least this share of words in common are the same
# paragraph, reworded.
_ALIKE = 0.5


def _alike_pairs(old: Sequence[str], new: Sequence[str]) -> list[tuple[int, int]]:
    """Pairs ``(old index, new index)`` of alike texts, in order, best total."""
    words_old = [_fold(text).split() for text in old]
    words_new = [_fold(text).split() for text in new]
    score = [
        [difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for b in words_new]
        for a in words_old
    ]
    # best[i][j]: the best total over old[i:] and new[j:].
    best = [[0.0] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in range(len(old) - 1, -1, -1):
        for j in range(len(new) - 1, -1, -1):
            paired = score[i][j] + best[i + 1][j + 1] if score[i][j] >= _ALIKE else -1.0
            best[i][j] = max(paired, best[i + 1][j], best[i][j + 1])
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < len(old) and j < len(new):
        if score[i][j] >= _ALIKE and best[i][j] == score[i][j] + best[i + 1][j + 1]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return pairs


def _keep_edges(old: str, new: str) -> str:
    """*new* with the spaces *old* has at its two ends."""
    core = old.strip()
    if not core:
        return new.strip()
    lead = old[: len(old) - len(old.lstrip())]
    trail = old[len(old.rstrip()) :]
    return f"{lead}{new.strip()}{trail}"
