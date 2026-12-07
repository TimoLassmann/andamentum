"""A Word file as text a model can rewrite, and the way back.

The reviewed text of a document (``ReviewedDocument.text``) is the projection
of its paragraphs: one line per paragraph, a heading as a plain line, a table
as one line per cell. A model that rewrites that text cannot tell a heading
from a sentence, and cannot keep a table.

The text form here says the same words with the structure written out:

* a heading is ``## Title`` (one ``#`` per level; the document title is ``#``),
* a table is one block of ``| cell | cell |`` lines, one line per row,
* every other paragraph is one line,
* blocks are separated by one blank line; an empty paragraph is left out.

Each block of the form knows which paragraphs it came from, as ranges in the
projection. That is what lets :mod:`.diff` return edits in the coordinates the
tracked-change code works in.

``write_tracked_changes`` writes a list of edits into a copy of the file. It
calls the same code as the review's .docx output
(:func:`~andamentum.whetstone.docx.annotate.apply_annotations`), with one
difference: an edit to empty text is written too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from andamentum.core.text_match import fold_typography
from andamentum.docx_edit.atoms import document_atoms, projection, qn
from andamentum.docx_edit.body import has_ancestor

from ..schemas import Edit

BlockKind = Literal["paragraph", "heading", "table"]

_TABLE_TAG = qn("tbl")
_ROW_TAG = qn("tr")
_CELL_TAG = qn("tc")

# Paragraphs of one table cell are joined by this in the text form.
CELL_PARAGRAPH_BREAK = "<br>"

_HEADING_LINE = re.compile(r"^(#{1,9})[ \t]+(.*\S)[ \t]*$")
_SEPARATOR_ROW = re.compile(r"^\|[\s:|-]*-[\s:|-]*$")
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
# A paragraph whose own text starts like a heading or a table row gets a
# backslash in front, so that reading the form back gives a paragraph.
_NEEDS_ESCAPE = re.compile(r"^(#{1,9}[ \t]|\||\\)")


@dataclass(frozen=True)
class Cell:
    """One table cell: its text in the form and the paragraphs it holds."""

    text: str
    spans: tuple[tuple[int, int], ...] = ()
    """``[start, end)`` in the projection of each paragraph of the cell."""


@dataclass(frozen=True)
class Block:
    """One block of the text form.

    A block read from a Word file carries projection ranges (``start``,
    ``end``, the cells' ``spans``). A block read from rewritten text carries
    none (``start == end == -1``).
    """

    kind: BlockKind
    text: str = ""
    """A paragraph's or a heading's text as the document holds it."""
    level: int = 0
    """The heading level: 1 for the document title, 2 for ``Heading 1``."""
    start: int = -1
    end: int = -1
    break_after: bool = False
    """True when a paragraph outside a table follows this one. The paragraph
    break after it may then be deleted together with the paragraph."""
    rows: tuple[tuple[Cell, ...], ...] = ()


@dataclass(frozen=True)
class WordText:
    """The text form of one Word file."""

    text: str
    """What the model reads and rewrites."""
    projection: str
    """The reviewed text: the coordinates of every edit."""
    blocks: tuple[Block, ...]


def read_word_text(path: str | Path) -> WordText:
    """The text form of the .docx at *path*."""
    from ..docx.headings import StyleLevels, heading_level, paragraph_spans
    from ..docx.reading import read_docx

    parts = read_docx(path)
    stream = document_atoms(parts.paragraphs)
    text = projection(stream)
    spans = paragraph_spans(stream, parts.paragraphs)
    styles = StyleLevels(parts.styles_root)

    blocks: list[Block] = []
    table: Any | None = None
    rows: list[tuple[Any, list[tuple[Any, list[tuple[int, int]]]]]] = []

    def close_table() -> None:
        nonlocal table, rows
        if table is None:
            return
        blocks.append(
            Block(
                kind="table",
                rows=tuple(
                    tuple(_cell(text, cell_spans) for _, cell_spans in cells)
                    for _, cells in rows
                ),
            )
        )
        table, rows = None, []

    for index, span in enumerate(spans):
        place = _table_place(span.paragraph)
        if place is not None:
            in_table, row, cell = place
            if in_table is not table:
                close_table()
                table = in_table
            if not rows or rows[-1][0] is not row:
                rows.append((row, []))
            cells = rows[-1][1]
            if not cells or cells[-1][0] is not cell:
                cells.append((cell, []))
            cells[-1][1].append((span.start, span.end))
            continue
        close_table()
        if span.end == span.start:
            continue
        following = spans[index + 1].paragraph if index + 1 < len(spans) else None
        level = heading_level(span.paragraph, styles=styles)
        blocks.append(
            Block(
                kind="paragraph" if level is None else "heading",
                text=text[span.start : span.end],
                # The title is level 0 in the style table and ``#`` here.
                level=0 if level is None else min(level + 1, 9),
                start=span.start,
                end=span.end,
                break_after=following is not None
                and not has_ancestor(following, _TABLE_TAG),
            )
        )
    close_table()
    return WordText(text=format_blocks(blocks), projection=text, blocks=tuple(blocks))


def _table_place(paragraph: Any) -> tuple[Any, Any, Any] | None:
    """The outermost table holding *paragraph*, with its row and its cell."""
    chain: list[Any] = []
    parent = paragraph.getparent()
    while parent is not None:
        chain.append(parent)
        parent = parent.getparent()
    tables = [i for i, element in enumerate(chain) if element.tag == _TABLE_TAG]
    if not tables:
        return None
    outer = tables[-1]
    row = next((e for e in reversed(chain[:outer]) if e.tag == _ROW_TAG), None)
    cell = next((e for e in reversed(chain[:outer]) if e.tag == _CELL_TAG), None)
    if row is None or cell is None:
        return None
    return chain[outer], row, cell


def _cell(text: str, spans: Sequence[tuple[int, int]]) -> Cell:
    written = [text[start:end].strip() for start, end in spans]
    return Cell(
        text=CELL_PARAGRAPH_BREAK.join(part for part in written if part),
        spans=tuple(spans),
    )


def format_blocks(blocks: Sequence[Block]) -> str:
    """Write *blocks* as the text form."""
    parts: list[str] = []
    for block in blocks:
        if block.kind == "heading":
            parts.append(f"{'#' * block.level} {block.text.strip()}")
        elif block.kind == "table":
            lines: list[str] = []
            for index, row in enumerate(block.rows):
                lines.append(_row_line([cell.text for cell in row]))
                if index == 0:
                    lines.append(_row_line(["---"] * len(row)))
            parts.append("\n".join(lines))
        else:
            line = block.text.strip()
            parts.append(("\\" + line) if _NEEDS_ESCAPE.match(line) else line)
    return "\n\n".join(parts)


def _row_line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"


def parse_word_text(text: str) -> list[Block]:
    """Read rewritten text in the text form back into blocks.

    Every line that is not blank is one block, except that table lines that
    follow each other are one table. A model that leaves out the blank line
    after a heading is read the same way as one that writes it.
    """
    blocks: list[Block] = []
    table: list[tuple[Cell, ...]] = []

    def close_table() -> None:
        nonlocal table
        if table:
            blocks.append(Block(kind="table", rows=tuple(table)))
            table = []

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("|"):
            if not _SEPARATOR_ROW.match(line):
                table.append(_parse_row(line))
            continue
        close_table()
        if not line:
            continue
        heading = _HEADING_LINE.match(line)
        if heading:
            blocks.append(
                Block(
                    kind="heading", text=heading.group(2), level=len(heading.group(1))
                )
            )
        else:
            if line.startswith("\\") and _NEEDS_ESCAPE.match(line[1:]):
                line = line[1:]
            blocks.append(Block(kind="paragraph", text=line))
    close_table()
    return blocks


def _parse_row(line: str) -> tuple[Cell, ...]:
    inner = line[1:]
    if inner.rstrip().endswith("|") and not inner.rstrip().endswith("\\|"):
        inner = inner.rstrip()[:-1]
    return tuple(
        Cell(text=part.strip().replace("\\|", "|"))
        for part in _UNESCAPED_PIPE.split(inner)
    )


class EditsNotApplied(Exception):
    """Some edits did not reach the document, so the file would be a part diff."""


def write_tracked_changes(
    source: str | Path,
    *,
    edits: Sequence[Edit],
    reviewed_text: str,
    output_path: str | Path,
    author: str,
) -> Any:
    """Write *edits* into a copy of *source* as tracked changes.

    *reviewed_text* is the projection the edits' offsets were taken against;
    a file that does not read as that text is refused. *source* is not
    changed. An edit that overlaps another raises :class:`EditsNotApplied`,
    because a file with some of the changes would pass as the whole rewrite.

    The same error is raised, and no file is written, when the document with
    its changes pending does not read as *reviewed_text* with every edit
    made. The tracked-change code leaves out new text it finds no run to put
    in (after a line break or a tab at the end of a paragraph) and only logs
    it; this check is what makes that an error here.

    Returns the :class:`~andamentum.whetstone.docx.annotate.AnnotationReport`.
    """
    from ..docx.annotate import Rewrite, apply_annotations
    from ..docx.low_level import DocxEditor

    editor = DocxEditor(str(source), author=author)
    report = apply_annotations(
        editor,
        rewrites=[
            Rewrite(
                start=edit.char_start,
                end=edit.char_end,
                new_text=edit.new_text,
                author=author,
                label=edit.title,
            )
            for edit in edits
        ],
        notes=[],
        reviewed_text=reviewed_text,
    )
    if report.conflicted_rewrites:
        raise EditsNotApplied(
            f"{len(report.conflicted_rewrites)} of {len(edits)} edits overlap "
            f"another edit and were not written"
        )
    wanted = _with_edits(reviewed_text, edits)
    written = _pending_text(editor.paragraph_elements)
    if fold_typography(written) != fold_typography(wanted):
        at = _first_difference(fold_typography(written), fold_typography(wanted))
        raise EditsNotApplied(
            f"the document with its changes does not read as the rewrite; the "
            f"first difference is at character {at}: the file has "
            f"{written[at : at + 40]!r} where the rewrite has "
            f"{wanted[at : at + 40]!r}"
        )
    editor.write(str(output_path))
    return report


def _with_edits(text: str, edits: Sequence[Edit]) -> str:
    """*text* with every edit made, last edit first so offsets stay true."""
    for edit in sorted(edits, key=lambda e: e.char_start, reverse=True):
        text = text[: edit.char_start] + edit.new_text + text[edit.char_end :]
    return text


def _pending_text(paragraphs: Sequence[Any]) -> str:
    """The projection the document will have once every change is accepted.

    The projection of a file with changes pending already leaves deleted
    text out and has inserted text in, but it keeps the break after a
    paragraph whose mark is deleted. Accepting joins that paragraph to the
    next one, so the break is left out here.
    """
    parts: list[str] = []
    for index, paragraph in enumerate(paragraphs):
        parts.append(projection(document_atoms([paragraph])))
        mark = paragraph.find(f"{qn('pPr')}/{qn('rPr')}/{qn('del')}")
        if mark is None and index + 1 < len(paragraphs):
            parts.append("\n")
    return "".join(parts)


def _first_difference(one: str, other: str) -> int:
    for index, (a, b) in enumerate(zip(one, other)):
        if a != b:
            return index
    return min(len(one), len(other))
