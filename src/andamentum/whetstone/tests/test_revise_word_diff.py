"""A whole rewrite of a Word file's text becomes tracked changes in a copy.

The path under test: ``read_word_text`` (the text a reviser gets) ->
a rewritten text -> ``diff_word_text`` (edits) -> ``write_tracked_changes``.
The check is the one a reader makes in Word: accepting every change gives the
rewrite, rejecting every change gives the original.

``accept_all`` and ``reject_all`` below read the tracked-change markup the way
Word does. They are test code: nothing shipped resolves changes.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from lxml import etree  # type: ignore

from andamentum.docx_edit.atoms import qn
from andamentum.docx_edit.body import body_paragraphs
from andamentum.whetstone.revise.diff import diff_word_text
from andamentum.whetstone.revise.word_text import (
    EditsNotApplied,
    parse_word_text,
    read_word_text,
    write_tracked_changes,
)
from andamentum.whetstone.schemas import Edit

AUTHOR = "reviser (AI)"

INTRO_1 = "Apollo is a logging service for salt mines."
INTRO_2 = "It was built by Jane Doe in three weeks and it is used every day."
METHODS_1 = "We measured the write rate on four mines over ten days."
RESULTS_2 = "No record was lost during the ten days."
DISCUSSION_1 = "The service is fast enough for every mine we tested."
DISCUSSION_2 = "This paragraph repeats the one before it and adds nothing."


def _build(path: Path) -> None:
    """Headings, 6 paragraphs, one table, one paragraph with bold and a citation."""
    document = Document()
    document.add_heading("Apollo field report", level=0)
    document.add_heading("Introduction", level=1)
    document.add_paragraph(INTRO_1)
    document.add_paragraph(INTRO_2)
    document.add_heading("Methods", level=1)
    document.add_paragraph(METHODS_1)
    table = document.add_table(rows=3, cols=2)
    for row, cells in zip(
        table.rows, [("Mine", "Writes per second"), ("North", "120"), ("South", "95")]
    ):
        for cell, value in zip(row.cells, cells):
            cell.text = value
    document.add_heading("Results", level=1)
    formatted = document.add_paragraph()
    formatted.add_run("SaltLog was ")
    formatted.add_run("clearly faster").bold = True
    formatted.add_run(" than the old logger in each mine we looked at")
    formatted.add_run("3").font.superscript = True
    formatted.add_run(".")
    document.add_paragraph(RESULTS_2)
    document.add_heading("Discussion", level=1)
    document.add_paragraph(DISCUSSION_1)
    document.add_paragraph(DISCUSSION_2)
    document.save(str(path))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "apollo.docx"
    _build(path)
    return path


# ── reading tracked changes the way Word resolves them ──────────────────


def _resolve(path: Path, out: Path, *, accept: bool) -> Path:
    """Write *path* with every tracked change accepted, or every one rejected."""
    with zipfile.ZipFile(path) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    root = etree.fromstring(parts["word/document.xml"])
    gone, kept = ("del", "ins") if accept else ("ins", "del")

    # A paragraph whose mark is `gone` joins the paragraph after it.
    merging = []
    for paragraph in body_paragraphs(root):
        mark = paragraph.find(f"{qn('pPr')}/{qn('rPr')}")
        if mark is None:
            continue
        if mark.find(qn(gone)) is not None:
            merging.append(paragraph)
        for kind in ("ins", "del"):
            for marker in mark.findall(qn(kind)):
                mark.remove(marker)

    for element in list(root.iter(qn(gone))):
        element.getparent().remove(element)
    for element in list(root.iter(qn(kept))):
        parent = element.getparent()
        at = parent.index(element)
        for child in list(element):
            parent.insert(at, child)
            at += 1
        parent.remove(element)
    for element in root.iter(qn("delText")):
        element.tag = qn("t")

    for paragraph in merging:
        following = _next_paragraph(paragraph)
        content = [child for child in paragraph if child.tag != qn("pPr")]
        if following is not None:
            properties = following.find(qn("pPr"))
            at = 0 if properties is None else 1
            for child in content:
                following.insert(at, child)
                at += 1
            paragraph.getparent().remove(paragraph)
        elif not content:
            paragraph.getparent().remove(paragraph)

    parts["word/document.xml"] = etree.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in parts.items():
            archive.writestr(name, data)
    out.write_bytes(buffer.getvalue())
    return out


def _next_paragraph(paragraph: Any) -> Any | None:
    following = paragraph.getnext()
    while following is not None and following.tag != qn("p"):
        following = following.getnext()
    return following


def _style(paragraph: Any) -> str:
    style = paragraph.style
    assert style is not None
    return style.name


def accept_all(path: Path, out: Path) -> Path:
    return _resolve(path, out, accept=True)


def reject_all(path: Path, out: Path) -> Path:
    return _resolve(path, out, accept=False)


def _normal(text: str) -> str:
    """The text form of *text*, read and written again."""
    from andamentum.whetstone.revise.word_text import format_blocks

    return format_blocks(parse_word_text(text))


def _round_trip(source: Path, rewrite: str, tmp_path: Path) -> tuple[Path, Any]:
    before = read_word_text(source)
    diff = diff_word_text(before, rewrite)
    out = tmp_path / "tracked.docx"
    write_tracked_changes(
        source,
        edits=diff.edits,
        reviewed_text=before.projection,
        output_path=out,
        author=AUTHOR,
    )
    return out, diff


# ── the text form ───────────────────────────────────────────────────────


def test_text_form_keeps_headings_and_the_table(source: Path) -> None:
    form = read_word_text(source)
    assert form.text.startswith("# Apollo field report\n\n## Introduction\n\n")
    assert "## Methods" in form.text
    assert (
        "| Mine | Writes per second |\n| --- | --- |\n| North | 120 |\n| South | 95 |"
        in form.text
    )
    assert [block.kind for block in form.blocks].count("heading") == 5
    assert [block.kind for block in form.blocks].count("paragraph") == 7
    assert [block.kind for block in form.blocks].count("table") == 1


def test_every_block_maps_to_its_paragraph(source: Path) -> None:
    form = read_word_text(source)
    for block in form.blocks:
        if block.kind == "table":
            for row in block.rows:
                for cell in row:
                    (start, end) = cell.spans[0]
                    assert form.projection[start:end] == cell.text
        else:
            assert form.projection[block.start : block.end] == block.text


def test_reading_the_form_back_gives_the_same_blocks(source: Path) -> None:
    form = read_word_text(source)
    assert _normal(form.text) == form.text
    assert diff_word_text(form, form.text).edits == []


def test_a_paragraph_that_looks_like_a_heading_stays_a_paragraph(
    tmp_path: Path,
) -> None:
    path = tmp_path / "hash.docx"
    document = Document()
    document.add_paragraph("# not a heading")
    document.add_paragraph("| not a table |")
    document.save(str(path))
    form = read_word_text(path)
    assert [block.kind for block in parse_word_text(form.text)] == [
        "paragraph",
        "paragraph",
    ]
    assert diff_word_text(form, form.text).edits == []


# ── the proof: 2 changed, 1 inserted, 1 deleted, the table left ─────────


def _scripted_rewrite(text: str) -> str:
    new_paragraph = "Each mine ran the old logger beside the new one."
    rewrite = text.replace(INTRO_2, "Jane Doe built it in three weeks.")
    rewrite = rewrite.replace(
        DISCUSSION_1, "The service is fast enough for the four mines we tested."
    )
    rewrite = rewrite.replace(METHODS_1, f"{METHODS_1}\n\n{new_paragraph}")
    rewrite = rewrite.replace(f"\n\n{DISCUSSION_2}", "")
    assert rewrite.count("\n\n") == text.count("\n\n")  # one in, one out
    return rewrite


def test_scripted_rewrite_gives_one_edit_per_change(source: Path) -> None:
    before = read_word_text(source)
    diff = diff_word_text(before, _scripted_rewrite(before.text))
    assert diff.unhandled == []
    assert all(isinstance(edit, Edit) for edit in diff.edits)
    assert [edit.title for edit in diff.edits] == [
        "Paragraph changed",
        "1 paragraph(s) added",
        "Paragraph changed",
        "1 paragraph(s) deleted",
    ]
    for edit in diff.edits:
        assert edit.char_start < edit.char_end
        assert before.projection[edit.char_start : edit.char_end] == edit.original_text
    inserted, deleted = diff.edits[1], diff.edits[3]
    assert inserted.original_text == METHODS_1
    assert inserted.new_text.startswith(METHODS_1 + "\n")
    assert deleted.new_text == ""


def test_accept_all_gives_the_rewrite_and_reject_all_the_original(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    rewrite = _scripted_rewrite(before.text)
    out, _ = _round_trip(source, rewrite, tmp_path)

    # The file with its changes pending reads as the rewrite (insertions
    # in, deletions out), plus the paragraph a deletion leaves behind.
    accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
    rejected = read_word_text(reject_all(out, tmp_path / "rejected.docx"))
    assert accepted.text == _normal(rewrite)
    assert rejected.text == before.text
    assert rejected.projection == before.projection

    # python-docx opens all three.
    for name in ("tracked.docx", "accepted.docx", "rejected.docx"):
        Document(str(tmp_path / name))


def test_accepted_file_keeps_styles_table_and_formatting(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    out, _ = _round_trip(source, _scripted_rewrite(before.text), tmp_path)
    accepted = Document(str(accept_all(out, tmp_path / "accepted.docx")))

    styles = [(_style(p), p.text) for p in accepted.paragraphs if p.text]
    assert [name for name, _ in styles] == [
        "Title",
        "Heading 1",
        "Normal",
        "Normal",
        "Heading 1",
        "Normal",
        "Normal",  # the inserted paragraph
        "Heading 1",
        "Normal",
        "Normal",
        "Heading 1",
        "Normal",
    ]
    assert len(accepted.tables) == 1
    assert [cell.text for cell in accepted.tables[0].rows[1].cells] == ["North", "120"]

    results = next(p for p in accepted.paragraphs if p.text.startswith("SaltLog"))
    assert [run.text for run in results.runs if run.bold] == ["clearly faster"]
    assert [run.text for run in results.runs if run.font.superscript] == ["3"]


def test_changes_are_tracked_under_the_author(source: Path, tmp_path: Path) -> None:
    before = read_word_text(source)
    out, _ = _round_trip(source, _scripted_rewrite(before.text), tmp_path)
    with zipfile.ZipFile(out) as archive:
        root = etree.fromstring(archive.read("word/document.xml"))
    changes = [*root.iter(qn("ins")), *root.iter(qn("del"))]
    assert changes
    assert {change.get(qn("author")) for change in changes} == {AUTHOR}
    ids = [change.get(qn("id")) for change in changes]
    assert len(ids) == len(set(ids))


# ── formatting, citations, tables, headings: what holds and what does not ──


def test_a_changed_paragraph_keeps_bold_and_the_citation_outside_the_change(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace("in each mine we looked at3.", "in every mine3.")
    assert rewrite != before.text
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert diff.unhandled == []
    accepted = Document(str(accept_all(out, tmp_path / "accepted.docx")))
    results = next(p for p in accepted.paragraphs if p.text.startswith("SaltLog"))
    assert (
        results.text == "SaltLog was clearly faster than the old logger in every mine3."
    )
    assert [run.text for run in results.runs if run.bold] == ["clearly faster"]
    # The citation number is one word with "at" in the text ("at3."), and
    # that word was rewritten: the new word is plain text.
    assert [run.text for run in results.runs if run.font.superscript] == []


def test_a_table_cell_can_change(source: Path, tmp_path: Path) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace("| North | 120 |", "| North | 125 |")
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert diff.unhandled == []
    assert [edit.title for edit in diff.edits] == ["Table cell changed"]
    accepted = Document(str(accept_all(out, tmp_path / "accepted.docx")))
    assert [c.text for c in accepted.tables[0].rows[1].cells] == ["North", "125"]
    rejected = Document(str(reject_all(out, tmp_path / "rejected.docx")))
    assert [c.text for c in rejected.tables[0].rows[1].cells] == ["North", "120"]


def test_a_new_table_row_is_reported_and_not_written(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace("| South | 95 |", "| South | 95 |\n| East | 80 |")
    diff = diff_word_text(before, rewrite)
    assert diff.edits == []
    assert len(diff.unhandled) == 1 and "table shape" in diff.unhandled[0]


def test_a_removed_table_is_reported_and_not_written(source: Path) -> None:
    before = read_word_text(source)
    start = before.text.index("| Mine")
    end = before.text.index("## Results")
    diff = diff_word_text(before, before.text[:start] + before.text[end:])
    assert diff.edits == []
    assert len(diff.unhandled) == 1 and "tables" in diff.unhandled[0]


def test_a_changed_heading_keeps_its_style(source: Path, tmp_path: Path) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace("## Methods", "## Measurement")
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert diff.unhandled == []
    accepted = Document(str(accept_all(out, tmp_path / "accepted.docx")))
    heading = next(p for p in accepted.paragraphs if p.text == "Measurement")
    assert _style(heading) == "Heading 1"


def test_a_new_section_gets_its_text_but_not_its_heading_style(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    rewrite = before.text + "\n\n## Limits\n\nOnly four mines were tested."
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert len(diff.unhandled) == 2
    assert "headings" in diff.unhandled[0] and "style" in diff.unhandled[1]
    accepted_path = accept_all(out, tmp_path / "accepted.docx")
    accepted = Document(str(accepted_path))
    assert [p.text for p in accepted.paragraphs][-2:] == [
        "Limits",
        "Only four mines were tested.",
    ]
    assert _style(accepted.paragraphs[-2]) == "Normal"  # not a heading
    rejected = read_word_text(reject_all(out, tmp_path / "rejected.docx"))
    assert rejected.text == before.text


def test_a_deleted_section_goes_with_its_heading(source: Path, tmp_path: Path) -> None:
    before = read_word_text(source)
    start = before.text.index("## Discussion")
    rewrite = before.text[:start].rstrip()
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert diff.unhandled == []
    assert [edit.new_text for edit in diff.edits] == [""]
    accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
    assert accepted.text == _normal(rewrite)
    assert (
        read_word_text(reject_all(out, tmp_path / "rejected.docx")).text == before.text
    )


def test_a_paragraph_before_the_table_is_deleted_without_its_break(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace(f"{METHODS_1}\n\n", "")
    out, diff = _round_trip(source, rewrite, tmp_path)
    (edit,) = diff.edits
    assert edit.original_text == METHODS_1  # the break stays: a table follows
    accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
    assert accepted.text == _normal(rewrite)


def test_split_and_merged_paragraphs(source: Path, tmp_path: Path) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace(
        f"{INTRO_1}\n\n{INTRO_2}", "Apollo logs salt mines; Jane Doe built it."
    ).replace(
        DISCUSSION_1,
        "The service is fast enough.\n\nThat holds for every mine we tested.",
    )
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert diff.unhandled == []
    accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
    rejected = read_word_text(reject_all(out, tmp_path / "rejected.docx"))
    assert accepted.text == _normal(rewrite)
    assert rejected.text == before.text


def test_a_new_first_paragraph_under_a_heading_is_a_body_paragraph(
    source: Path, tmp_path: Path
) -> None:
    before = read_word_text(source)
    rewrite = before.text.replace(
        "## Results\n\n", "## Results\n\nTwo results stand out.\n\n"
    )
    out, diff = _round_trip(source, rewrite, tmp_path)
    assert diff.unhandled == []
    accepted = Document(str(accept_all(out, tmp_path / "accepted.docx")))
    new = next(p for p in accepted.paragraphs if p.text == "Two results stand out.")
    assert _style(new) == "Normal"


def test_overlapping_edits_are_refused(source: Path, tmp_path: Path) -> None:
    before = read_word_text(source)
    start = before.projection.index(INTRO_1)

    def edit(new_text: str) -> Edit:
        return Edit(
            title="t",
            rationale="r",
            section_id="",
            char_start=start,
            char_end=start + len(INTRO_1),
            original_text=INTRO_1,
            new_text=new_text,
        )

    with pytest.raises(EditsNotApplied):
        write_tracked_changes(
            source,
            edits=[edit("One."), edit("Two.")],
            reviewed_text=before.projection,
            output_path=tmp_path / "never.docx",
            author=AUTHOR,
        )
    assert not (tmp_path / "never.docx").exists()


# ── the written file is checked against the rewrite ─────────────────────


def _ends_with_a_line_break(path: Path) -> None:
    from docx.enum.text import WD_BREAK

    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("Apollo logs the mine.")
    paragraph.add_run().add_break(WD_BREAK.LINE)
    document.add_paragraph("SaltLog does not.")
    document.save(str(path))


@pytest.mark.parametrize(
    "new_text",
    ["Apollo logs the mine every day.", "Apollo logs the mine.\n\nJane Doe wrote it."],
    ids=["words added at the end", "a paragraph added after"],
)
def test_text_the_tracked_change_code_leaves_out_is_an_error(
    tmp_path: Path, new_text: str
) -> None:
    """New text after a line break at a paragraph's end finds no run to sit in.

    The tracked-change code logs that and goes on. The file would then lack
    words of the rewrite, so it is not written.
    """
    path = tmp_path / "break.docx"
    _ends_with_a_line_break(path)
    before = read_word_text(path)
    rewrite = before.text.replace("Apollo logs the mine.", new_text)
    assert rewrite != before.text
    diff = diff_word_text(before, rewrite)
    assert diff.edits and diff.unhandled == []
    with pytest.raises(EditsNotApplied, match="does not read as the rewrite"):
        write_tracked_changes(
            path,
            edits=diff.edits,
            reviewed_text=before.projection,
            output_path=tmp_path / "never.docx",
            author=AUTHOR,
        )
    assert not (tmp_path / "never.docx").exists()


def test_a_line_break_inside_a_changed_paragraph_is_written(tmp_path: Path) -> None:
    path = tmp_path / "inside.docx"
    document = Document()
    run = document.add_paragraph().add_run("Line one")
    run.add_break()
    run.add_text("line two.")
    document.add_paragraph("SaltLog does not.")
    document.save(str(path))
    before = read_word_text(path)
    rewrite = before.text.replace("line two.", "line three.\n\nJane Doe wrote it.")
    out, diff = _round_trip(path, rewrite, tmp_path)
    assert diff.unhandled == []
    assert read_word_text(out).text == _normal(rewrite)
    accepted = read_word_text(accept_all(out, tmp_path / "accepted.docx"))
    assert accepted.text == _normal(rewrite)
    rejected = read_word_text(reject_all(out, tmp_path / "rejected.docx"))
    assert rejected.text == before.text
