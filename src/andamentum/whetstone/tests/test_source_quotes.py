"""Findings that quote a source: renderers, reconcile, and the CLI's --source / --depth.

A quote with ``source`` set has its offsets in that source, not in the reviewed
document, so only quotes with ``source == ""`` anchor a comment.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from andamentum.whetstone import cli as cli_mod
from andamentum.whetstone.pipeline.reconcile import _brief_findings, _merge
from andamentum.whetstone.renderers import render_docx, render_html, render_markdown
from andamentum.whetstone.reviewed_document import ReviewedDocument
from andamentum.whetstone.schemas import (
    Finding,
    Quote,
    ReviewResult,
    SectionCard,
    document_quotes,
    source_quotes,
)

TEXT = (
    "# Apollo\n\n"
    "Apollo reaches a coverage of 94.1% in the second run.\n\n"
    "Jane Doe checked every entry by hand.\n"
)
SOURCE_NAME = "results/coverage.csv"


def _finding(title: str, quotes: list[Quote]) -> Finding:
    return Finding(
        title=title,
        severity="major",
        confidence="medium",
        rationale=f"{title} rationale",
        fix="Change it",
        quotes=quotes,
        category="Evidence",
        source="investigate",
    )


def _document_quote(document: ReviewedDocument) -> Quote:
    words = "coverage of 94.1%"
    start = document.text.index(words)
    section = document.sections[0]
    return Quote(
        section_id=section.id, char_start=start, char_end=start + len(words), text=words
    )


SOURCE_QUOTE = Quote(
    section_id="", char_start=24, char_end=34, text="run2,0.914", source=SOURCE_NAME
)


@pytest.fixture
def document():
    d = ReviewedDocument.from_markdown(TEXT)
    yield d
    d.cleanup()


def _result(document: ReviewedDocument) -> ReviewResult:
    return ReviewResult(
        summary="2 findings",
        findings=[
            _finding("Wrong number", [_document_quote(document), SOURCE_QUOTE]),
            _finding("Table never used", [SOURCE_QUOTE]),
        ],
        document_map=[
            SectionCard(section_id=s.id, title=s.title) for s in document.sections
        ],
    )


def test_the_helpers_split_the_quotes_by_where_they_are(document) -> None:
    finding = _finding("x", [_document_quote(document), SOURCE_QUOTE])
    assert [q.text for q in document_quotes(finding)] == ["coverage of 94.1%"]
    assert [q.source for q in source_quotes(finding)] == [SOURCE_NAME]
    zero = Quote(section_id="s1", char_start=5, char_end=5, text="x")
    assert document_quotes(_finding("y", [zero])) == []


def test_markdown_names_the_source_as_the_location(document, tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    render_markdown(_result(document), out)
    text = out.read_text()
    assert f"#### Source: {SOURCE_NAME}" in text  # the finding with only a source
    assert f"> **{SOURCE_NAME}:** run2,0.914" in text
    assert "> coverage of 94.1%" in text  # the document quote still leads


def test_html_labels_a_quote_of_a_source(document, tmp_path: Path) -> None:
    out = tmp_path / "r.html"
    render_html(_result(document), out)
    text = out.read_text()
    assert f"Source: {SOURCE_NAME}" in text
    assert SOURCE_NAME in text and "run2,0.914" in text


def _docx_parts(path: Path) -> tuple[str, str]:
    with zipfile.ZipFile(path) as z:
        comments = z.read("word/comments.xml").decode()
        body = z.read("word/document.xml").decode()
    return comments, body


def test_a_document_finding_is_a_comment_and_a_source_only_finding_is_in_the_report(
    document, tmp_path: Path
) -> None:
    out = tmp_path / "r.docx"
    render_docx(_result(document), document=document, output_path=out)
    comments, body = _docx_parts(out)
    # exactly one comment: the finding that quotes the document
    assert len(re.findall(r"<w:comment ", comments)) == 1
    assert "Wrong number" in comments and "Table never used" not in comments
    # the comment is anchored at the quoted words, by offset
    anchored = re.search(
        r"<w:commentRangeStart [^>]*/>(.*?)<w:commentRangeEnd", body, re.S
    )
    assert anchored is not None
    assert "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", anchored.group(1))) == (
        "coverage of 94.1%"
    )
    # the source-only finding is listed in the report body, with the source named
    assert "Table never used" in body
    assert SOURCE_NAME in body


def test_a_source_quote_is_never_an_anchor() -> None:
    from andamentum.whetstone.renderers.docx import _anchor_quote

    assert _anchor_quote(_finding("x", [SOURCE_QUOTE])) is None


def test_reading_order_ignores_the_offsets_of_a_source(document) -> None:
    from andamentum.whetstone.renderers._finding_text import position

    assert position(_finding("x", [SOURCE_QUOTE])) > position(
        _finding("y", [_document_quote(document)])
    )


def test_reconcile_lists_and_merges_source_quotes(document) -> None:
    both = _finding("Wrong number", [_document_quote(document), SOURCE_QUOTE])
    only = _finding("Table never used", [SOURCE_QUOTE])
    listed = _brief_findings(ReviewResult(findings=[both, only]), reviewer=0)
    assert "concerning (" in listed and "coverage of 94.1%" in listed
    assert f"concerning source {SOURCE_NAME}" in listed
    # a document quote and a source quote at the same offsets are different quotes
    twin = _finding(
        "Same",
        [Quote(section_id="s1", char_start=24, char_end=34, text="doc words")],
    )
    merged = _merge([(0, "A", only), (1, "B", twin)])
    assert [q.source for q in merged.quotes] == [SOURCE_NAME, ""]


# ── the command line ───────────────────────────────────────────────────────


def _args(argv: list[str]):
    args = cli_mod.build_parser().parse_args(argv)
    cli_mod._validate_args(args)
    return args


BASE = ["review", "draft.md", "--model", "stub:none", "-o", "r.md"]


def test_depth_defaults_to_standard_and_has_the_library_values() -> None:
    from typing import get_args

    from andamentum.whetstone.review import Depth

    assert _args(BASE).depth == "standard"
    assert _args([*BASE, "--depth", "deep"]).depth == "deep"
    assert cli_mod._DEPTH_CHOICES == get_args(Depth)
    with pytest.raises(SystemExit) as exc:
        _args([*BASE, "--depth", "huge"])
    assert exc.value.code == 2


def test_source_is_repeatable_on_review_and_revise() -> None:
    assert _args([*BASE, "--source", "a.csv", "--source", "b.md"]).source == [
        "a.csv", "b.md",
    ]  # fmt: skip
    assert _args(BASE).source == []
    revise = _args(["revise", "d.md", "--model", "m", "-o", "r.md", "--until-clean",
                    "structure", "--source", "a.csv", "--depth", "deep"])  # fmt: skip
    assert (revise.source, revise.depth) == (["a.csv"], "deep")


def test_a_web_address_as_source_is_refused_offline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _args([*BASE, "--offline", "--source", "https://example.org/t.csv"])
    assert exc.value.code == 2
    assert "--offline rules out fetching the source" in capsys.readouterr().err
    _args([*BASE, "--offline", "--source", "t.csv"])  # a file is fine


async def test_the_sources_are_read_and_reach_the_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    draft = tmp_path / "draft.md"
    draft.write_text(TEXT)
    table = tmp_path / "t.csv"
    table.write_text("run,coverage\nrun2,0.914\n")
    seen: dict[str, Any] = {}

    async def fake_review(_doc: Any, **kwargs: Any) -> ReviewResult:
        seen.update(kwargs)
        return ReviewResult(summary="x")

    monkeypatch.setattr("andamentum.whetstone.review.review_document", fake_review)
    args = _args(["review", str(draft), "--model", "stub:none", "-o",
                  str(tmp_path / "r.md"), "--source", str(table), "--depth", "quick",
                  "--no-references"])  # fmt: skip
    await cli_mod._run(args, Console(stderr=True))
    [source] = seen["sources"]
    assert source.name == str(table)
    assert source.text == "run,coverage\nrun2,0.914\n"
    assert seen["depth"] == "quick"


async def test_an_unreadable_source_exits_three_before_any_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    draft = tmp_path / "draft.md"
    draft.write_text(TEXT)

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no review may start")

    monkeypatch.setattr("andamentum.whetstone.review.review_document", boom)
    args = _args(["review", str(draft), "--model", "stub:none", "-o",
                  str(tmp_path / "r.md"), "--source", str(tmp_path / "missing.csv"),
                  "--no-references"])  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        await cli_mod._run(args, Console(stderr=True))
    assert exc.value.code == 3
    assert [p.name for p in tmp_path.iterdir()] == ["draft.md"]  # no baseline left


def test_decision_model_is_refused_beside_an_explicit_type(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _args([*BASE, "--document-type", "essay", "--decision-model", "n:9b"])
    assert exc.value.code == 2
    assert "already settles" in capsys.readouterr().err
