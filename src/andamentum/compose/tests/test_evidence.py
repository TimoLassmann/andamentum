from __future__ import annotations

import pytest

from andamentum.compose.evidence import (
    RawFact,
    RawFacts,
    check_quotes,
    MAX_SOURCE_CHARS,
    extract_facts,
    find_quote,
    ingest_sources,
    stored_source_path,
)
from andamentum.compose.log import ActionLog
from andamentum.compose.schemas import Source
from andamentum.whetstone import check_confidentiality  # noqa: F401

from ._stub import install, make_brief

TEXT = "Apollo Labs will run the pilot.\nIt starts on 1   March  2027 in Perth."


def test_find_quote_exact():
    span = find_quote(TEXT, "starts on")
    assert span is not None and TEXT[span[0] : span[1]] == "starts on"


def test_find_quote_normalised_whitespace_and_case():
    span = find_quote(TEXT, "STARTS ON 1 march 2027")
    assert span is not None
    assert TEXT[span[0] : span[1]] == "starts on 1   March  2027"


def test_find_quote_absent_and_empty():
    assert find_quote(TEXT, "ends in July") is None
    assert find_quote(TEXT, "   ") is None


def test_check_quotes_drops_absent_and_numbers_globally():
    raw = [
        RawFact(statement="Apollo runs it", quote="Apollo Labs will run"),
        RawFact(statement="invented", quote="costs ten dollars"),
        RawFact(statement="Start date", quote="1 March 2027"),
    ]
    facts, dropped = check_quotes(raw, source_id="src1", text=TEXT, first_number=5)
    assert dropped == 1
    assert [f.id for f in facts] == ["f5", "f6"]
    assert facts[1].quote == "1   March  2027"
    assert TEXT[facts[0].start : facts[0].end] == facts[0].quote


async def test_extract_facts_caps_and_logs_drop(monkeypatch, tmp_path):
    many = [RawFact(statement=f"s{i}", quote="Apollo Labs") for i in range(40)]
    many.append(RawFact(statement="bad", quote="nonsense text"))
    install(monkeypatch, [RawFacts(facts=many)])
    src = Source(
        id="src1", path="a.md", title="A", sha256="0" * 64, chars=len(TEXT), kind="file"
    )
    log = ActionLog(tmp_path)
    facts, _cut = await extract_facts(
        src, TEXT, brief=make_brief(), first_number=1, model="m", log=log
    )
    assert len(facts) == 25  # capped before the quote check
    events = [r for r in log.records() if r.get("event") == "facts_dropped"]
    assert not events  # the bad one was beyond the cap


async def test_extract_facts_records_dropped(monkeypatch, tmp_path):
    install(
        monkeypatch,
        [
            RawFacts(
                facts=[
                    RawFact(statement="ok", quote="Apollo Labs"),
                    RawFact(statement="bad", quote="nonsense text"),
                ]
            )
        ],
    )
    src = Source(
        id="src2", path="a.md", title="A", sha256="0" * 64, chars=len(TEXT), kind="file"
    )
    log = ActionLog(tmp_path)
    facts, _cut = await extract_facts(
        src, TEXT, brief=make_brief(), first_number=3, model="m", log=log
    )
    assert [f.id for f in facts] == ["f3"]
    ev = [r for r in log.records() if r.get("event") == "facts_dropped"]
    assert ev and ev[0]["dropped"] == 1


async def test_ingest_markdown_and_csv(tmp_path):
    md = tmp_path / "note.md"
    md.write_text("# Apollo note\n\nThe pilot starts in March.\n", encoding="utf-8")
    csv = tmp_path / "data.csv"
    csv.write_text("year,value\n2025,1\n2026,2\n", encoding="utf-8")
    bundle = tmp_path / "b"
    sources = await ingest_sources([str(md), str(csv)], bundle_dir=bundle)
    assert [s.id for s in sources] == ["src1", "src2"]
    assert sources[0].title == "Apollo note"
    assert (
        stored_source_path(bundle, sources[0]).read_text().startswith("# Apollo note")
    )
    stored_csv = stored_source_path(bundle, sources[1])
    assert stored_csv.suffix == ".csv" and stored_csv.read_text() == csv.read_text()
    again = await ingest_sources([str(md), str(csv)], bundle_dir=bundle)
    assert [s.sha256 for s in again] == [s.sha256 for s in sources]


async def test_ingest_confidentiality_raises_unless_confirmed(tmp_path):
    f = tmp_path / "secret.md"
    f.write_text("# Doc\n\nCONFIDENTIAL - do not distribute.\n", encoding="utf-8")
    with pytest.raises(Exception):
        check_confidentiality(f.read_text())
    with pytest.raises(Exception):
        await ingest_sources([str(f)], bundle_dir=tmp_path / "b")
    got = await ingest_sources(
        [str(f)], bundle_dir=tmp_path / "b2", confirm_own_sources=True
    )
    assert len(got) == 1


async def test_extract_facts_returns_whether_the_source_was_cut(monkeypatch, tmp_path):
    install(monkeypatch, [RawFacts(facts=[]), RawFacts(facts=[])])
    src = Source(
        id="src1", path="a.md", title="A", sha256="0" * 64, chars=0, kind="file"
    )
    log = ActionLog(tmp_path)
    _, cut = await extract_facts(
        src, TEXT, brief=make_brief(), first_number=1, model="m", log=log
    )
    assert cut is False
    long_text = TEXT + "x" * MAX_SOURCE_CHARS
    _, cut = await extract_facts(
        src, long_text, brief=make_brief(), first_number=1, model="m", log=log
    )
    assert cut is True
    assert [r for r in log.records() if r.get("event") == "source_truncated"]


# -- tables as facts ---------------------------------------------------------------------

from andamentum.compose.evidence import MAX_FACTS_PER_SOURCE, table_facts  # noqa: E402


def table_source(name: str = "apollo_scores.csv") -> Source:
    return Source(
        id="src2", path=name, title=name, sha256="1" * 64, chars=0, kind="file"
    )


def test_table_rows_become_facts_without_a_model_call():
    text = "group,score\ntreatment,53.8\ncontrol,43.1\n"
    result = table_facts(table_source(), text, first_number=4)
    assert [f.id for f in result.facts] == ["f4", "f5"]
    first, second = result.facts
    assert first.statement == "apollo_scores.csv: group = treatment; score = 53.8"
    assert first.quote == "treatment,53.8" and second.quote == "control,43.1"
    for fact in result.facts:
        assert text[fact.start : fact.end] == fact.quote
        assert fact.source_id == "src2"
    assert result.notes == [] and result.cut is False


def test_a_quoted_field_with_a_comma_or_line_break_is_one_value():
    text = 'site,note\n"Perth, WA","two\nlines"\nOslo,plain\n'
    result = table_facts(table_source(), text, first_number=1)
    perth, oslo = result.facts
    assert perth.statement.endswith("site = Perth, WA; note = two\nlines")
    assert perth.quote == '"Perth, WA","two\nlines"'
    assert text[perth.start : perth.end] == perth.quote
    assert oslo.quote == "Oslo,plain" and text[oslo.start : oslo.end] == "Oslo,plain"


def test_a_tsv_file_splits_on_tabs_and_keeps_commas():
    text = "group\tscore\nA, B\t1,5\n"
    (fact,) = table_facts(table_source("apollo.tsv"), text, first_number=1).facts
    assert fact.statement == "apollo.tsv: group = A, B; score = 1,5"


def test_a_ragged_row_is_skipped_and_reported():
    text = "group,score\ntreatment,53.8\nbroken\ncontrol,43.1\n"
    result = table_facts(table_source(), text, first_number=1)
    assert [f.quote for f in result.facts] == ["treatment,53.8", "control,43.1"]
    assert result.cut is True
    (note,) = result.notes
    assert "1 row(s) skipped" in note and "line 3" in note


def test_a_long_table_is_cut_and_reported():
    rows = "".join(f"g{i},{i}\n" for i in range(MAX_FACTS_PER_SOURCE + 3))
    result = table_facts(table_source(), "group,score\n" + rows, first_number=1)
    assert len(result.facts) == MAX_FACTS_PER_SOURCE
    assert result.cut is True
    (note,) = result.notes
    assert f"first {MAX_FACTS_PER_SOURCE} rows" in note and "3 more" in note


def test_blank_lines_and_a_byte_order_mark_are_not_rows():
    text = "﻿group,score\n\ntreatment,53.8\n\n"
    (fact,) = table_facts(table_source(), text, first_number=1).facts
    assert fact.statement == "apollo_scores.csv: group = treatment; score = 53.8"
