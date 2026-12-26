"""Evidence: ingest sources, extract quoted facts, verify the quotes.

``ingest_sources`` and ``check_quotes`` are deterministic; ``extract_facts``
is one model call per source. A fact survives only if its quote is found in
the source text, so every ``[[fN]]`` marker in a draft traces to real words.
"""

from __future__ import annotations

import csv
import hashlib
import io
import shutil
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from andamentum.harvest import extract
from andamentum.whetstone import check_confidentiality

from ._call import call_model
from .log import ActionLog
from .schemas import Brief, Fact, Source

MAX_FACTS_PER_SOURCE = 25
MAX_SOURCE_CHARS = 60000
TABULAR_SUFFIXES = (".csv", ".tsv")
SOURCES_SUBDIR = Path("evidence") / "sources"


def was_cut(chars: int) -> bool:
    """True when a source of this length is read only up to ``MAX_SOURCE_CHARS``."""
    return chars > MAX_SOURCE_CHARS


class TableFacts(NamedTuple):
    """The facts of one table, what was left out (as notes), and whether any row was."""

    facts: list[Fact]
    notes: list[str]
    cut: bool


def table_facts(
    source: Source, text: str, *, first_number: int, log: ActionLog | None = None
) -> TableFacts:
    """One fact per data row of a csv or tsv source, with no model call.

    The statement reads ``<title>: <header> = <value>; ...``; the quote is the
    row exactly as it stands in ``text`` (``text[start:end] == quote``), so the
    grounding check reads the row itself. The delimiter comes from the file
    suffix and the ``csv`` module parses it, so a quoted field may hold a comma
    or a line break. A row with another number of fields than the header is
    skipped; rows beyond ``MAX_FACTS_PER_SOURCE`` are cut. Each is named in the
    notes (and in ``log``, when given), and ``cut`` is true: nothing is left out
    silently.
    """
    delimiter = "\t" if source.path.lower().endswith(".tsv") else ","
    lines = list(io.StringIO(text, newline=""))
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    reader = csv.reader(iter(lines), delimiter=delimiter)
    header = next(reader, None)
    if not header or not any(h.strip() for h in header):
        return TableFacts([], [f"{source.title}: no header row, so no facts"], True)
    header = [h.strip().lstrip("\ufeff") for h in header]
    facts: list[Fact] = []
    skipped: list[int] = []
    beyond = 0
    previous = reader.line_num
    for row in reader:
        first, last = previous, reader.line_num  # lines [first, last) hold this row
        previous = last
        if not any(cell.strip() for cell in row):
            continue
        if len(row) != len(header):
            skipped.append(first + 1)
            continue
        if len(facts) >= MAX_FACTS_PER_SOURCE:
            beyond += 1
            continue
        start, end = offsets[first], offsets[last]
        quote = text[start:end].rstrip("\r\n")
        end = start + len(quote)
        cells = "; ".join(f"{h} = {v.strip()}" for h, v in zip(header, row))
        facts.append(
            Fact(
                id=f"f{first_number + len(facts)}",
                source_id=source.id,
                statement=f"{source.title}: {cells}",
                quote=quote,
                start=start,
                end=end,
            )
        )
    notes: list[str] = []
    if skipped:
        lines_text = ", ".join(str(n) for n in skipped)
        notes.append(
            f"{source.title}: {len(skipped)} row(s) skipped, the number of fields "
            f"differs from the header (line {lines_text})"
        )
    if beyond:
        notes.append(
            f"{source.title}: only the first {MAX_FACTS_PER_SOURCE} rows are facts; "
            f"{beyond} more row(s) were left out"
        )
    if log is not None:
        for note in notes:
            log.event(
                node="evidence", event="table_cut", source_id=source.id, note=note
            )
    return TableFacts(facts, notes, bool(notes))


EXTRACT_INSTRUCTIONS = """\
You extract facts from one source for a writer who will use them in a document.

Return up to 25 facts that matter for the stated purpose. For each fact give:
- statement: the fact in one plain sentence.
- quote: a verbatim span copied character for character from the source that \
shows the fact. Keep it short (one sentence or less). Never paraphrase the quote.

Skip anything you cannot back with a verbatim quote. Do not add outside \
knowledge. Prefer specifics (numbers, names, dates, decisions) over generalities.
"""


class RawFact(BaseModel):
    statement: str
    quote: str


class RawFacts(BaseModel):
    facts: list[RawFact]


def is_tabular(path: str) -> bool:
    return path.lower().endswith(TABULAR_SUFFIXES)


def stored_source_path(bundle_dir: str | Path, source: Source) -> Path:
    """Where ``ingest_sources`` keeps this source inside the bundle."""
    suffix = Path(source.path).suffix.lower() if is_tabular(source.path) else ".md"
    return Path(bundle_dir) / SOURCES_SUBDIR / f"{source.sha256[:8]}{suffix}"


def _title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return fallback


async def ingest_sources(
    paths: list[str],
    *,
    bundle_dir: str | Path,
    confirm_own_sources: bool = False,
) -> list[Source]:
    """Bring each file or URL into ``<bundle>/evidence/sources/`` as markdown.

    Tabular files (.csv, .tsv) are copied as-is. Each text goes through the
    confidentiality check before anything is stored; a hit raises unless
    ``confirm_own_sources`` is true. Idempotent: a file already stored under
    the same digest is not rewritten. Ids are ``src1``, ``src2`` ... in order.
    """
    target_dir = Path(bundle_dir) / SOURCES_SUBDIR
    sources: list[Source] = []
    for index, raw in enumerate(paths, start=1):
        is_url = raw.startswith(("http://", "https://"))
        if is_tabular(raw) and not is_url:
            data = Path(raw).read_bytes()
            text = data.decode("utf-8")
            digest = hashlib.sha256(data).hexdigest()
        else:
            text = await extract(raw)
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not confirm_own_sources:
            check_confidentiality(text)
        fallback = raw.rstrip("/").rsplit("/", 1)[-1] or raw
        source = Source(
            id=f"src{index}",
            path=raw,
            title=fallback if is_tabular(raw) else _title(text, fallback),
            sha256=digest,
            chars=len(text),
            kind="url" if is_url else "file",
            label=raw if is_url else Path(raw).name,
        )
        stored = stored_source_path(bundle_dir, source)
        if not stored.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
            if is_tabular(raw) and not is_url:
                shutil.copyfile(raw, stored)
            else:
                tmp = stored.with_suffix(stored.suffix + ".tmp")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(stored)
        sources.append(source)
    return sources


def _normalise(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and lowercase; map each output char to its source index."""
    out: list[str] = []
    index: list[int] = []
    pending_space = False
    for pos, ch in enumerate(text):
        if ch.isspace():
            pending_space = bool(out)
            continue
        if pending_space:
            out.append(" ")
            index.append(pos)
            pending_space = False
        for lowered in ch.lower():
            out.append(lowered)
            index.append(pos)
    return "".join(out), index


def find_quote(text: str, quote: str) -> tuple[int, int] | None:
    """Locate ``quote`` in ``text``: exact first, then whitespace- and case-normalised.

    Returns ``(start, end)`` offsets into ``text`` or ``None``.
    """
    if not quote.strip():
        return None
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    norm_text, mapping = _normalise(text)
    norm_quote, _ = _normalise(quote)
    if not norm_quote:
        return None
    pos = norm_text.find(norm_quote)
    if pos < 0:
        return None
    start = mapping[pos]
    end = mapping[pos + len(norm_quote) - 1] + 1
    return start, end


def check_quotes(
    raw_facts: list[RawFact],
    *,
    source_id: str,
    text: str,
    first_number: int,
) -> tuple[list[Fact], int]:
    """Keep the facts whose quote is in ``text``; return them and the dropped count."""
    facts: list[Fact] = []
    dropped = 0
    number = first_number
    for raw in raw_facts:
        span = find_quote(text, raw.quote)
        if span is None or not raw.statement.strip():
            dropped += 1
            continue
        facts.append(
            Fact(
                id=f"f{number}",
                source_id=source_id,
                statement=raw.statement.strip(),
                quote=text[span[0] : span[1]],
                start=span[0],
                end=span[1],
            )
        )
        number += 1
    return facts, dropped


async def extract_facts(
    source: Source,
    text: str,
    *,
    brief: Brief,
    first_number: int,
    model: str,
    log: ActionLog | None = None,
) -> tuple[list[Fact], bool]:
    """One call for one source, then the quote check: the facts and whether the source was cut.

    ``first_number`` makes ids global: pass ``len(facts_so_far) + 1``. Callers
    run sources sequentially. Facts whose quote is absent are dropped and the
    count is logged. The flag is True when the source is longer than
    ``MAX_SOURCE_CHARS``, so only its start was read; the caller tells the authors.
    """
    cut = was_cut(len(text))
    sent = text[:MAX_SOURCE_CHARS]
    message = (
        f"PURPOSE: {brief.purpose}\n"
        f"KEY MESSAGES: {'; '.join(brief.key_messages)}\n"
        f"MUST INCLUDE: {'; '.join(brief.must_include) or 'nothing specific'}\n\n"
        f"SOURCE {source.id} ({source.title}):\n{sent}"
    )
    raw = await call_model(
        model=model,
        instructions=EXTRACT_INSTRUCTIONS,
        output_type=RawFacts,
        user_message=message,
        node="evidence",
        log=log,
    )
    facts, dropped = check_quotes(
        raw.facts[:MAX_FACTS_PER_SOURCE],
        source_id=source.id,
        text=text,
        first_number=first_number,
    )
    if log is not None:
        if dropped:
            log.event(
                node="evidence",
                event="facts_dropped",
                source_id=source.id,
                dropped=dropped,
                kept=len(facts),
            )
        if cut:
            log.event(
                node="evidence",
                event="source_truncated",
                source_id=source.id,
                sent_chars=MAX_SOURCE_CHARS,
                chars=len(text),
            )
    return facts, cut
