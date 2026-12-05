"""``fetch``: download the public source, adapt it, sample a fixed set of cases.

The download goes through ``core.url_safety.fetch_with_safe_redirects`` (every
redirect checked, body capped). The raw download is not kept; ``cases.jsonl``
and ``source.json`` (URLs, licence, date, sha256, counts) are the output.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import tarfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx

from ...url_safety import fetch_with_safe_redirects
from ..errors import QuestionError
from .tasks import Task

SEED = 7
DEFAULT_CASES = 200
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024


class FetchError(QuestionError):
    """A source could not be downloaded or did not have the expected shape."""


@dataclass
class Adapted:
    """Candidate cases: ``kwargs`` for the state builder, and the label."""

    cases: list[tuple[str, dict[str, str], bool | str]] = field(default_factory=list)
    dropped: Counter[str] = field(default_factory=Counter)


def _jsonl(raw: bytes, *, where: str) -> list[dict]:
    rows: list[dict] = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise FetchError(f"{where} line {number} is not JSON: {exc}") from exc
    return rows


def adapt_scifact(files: Mapping[str, bytes]) -> Adapted:
    """Claims of the dev split with the abstract that settles them.

    The state is the claim as a finding, the rationale sentences as the quote and
    the whole abstract as the document text. SUPPORT is yes, CONTRADICT is no.
    """
    wanted: dict[str, bytes | None] = {"claims_dev.jsonl": None, "corpus.jsonl": None}
    try:
        with tarfile.open(fileobj=io.BytesIO(files["scifact"]), mode="r:gz") as tar:
            for member in tar:  # read in memory; nothing is extracted to disk
                base = member.name.rsplit("/", 1)[-1]
                if member.isfile() and base in wanted:
                    handle = tar.extractfile(member)
                    assert handle is not None
                    wanted[base] = handle.read()
    except tarfile.TarError as exc:
        raise FetchError(f"the SciFact archive is unreadable: {exc}") from exc
    for name, raw in wanted.items():
        if raw is None:
            raise FetchError(f"the SciFact archive has no {name}")
    claims = _jsonl(wanted["claims_dev.jsonl"] or b"", where="claims_dev.jsonl")
    corpus = {
        str(row["doc_id"]): row
        for row in _jsonl(wanted["corpus.jsonl"] or b"", where="corpus.jsonl")
    }
    out = Adapted()
    for claim in claims:
        evidence = claim.get("evidence") or {}
        entries = [
            (doc_id, item)
            for doc_id, items in sorted(evidence.items())
            for item in items
        ]
        if not entries:
            out.dropped["no evidence entry"] += 1
            continue
        labels = {item["label"] for _, item in entries}
        if len(labels) > 1:
            out.dropped["mixed labels"] += 1
            continue
        doc_id, item = entries[0]
        doc = corpus.get(str(doc_id))
        if doc is None:
            out.dropped["abstract missing"] += 1
            continue
        abstract: list[str] = doc["abstract"]
        indices = item["sentences"]
        if not indices or any(not 0 <= i < len(abstract) for i in indices):
            out.dropped["bad sentence index"] += 1
            continue
        out.cases.append(
            (
                f"claim-{claim['id']}",
                {
                    "issue": claim["claim"],
                    "quote": " ".join(abstract[i] for i in indices),
                    "document_text": " ".join(abstract),
                },
                labels == {"SUPPORT"},
            )
        )
    return out


CSABSTRUCT_LABELS = {"background": "background", "method": "method", "result": "result"}


def adapt_csabstruct(files: Mapping[str, bytes]) -> Adapted:
    """Sentences of the dev abstracts; the abstract is the section."""
    out = Adapted()
    # abstract_id is 0 in every row of the real file, so the row number names an abstract
    for row_number, row in enumerate(
        _jsonl(files["csabstruct-dev"], where="dev.jsonl")
    ):
        sentences: list[str] = row["sentences"]
        labels: list[str] = row["labels"]
        if len(sentences) != len(labels):
            raise FetchError(f"abstract at row {row_number} has unequal lists")
        section = " ".join(sentences)
        for position, (sentence, label) in enumerate(zip(sentences, labels)):
            mapped = CSABSTRUCT_LABELS.get(label)
            if mapped is None:
                out.dropped[f"label {label}"] += 1
                continue
            out.cases.append(
                (
                    f"{row_number}:{position}",
                    {"sentence": sentence, "section_text": section},
                    mapped,
                )
            )
    return out


PUBMED_RCT_LABELS = {
    "BACKGROUND": "background",
    "METHODS": "method",
    "RESULTS": "result",
    "CONCLUSIONS": "interpretation",
}


def adapt_pubmed_rct(files: Mapping[str, bytes]) -> Adapted:
    """Sentences of the PubMed 20k RCT dev abstracts; the abstract is the section.

    The file is text: a ``###<id>`` line opens an abstract, then one
    ``LABEL<TAB>sentence`` line per sentence, then a blank line.
    """
    out = Adapted()
    abstract_id = ""
    rows: list[tuple[str, str]] = []

    def close() -> None:
        section = " ".join(sentence for _, sentence in rows)
        for position, (label, sentence) in enumerate(rows):
            mapped = PUBMED_RCT_LABELS.get(label)
            if mapped is None:
                out.dropped[f"label {label}"] += 1
                continue
            out.cases.append(
                (
                    f"{abstract_id}:{position}",
                    {"sentence": sentence, "section_text": section},
                    mapped,
                )
            )

    for number, line in enumerate(
        files["pubmed-rct-dev"].decode("utf-8").splitlines(), start=1
    ):
        if line.startswith("###"):
            if rows:
                close()
            abstract_id, rows = line[3:].strip(), []
        elif line.strip():
            label, tab, sentence = line.partition("\t")
            if not tab or not abstract_id:
                raise FetchError(f"dev.txt line {number} is not LABEL<TAB>sentence")
            rows.append((label, sentence.strip()))
    if rows:
        close()
    return out


INVENTED_SENTENCES = Path(__file__).with_name("sentence_role_invented.jsonl")


def adapt_invented(files: Mapping[str, bytes]) -> Adapted:
    """The invented sections shipped beside this module; nothing is downloaded."""
    out = Adapted()
    for row in _jsonl(INVENTED_SENTENCES.read_bytes(), where=INVENTED_SENTENCES.name):
        sentences: list[str] = row["sentences"]
        labels: list[str] = row["labels"]
        if len(sentences) != len(labels):
            raise FetchError(f"section {row['id']!r} has unequal lists")
        section = " ".join(sentences)
        for position, (sentence, label) in enumerate(zip(sentences, labels)):
            out.cases.append(
                (
                    f"{row['id']}:{position}",
                    {"sentence": sentence, "section_text": section},
                    label,
                )
            )
    return out


ADAPTERS: dict[str, Callable[[Mapping[str, bytes]], Adapted]] = {
    "scifact": adapt_scifact,
    "csabstruct": adapt_csabstruct,
    "pubmed-rct": adapt_pubmed_rct,
    "invented": adapt_invented,
}


def sample(
    candidates: Sequence[tuple[str, dict[str, str], bool | str]], n: int, *, seed: int
) -> list[tuple[str, dict[str, str], bool | str]]:
    """``n`` candidates, as balanced across labels as the data allows; the same
    candidates and seed always give the same sample, in the same order."""
    rng = random.Random(seed)
    by_label: dict[str, list] = {}
    for item in sorted(candidates, key=lambda c: c[0]):
        by_label.setdefault(str(item[2]), []).append(item)
    for items in by_label.values():
        rng.shuffle(items)
    picked: list = []
    while len(picked) < n and any(by_label.values()):
        for key in sorted(by_label):
            if by_label[key] and len(picked) < n:
                picked.append(by_label[key].pop())
    rng.shuffle(picked)
    return picked


async def download(
    urls: Mapping[str, str], *, transport: httpx.AsyncBaseTransport | None = None
) -> tuple[dict[str, bytes], list[dict[str, object]]]:
    files: dict[str, bytes] = {}
    listing: list[dict[str, object]] = []
    async with httpx.AsyncClient(transport=transport, timeout=120.0) as client:
        for name, url in urls.items():
            response = await fetch_with_safe_redirects(
                client, url, max_bytes=MAX_DOWNLOAD_BYTES
            )
            if response.status_code != 200:
                raise FetchError(f"{url} answered HTTP {response.status_code}")
            files[name] = response.content
            listing.append(
                {
                    "name": name,
                    "url": url,
                    "bytes": len(response.content),
                    "sha256": hashlib.sha256(response.content).hexdigest(),
                }
            )
    return files, listing


async def fetch_task(
    task: Task,
    *,
    out: Path,
    cases: int = DEFAULT_CASES,
    transport: httpx.AsyncBaseTransport | None = None,
    today: date | None = None,
) -> dict[str, object]:
    """Write ``cases.jsonl`` and ``source.json`` into ``out``; return the latter."""
    files, listing = await download(task.urls, transport=transport)
    adapted = ADAPTERS[task.adapter](files)
    if not adapted.cases:
        raise FetchError(f"no usable case in the {task.name} source")
    ids = Counter(case_id for case_id, _, _ in adapted.cases)
    repeated = sorted(i for i, n in ids.items() if n > 1)
    if repeated:
        raise FetchError(
            f"the {task.name} adapter gave {len(repeated)} case ids more than "
            f"once (first: {repeated[0]!r}); run resumes by id"
        )
    chosen = sample(adapted.cases, cases, seed=SEED)
    build = task.state_builder()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for case_id, kwargs, label in chosen:
            handle.write(
                json.dumps(
                    {"id": case_id, "state": build(**kwargs), "label": label},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    source: dict[str, object] = {
        "task": task.name,
        "files": listing,
        "licence": task.licence,
        "fetched": (today or date.today()).isoformat(),
        "seed": SEED,
        "requested": cases,
        "candidates": len(adapted.cases),
        "dropped": dict(sorted(adapted.dropped.items())),
        "sampled": len(chosen),
        "label_counts": dict(Counter(str(label) for _, _, label in chosen)),
        "label_mapping": dict(task.label_mapping),
        "costly": {"label": task.costly_label, "note": task.costly_note},
    }
    (out / "source.json").write_text(
        json.dumps(source, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return source
