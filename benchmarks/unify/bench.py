"""Development benchmark for the one reviewer and the one write loop.

Two measures. The reviewer measure plants known errors into papers by code and
counts how many a review finds. The writer measure writes a paper from a
project's inputs and scores it by code checks and by a judge model.

    fetch      download the three data sets into --data
    plant      write planted copies of a tier's review documents (no model)
    review     review planted copies with one or more arms
    score      count found plants, other findings, calls, tokens, seconds
    write      write one paper per project with one or more systems
    judge      code checks, form score and pairwise comparison of the papers
    selfcheck  three tests that the writer measure works
    report     print the tables of finished runs

Arms and systems are registries (``ARMS``, ``SYSTEMS``); a name that is not
registered is a usage error. Exit codes: 0, 2 usage, 3 data missing, 4 a run
failed. Reports hold counts and scores, never text of a document.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
SETS = ("ai_scientist", "paperaudit", "paperwritingbench")
TIERS = ("smoke", "dev", "holdout")
DOCS_AT_ONCE = 3  # documents reviewed or written at the same time
JUDGE_CALLS_AT_ONCE = 4
MAX_OUTPUT_TOKENS = 32_000  # one call: the server's default (4096 on Bedrock) cuts a paper
MODEL_CALLS_AT_ONCE = 4  # every agent run of the process, whatever the library's own fan-out
QUOTE_LIMIT = 400  # a longer quote does not count for recall
PLANTS_PER_DOC = 5
FORM_CALLS = 3

AI_URL = "https://github.com/SakanaAI/AI-Scientist"
PA_REPO = "mayiwen/PaperAudit_Dataset"
PA_ROOT = "PaperAudit_Origin_Data"
PA_EDITS = "paper_synth_gpt-5-2025-08-07.json"
PWB_REPO = "yiwen-song/PaperWritingBench"
PWB_FILES = ("idea_sparse.md", "experimental_log.md", "figures/info.json")


class UsageError(Exception):
    """A wrong argument: exit 2."""


class DataMissing(Exception):
    """A data set or a run folder is not there: exit 3."""


class RunFailed(Exception):
    """A model call or a download failed: exit 4."""


# ── small helpers ────────────────────────────────────────────────────────


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slug(doc_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", doc_id)


def read_json(path: Path) -> Any:
    if not path.exists():
        raise DataMissing(f"{path} is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def manifest() -> dict[str, Any]:
    return read_json(MANIFEST)


def tier_entries(measure: str, tier: str, limit: int | None) -> list[dict[str, str]]:
    return manifest()[measure][tier][:limit]


def sources_block(sources: dict[str, str]) -> str:
    return "\n\n".join(f"=== {name} ===\n{text}" for name, text in sources.items())


def _one(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise DataMissing(
            f"{folder}/{pattern}: {len(found)} matches, expected 1 (run `fetch`)"
        )
    return found[0]


def _checked(path: Path, entry: dict[str, str]) -> Path:
    if not path.exists():
        raise DataMissing(f"{entry['id']}: {path.name} is missing (run `fetch`)")
    if entry.get("sha256") and sha256(path) != entry["sha256"]:
        raise DataMissing(f"{entry['id']}: {path.name} differs from the manifest")
    return path


# ── data sets: fetch ─────────────────────────────────────────────────────


def _provenance(folder: Path, *, title: str, lines: list[str], files: list[Path]) -> None:
    rows = [
        f"| `{p.relative_to(folder)}` | {p.stat().st_size} | `{sha256(p)}` |"
        for p in sorted(files)
    ]
    text = [f"# {title}", "", *lines, "", "| File | Bytes | sha256 |", "|---|---|---|", *rows]
    (folder / "PROVENANCE.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def _entries_of(prefix: str) -> list[str]:
    m = manifest()
    measure = "write" if prefix == "paperwritingbench" else "review"
    ids = [e["id"] for tier in TIERS for e in m[measure][tier]]
    return sorted({i.split("/", 1)[1] for i in ids if i.startswith(prefix + "/")})


def fetch_ai_scientist(data: Path) -> None:
    folder, revision = data / "ai_scientist", manifest()["revisions"]["ai_scientist"]
    repo = folder / "repo"
    if not repo.exists():
        folder.mkdir(parents=True, exist_ok=True)
        steps = [
            ["git", "init", "-q", str(repo)],
            ["git", "-C", str(repo), "remote", "add", "origin", AI_URL],
            ["git", "-C", str(repo), "sparse-checkout", "set", "example_papers",
             "review_ai_scientist/parsed_ai_papers"],
            ["git", "-C", str(repo), "fetch", "-q", "--depth", "1", "--filter=blob:none",
             "origin", revision],
            ["git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD"],
        ]  # fmt: skip
        for step in steps:
            done = subprocess.run(step, capture_output=True, text=True)
            if done.returncode:
                raise RunFailed(f"{' '.join(step[:4])}: {done.stderr.strip()}")
    files = [
        *repo.glob("review_ai_scientist/parsed_ai_papers/manual_papers/*.txt"),
        *repo.glob("example_papers/*/notes.txt"),
        *repo.glob("example_papers/*/run_*/final_info.json"),
        repo / "LICENSE",
    ]
    _provenance(
        folder,
        title="AI Scientist example papers",
        lines=[
            f"- Source: {AI_URL} (folders `example_papers` and "
            "`review_ai_scientist/parsed_ai_papers`, sparse checkout)",
            f"- Pinned commit: `{revision}`",
            f"- Downloaded: {time.strftime('%Y-%m-%d')}",
            "- Licence as declared (`LICENSE` at that commit): The AI Scientist Source "
            "Code License, version 1.0, based on the Responsible AI Source Code License "
            "v1.1. It grants reproduction and derivative works, requires the licence "
            "with any distribution, and forbids named uses (among them producing "
            "scientific manuscripts with no disclosure that they are machine-generated).",
            "- Citation: Lu, Lu, Lange, Foerster, Clune, Ha. The AI Scientist: Towards "
            "Fully Automated Open-Ended Scientific Discovery. arXiv:2408.06292.",
            "- Usage rule: local evaluation only. No text of these papers goes into a "
            "committed file, a test, a report or a commit message.",
        ],
        files=files,
    )


def fetch_paperaudit(data: Path) -> None:
    from huggingface_hub import snapshot_download

    folder, revision = data / "paperaudit", manifest()["revisions"]["paperaudit"]
    patterns = [
        f"{PA_ROOT}/{paper}-*/{name}"
        for paper in _entries_of("paperaudit")  # "ICLR_25/194": venue and paper number
        for name in ("paper_final.json", PA_EDITS)
    ]
    snapshot_download(
        PA_REPO, repo_type="dataset", revision=revision, local_dir=folder,
        allow_patterns=patterns,
    )  # fmt: skip
    _provenance(
        folder,
        title="PaperAudit (the papers of the tiers, without PDFs and images folders)",
        lines=[
            f"- Source: https://huggingface.co/datasets/{PA_REPO}",
            f"- Pinned revision: `{revision}`",
            f"- Downloaded: {time.strftime('%Y-%m-%d')}",
            "- Licence as declared (dataset card, `license:` field): apache-2.0. The "
            "papers are conference submissions and keep their authors' rights.",
            "- Citation: the dataset card names no citation.",
            "- Usage rule: local evaluation only, do not redistribute.",
        ],
        files=[*folder.glob(f"{PA_ROOT}/*/*/*.json")],
    )


def fetch_paperwritingbench(data: Path) -> None:
    import zipfile

    from huggingface_hub import HfFileSystem

    folder = data / "paperwritingbench"
    revision = manifest()["revisions"]["paperwritingbench"]
    wanted = {pid: f"datasets/{pid.split('_')[0]}/papers/{pid}/" for pid in _entries_of(SETS[2])}
    missing = {
        pid: root for pid, root in wanted.items()
        if not (folder / pid / "experimental_log.md").exists()
    }  # fmt: skip
    if missing:
        # datasets.zip is 1.1 GB; the file system reads the wanted members by byte range.
        remote = HfFileSystem().open(
            f"datasets/{PWB_REPO}@{revision}/datasets.zip", "rb", block_size=2**20
        )
        with zipfile.ZipFile(remote) as archive:  # type: ignore[arg-type]
            names = set(archive.namelist())
            for pid, root in missing.items():
                members = {f"{root}raw_materials/{n}": n for n in PWB_FILES}
                members[f"{root}{pid}.pdf"] = "paper.pdf"
                for member, local in members.items():
                    if member not in names:
                        raise RunFailed(f"{pid}: {member} is not in datasets.zip")
                    target = folder / pid / local
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
    _provenance(
        folder,
        title="PaperWritingBench (the projects of the tiers)",
        lines=[
            f"- Source: https://huggingface.co/datasets/{PWB_REPO} (`datasets.zip`, "
            "members read by byte range; per project the sparse idea, the experimental "
            "log, the figure captions and the published PDF)",
            f"- Pinned revision: `{revision}`",
            f"- Downloaded: {time.strftime('%Y-%m-%d')}",
            "- Licence as declared (dataset card, `license:` field): apache-2.0. The "
            "PDFs are CVPR 2025 and ICLR 2025 papers and keep their own rights.",
            "- Citation: Song, Song, Pfister, Yoon. PaperOrchestra: A Multi-Agent "
            "Framework for Automated AI Research Paper Writing. arXiv:2604.05018.",
            "- Usage rule: local evaluation only, do not redistribute.",
            "- Derived: `reference.md` beside a `paper.pdf` (from `fetch --convert`).",
        ],
        files=[p for p in folder.glob("*/**/*") if p.is_file() and p.name != "reference.md"],
    )


async def convert_references(data: Path, tier: str) -> int:
    """Convert the reference PDFs of one tier to markdown (docling: slow, large)."""
    from andamentum.harvest import extract

    done = 0
    for entry in tier_entries("write", tier, None):
        folder = data / entry["id"]
        if not (folder / "reference.md").exists():
            text = await extract(_checked(folder / "paper.pdf", {"id": entry["id"]}))
            (folder / "reference.md").write_text(text, encoding="utf-8")
            done += 1
    return done


FETCHERS: dict[str, Callable[[Path], None]] = {
    "ai_scientist": fetch_ai_scientist,
    "paperaudit": fetch_paperaudit,
    "paperwritingbench": fetch_paperwritingbench,
}

# ── data sets: load ──────────────────────────────────────────────────────


@dataclass
class Doc:
    """One review document: its text, its sources, and the set's own edits."""

    id: str
    text: str
    sources: dict[str, str] = field(default_factory=dict)
    edits: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Project:
    """One writing project: the inputs and, when converted, the published paper."""

    id: str
    sources: dict[str, str]
    reference: str | None


_HEADING = re.compile(r"(?m)^(ABSTRACT|\d+ [A-Z][A-Z ,:&-]{3,})$")


# PDF conversion leaves a few control characters in a parsed paper; a Word file cannot hold
# them and every arm opens the paper through one. A space keeps every offset.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def load_doc(data: Path, entry: dict[str, str]) -> Doc:
    kind, name = entry["id"].split("/", 1)
    if kind == "ai_scientist":
        repo = data / "ai_scientist" / "repo"
        parsed = repo / "review_ai_scientist" / "parsed_ai_papers" / "manual_papers"
        text = _checked(_one(parsed, f"*_{name}.txt"), entry).read_text(encoding="utf-8")
        paper = repo / "example_papers" / name
        files = [paper / "notes.txt", *sorted(paper.glob("run_*/final_info.json"))]
        sources = {
            str(p.relative_to(paper)): p.read_text(encoding="utf-8") for p in files if p.exists()
        }
        # The parsed text has bare section lines; mark them as headings for every arm.
        return Doc(entry["id"], _HEADING.sub(r"## \1", _CONTROL.sub(" ", text)), sources)
    if kind == "paperaudit":
        venue, number = name.split("/")
        folder = _one(data / "paperaudit" / PA_ROOT / venue, f"{number}-*")
        paper = json.loads(_checked(folder / "paper_final.json", entry).read_text("utf-8"))
        text = "\n\n".join(c["text"] for c in paper["content"] if c["type"] == "text")
        log = read_json(folder / PA_EDITS)["audit_log"]
        return Doc(entry["id"], text, {}, log["edits"])
    raise UsageError(f"unknown document set in {entry['id']!r}")


def load_project(data: Path, entry: dict[str, str]) -> Project:
    folder = data / entry["id"]
    _checked(folder / "experimental_log.md", entry)
    sources = {n: (folder / n).read_text(encoding="utf-8") for n in PWB_FILES}
    reference = folder / "reference.md"
    return Project(
        entry["id"], sources, reference.read_text("utf-8") if reference.exists() else None
    )


# An interval ``X (L-U)`` in a text, for the planter (it changes the upper bound).
_INTERVAL = re.compile(
    r"(\d+(?:\.\d+)?)%?\s*\((?:95% CI:?\s*)?(\d+(?:\.\d+)?)%?\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)%?\)"
)

# ── code checks: the gate's own checks, over the harness's source dict ──


def _as_sources(sources: dict[str, str]) -> list[Any]:
    from andamentum.whetstone import Source

    return [Source(name, text) for name, text in sources.items()]


def check_numbers(text: str, sources: dict[str, str]) -> list[str]:
    from andamentum.whetstone import unmatched_numbers

    return unmatched_numbers(text, _as_sources(sources)) if sources else []


def check_intervals(text: str, sources: dict[str, str]) -> list[str]:
    from andamentum.whetstone import unsupported_intervals

    return unsupported_intervals(text, _as_sources(sources)) if sources else []


def check_placeholders(text: str, sources: dict[str, str]) -> list[str]:
    from andamentum.whetstone import placeholders

    return placeholders(text)


CHECKS: dict[str, Callable[[str, dict[str, str]], list[str]]] = {
    "numbers": check_numbers,
    "intervals": check_intervals,
    "placeholders": check_placeholders,
}


def run_checks(text: str, sources: dict[str, str]) -> dict[str, int]:
    return {name: len(check(text, sources)) for name, check in CHECKS.items()}


# ── planting ─────────────────────────────────────────────────────────────


@dataclass
class Edit:
    """One planted error: ``text[start:end]`` of the clean copy becomes ``new``."""

    kind: str
    start: int
    end: int
    new: str
    needs_sources: bool = False
    source_file: str = ""
    source_key: str = ""
    note: str = ""


_DEC = re.compile(r"(?<![\w.,])\d+\.\d+(?![\w]|\.\d)")
_FLIPS = [("higher", "lower"), ("increase", "decrease"), ("increases", "decreases"),
          ("increased", "decreased"), ("better", "worse")]  # fmt: skip
_FLIP = {a: b for pair in _FLIPS for a, b in (pair, pair[::-1])}
_FLIP_RE = re.compile(r"\b(" + "|".join(_FLIP) + r")\b", re.IGNORECASE)
_LABEL = re.compile(r"\b(Table|Figure) (\d+)\b(?!\s*[:.]\s)")
_CITATION = re.compile(r"\([A-Z][^()\n]{2,80}?\d{4}[a-z]?\)")


class Planter:
    """Plants errors into one clean text; every choice comes from ``rng``."""

    def __init__(self, text: str, sources: dict[str, str], rng: random.Random) -> None:
        self.text, self.sources, self.rng = text, sources, rng
        self.inputs = sources_block(sources)
        self.edits: list[Edit] = []
        self.values = [v for name, s in sources.items() for v in _json_values(name, s)]
        self.candidates = self.eligible = 0

    def free(self, start: int, end: int) -> bool:
        """True when the span is clear of earlier edits and can be named uniquely."""
        if any(start < e.end + 80 and end > e.start - 80 for e in self.edits):
            return False
        return unique_target(self.text, start, end) is not None

    def decimals(self, lo: int = 0, hi: int | None = None) -> list[re.Match[str]]:
        found = list(_DEC.finditer(self.text, lo, len(self.text) if hi is None else hi))
        ok = [m for m in found if self.free(m.start(), m.end())]
        self.candidates, self.eligible = self.candidates + len(found), self.eligible + len(ok)
        self.rng.shuffle(ok)
        return ok

    def matched(self) -> list[tuple[re.Match[str], tuple[str, str, float], float]]:
        """Decimals of the text that a value of a source JSON gives, with the scale."""
        out = []
        for m in self.decimals():
            x, places = float(m.group()), len(m.group().split(".")[1])
            for value in self.values:
                scale = next(
                    (s for s in (1.0, 100.0) if abs(value[2] * s - x) <= 0.5 * 10**-places), None
                )
                if scale:
                    out.append((m, value, scale))
                    break
        return out

    def absent(self, written: str) -> bool:
        return bool(check_numbers(written, self.sources)) and written not in self.text

    def scaled(self, m: re.Match[str], kind: str, **more: Any) -> Edit | None:
        x, places = float(m.group()), len(m.group().split(".")[1])
        for _ in range(8):
            factor = self.rng.choice([self.rng.uniform(0.5, 0.85), self.rng.uniform(1.15, 1.6)])
            new = f"{x * factor:.{places}f}"
            if new != m.group() and (not self.sources or self.absent(new)):
                return Edit(kind, m.start(), m.end(), new, **more)
        return None

    def wrong_number(self, note: str = "") -> Edit | None:
        for m, (name, key, _), _scale in self.matched():
            edit = self.scaled(m, "wrong_number", needs_sources=True, source_file=name,
                               source_key=key, note=note)  # fmt: skip
            if edit:
                return edit
        return None

    def broken_interval(self) -> Edit | None:
        for m in _INTERVAL.finditer(self.text):
            places = len(m.group(3).split(".")[1]) if "." in m.group(3) else 0
            upper = f"{float(m.group(3)) * self.rng.uniform(1.3, 1.8):.{places}f}"
            if self.free(m.start(3), m.end(3)) and upper != m.group(3):
                return Edit("broken_interval", m.start(3), m.end(3), upper, needs_sources=True)
        return self.wrong_number(note="no interval in the text: fell back from broken_interval")

    def wrong_run(self) -> Edit | None:
        for m, (name, key, _), scale in self.matched():
            places, leaf = len(m.group().split(".")[1]), key.rsplit(".", 1)[-1]
            others = [
                (n, k, f"{v * scale:.{places}f}")
                for n, k, v in self.values
                if (n, k) != (name, key) and f"{v * scale:.{places}f}" != m.group()
            ]
            same = [o for o in others if o[1].rsplit(".", 1)[-1] == leaf] or others
            if same:
                n, k, new = self.rng.choice(same)
                return Edit("wrong_run", m.start(), m.end(), new, True, n, k)
        return None

    def scale_slip(self) -> Edit | None:
        for m, (name, key, _), _scale in self.matched():
            x, places = float(m.group()), len(m.group().split(".")[1])
            forms = [f"{x * 10:.{max(places - 1, 0)}f}", f"{x / 10:.{places + 1}f}"]
            self.rng.shuffle(forms)
            for new in forms:
                if self.absent(new):
                    return Edit("scale_slip", m.start(), m.end(), new, True, name, key)
        return None

    def abstract_body(self) -> Edit | None:
        top = re.search(r"(?i)\babstract\b", self.text)
        body = re.search(r"(?i)\bintroduction\b", self.text[top.end() :] if top else "")
        if not top or not body:
            return None
        cut = top.end() + body.start()
        for m in self.decimals(top.end(), cut):
            if m.group() in self.text[cut:]:
                edit = self.scaled(m, "abstract_body")
                if edit and edit.new not in self.text:
                    return edit
        return None

    def direction_flip(self) -> Edit | None:
        found = list(_FLIP_RE.finditer(self.text))
        self.rng.shuffle(found)
        for m in found:
            near = self.text[max(0, m.start() - 60) : m.end() + 60]
            if re.search(r"\d", near) and self.free(m.start(), m.end()):
                new = _FLIP[m.group().lower()]
                new = new.capitalize() if m.group()[0].isupper() else new
                return Edit("direction_flip", m.start(), m.end(), new)
        return None

    def wrong_label(self) -> Edit | None:
        found = list(_LABEL.finditer(self.text))
        self.rng.shuffle(found)
        for m in found:
            others = sorted({o.group(2) for o in found if o.group(1) == m.group(1)} - {m.group(2)})
            if others and self.free(m.start(2), m.end(2)):
                return Edit("wrong_label", m.start(2), m.end(2), self.rng.choice(others))
        return None

    def placeholder(self) -> Edit | None:
        cites = [m for m in _CITATION.finditer(self.text) if self.free(m.start(), m.end())]
        if cites:
            m = self.rng.choice(cites)
            return Edit("placeholder", m.start(), m.end(), "[CITE]")
        for m in self.decimals():
            return Edit("placeholder", m.start(), m.end(), "[TO FILL]")
        return None


KINDS = ("wrong_number", "broken_interval", "wrong_run", "scale_slip",
         "abstract_body", "direction_flip", "wrong_label", "placeholder")  # fmt: skip


def _json_values(name: str, text: str) -> list[tuple[str, str, float]]:
    """Every number of a JSON source as (file, key path, value)."""
    if not name.endswith(".json"):
        return []
    out: list[tuple[str, str, float]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                walk(child, f"{path}.{key}" if path else str(key))
        elif isinstance(node, list):
            for i, child in enumerate(node):
                walk(child, f"{path}.{i}")
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            out.append((name, path, float(node)))

    walk(json.loads(text), "")
    return out


def unique_target(text: str, start: int, end: int) -> tuple[int, int] | None:
    """The span, widened until its string occurs exactly once in *text*."""
    for pad in range(0, 81, 8):
        a, b = max(0, start - pad), min(len(text), end + pad)
        if text.count(text[a:b]) == 1:
            return a, b
    return None


def plant_generated(doc: Doc, *, index: int, rng: random.Random) -> tuple[list[Edit], dict]:
    """Five errors of the eight kinds, the kinds in rotation over the documents."""
    planter, skipped = Planter(doc.text, doc.sources, rng), 0
    for j in range(PLANTS_PER_DOC):
        first = (index * PLANTS_PER_DOC + j) % len(KINDS)
        for step in range(len(KINDS)):
            kind = KINDS[(first + step) % len(KINDS)]
            edit = getattr(planter, kind)()
            if edit:
                if step and not edit.note:
                    edit.note = f"fell back from {KINDS[first]}"
                planter.edits.append(edit)
                break
        else:
            skipped += 1
    counts = {"skipped": skipped, "number_candidates": planter.candidates,
              "number_candidates_eligible": planter.eligible}  # fmt: skip
    return planter.edits, counts


def plant_from_set(doc: Doc, *, rng: random.Random) -> tuple[list[Edit], dict]:
    """Five of the set's own edits, spread over its corruption types."""
    by_type: dict[str, list[Edit]] = {}
    usable = 0
    for record in doc.edits:
        find, new = record["target_find"], record["replacement"]
        if doc.text.count(find) != 1 or find == new:
            continue
        usable += 1
        start = doc.text.index(find)
        a = next((i for i, (x, y) in enumerate(zip(find, new)) if x != y), min(len(find), len(new)))
        z = next((i for i, (x, y) in enumerate(zip(find[a:][::-1], new[a:][::-1])) if x != y),
                 min(len(find), len(new)) - a)  # fmt: skip
        while a and not find[a - 1].isspace():  # widen to whole words
            a -= 1
        while z and not find[len(find) - z].isspace():
            z -= 1
        edit = Edit(record["corruption_type"], start + a, start + len(find) - z,
                    new[a : len(new) - z], note=str(record.get("difficulty", "")))  # fmt: skip
        by_type.setdefault(edit.kind, []).append(edit)
    for edits in by_type.values():
        rng.shuffle(edits)
    chosen: list[Edit] = []
    types = sorted(by_type)
    rng.shuffle(types)
    while len(chosen) < PLANTS_PER_DOC and any(by_type.values()):
        for kind in types:
            pool = by_type[kind]
            while pool and len(chosen) < PLANTS_PER_DOC:
                edit = pool.pop()
                if not any(edit.start < c.end and edit.end > c.start for c in chosen):
                    chosen.append(edit)
                    break
    return chosen, {"set_edits": len(doc.edits), "set_edits_usable": usable,
                    "skipped": PLANTS_PER_DOC - len(chosen)}  # fmt: skip


def apply_edits(text: str, edits: list[Edit]) -> tuple[str, list[dict[str, Any]]]:
    """The planted text and one record per plant, with its span in that text."""
    parts: list[str] = []
    plants: list[dict[str, Any]] = []
    pos = length = 0
    for edit in sorted(edits, key=lambda e: e.start):
        parts += [text[pos : edit.start], edit.new]
        length += edit.start - pos
        target = unique_target(text, edit.start, edit.end) or (edit.start, edit.end)
        plants.append({
            **asdict(edit), "original": text[edit.start : edit.end],
            "target": text[target[0] : target[1]], "clean_start": edit.start,
            "clean_end": edit.end, "start": length, "end": length + len(edit.new),
        })  # fmt: skip
        length += len(edit.new)
        pos = edit.end
    return "".join(parts) + text[pos:], plants


def cmd_plant(args: argparse.Namespace) -> int:
    out: Path = args.out
    summary: dict[str, Any] = {"tier": args.tier, "seed": args.seed, "documents": []}
    generated = 0
    for entry in tier_entries("review", args.tier, args.limit):
        doc = load_doc(args.data, entry)
        rng = random.Random(f"{args.seed}:{doc.id}")
        if doc.edits:
            edits, counts = plant_from_set(doc, rng=rng)
        else:
            edits, counts = plant_generated(doc, index=generated, rng=rng)
            generated += 1
        planted, plants = apply_edits(doc.text, edits)
        clean_counts = run_checks(doc.text, doc.sources)
        for plant, edit in zip(plants, sorted(edits, key=lambda e: e.start)):
            alone = run_checks(apply_edits(doc.text, [edit])[0], doc.sources)
            plant["raises"] = [n for n in CHECKS if alone[n] > clean_counts[n]]
        folder = out / slug(doc.id)
        (folder / "sources").mkdir(parents=True, exist_ok=True)
        (folder / "clean.md").write_text(doc.text, encoding="utf-8")
        (folder / "planted.md").write_text(planted, encoding="utf-8")
        for name, text in doc.sources.items():
            (folder / "sources" / slug(name)).write_text(text, encoding="utf-8")
        write_json(folder / "plants.json", plants)
        summary["documents"].append({
            "id": doc.id, "chars": len(doc.text), "sources": len(doc.sources),
            "plants": [{k: p[k] for k in ("kind", "needs_sources", "raises", "note")}
                       for p in plants], **counts,
        })  # fmt: skip
    write_json(out / "plant.json", summary)
    print(render_plant(summary))
    return 0


def load_planted(folder: Path) -> list[dict[str, Any]]:
    docs = []
    for item in read_json(folder / "plant.json")["documents"]:
        sub = folder / slug(item["id"])
        sources = {p.name: p.read_text("utf-8") for p in sorted((sub / "sources").glob("*"))}
        docs.append({"id": item["id"], "path": sub / "planted.md", "sources": sources,
                     "plants": read_json(sub / "plants.json")})  # fmt: skip
    return docs


# ── model calls: one meter for every call ────────────────────────────────


@dataclass
class Meter:
    """Sums the usage of every agent run made while it is the current meter."""

    step: str
    log: Path | None = None
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


_METER: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("meter", default=None)
_installed = False


def install_meter() -> None:
    """Wrap ``pydantic_ai.Agent.run`` once so that every run reports to the meter.

    A reviewer may report a request count but no tokens; this reads both
    from the usage of each run. A run that raises is not counted.
    """
    global _installed
    if _installed:
        return
    from pydantic_ai import Agent

    original = Agent.run
    gates: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}

    async def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        if loop not in gates:
            gates[loop] = asyncio.Semaphore(MODEL_CALLS_AT_ONCE)
        async with gates[loop]:
            start = time.monotonic()
            result = await original(self, *args, **kwargs)
        meter = _METER.get()
        if meter is not None:
            usage = result.usage() if callable(result.usage) else result.usage
            meter.requests += usage.requests
            meter.input_tokens += usage.input_tokens or 0
            meter.output_tokens += usage.output_tokens or 0
            if meter.log is not None:
                record = {
                    "ts": round(time.time(), 3), "step": meter.step,
                    "model": getattr(self.model, "model_name", str(self.model)),
                    "seconds": round(time.monotonic() - start, 1), "requests": usage.requests,
                    "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                }  # fmt: skip
                with meter.log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
        return result

    Agent.run = run  # type: ignore[method-assign]
    _installed = True


async def metered(step: str, log: Path | None, work: Awaitable[Any]) -> tuple[Any, dict]:
    """Await *work* under a new meter; return its result and the usage."""
    install_meter()
    meter = Meter(step, log)

    async def inner() -> Any:
        _METER.set(meter)
        return await work

    start = time.monotonic()
    result = await asyncio.create_task(inner())  # a task: its own context
    usage = {"seconds": round(time.monotonic() - start, 1), "requests": meter.requests,
             "input_tokens": meter.input_tokens, "output_tokens": meter.output_tokens}  # fmt: skip
    return result, usage


async def text_call(
    model: Any, *, instructions: str, prompt: str, thinking: Any = None
) -> str:
    """One plain-text model call. A text cut at the output limit raises."""
    from andamentum.core.agents import run_text

    return (
        await run_text(prompt, model=model, instructions=instructions,
                       max_tokens=MAX_OUTPUT_TOKENS, thinking=thinking)
    ).text.strip()


async def gather_limited(jobs: Sequence[Callable[[], Awaitable[Any]]], limit: int) -> list[Any]:
    gate = asyncio.Semaphore(limit)

    async def one(job: Callable[[], Awaitable[Any]]) -> Any:
        async with gate:
            return await job()

    return await asyncio.gather(*(one(j) for j in jobs), return_exceptions=True)


def _failures(results: list[Any], names: list[str]) -> int:
    failed = [(n, r) for n, r in zip(names, results) if isinstance(r, BaseException)]
    for name, error in failed:
        print(f"error: {name}: {type(error).__name__}: {error}", file=sys.stderr)
    return 4 if failed else 0


# ── reviewer measure: arms, review, score ────────────────────────────────

Arm = Callable[..., Awaitable[dict[str, Any]]]
ARMS: dict[str, Arm] = {}


def arm(name: str) -> Callable[[Arm], Arm]:
    def register(fn: Arm) -> Arm:
        ARMS[name] = fn
        return fn

    return register


def _new_arm(depth: str) -> Arm:
    async def run(path: Path, sources: dict[str, str], *, model: str) -> dict[str, Any]:
        """The new reviewer at one depth, with the sources of the document when it has any."""
        from andamentum.whetstone import Source, open_source
        from andamentum.whetstone.pipeline.criteria import criterion_set_for
        from andamentum.whetstone.review import review_text

        document = await open_source(str(path))
        try:
            result = await review_text(
                document, model=model, sources=[Source(n, t) for n, t in sources.items()],
                criteria=criterion_set_for("academic"), depth=depth,  # type: ignore[arg-type]
            )  # fmt: skip
        finally:
            document.cleanup()
        findings = [
            {"title": f.title, "severity": f.severity, "source": f.source,
             "text": f"{f.title}\n{f.rationale}\n{f.fix}",
             "quotes": [{"text": q.text, "start": q.char_start, "end": q.char_end}
                        for q in f.quotes if not q.source]}
            for f in result.findings
        ]  # fmt: skip
        m = result.metrics
        return {"findings": findings, "llm_calls": m.llm_calls,
                "failed_criteria": len(result.failed_criteria), "degraded": result.degraded,
                "quotes_unanchored": m.quotes_unanchored, "quotes_repaired": m.quotes_repaired,
                "quotes_dropped": m.quotes_dropped}  # fmt: skip

    return run


for _depth in ("quick", "standard", "deep"):
    ARMS[f"new-{_depth}"] = _new_arm(_depth)


# The reviewer reads a projection of the file (blank lines collapse), so its
# offsets drift from the file's by up to a few hundred characters.
OFFSET_DRIFT = 2000


def locate_quotes(findings: list[dict[str, Any]], text: str) -> None:
    """Replace each quote by ``{"text", "chars", "start", "end"}`` in *text*.

    A quote that comes as a dict carries the reviewer's offsets in its own
    text. Those are not the file's, so the quote is looked up in the file near
    them (then anywhere); a plain-string quote is looked up anywhere. Offsets
    are ``None`` when the quote is not found.
    """
    from andamentum.core.text_match import find_span

    for finding in findings:
        spans = []
        for quote in finding.pop("quotes"):
            hint = None
            if isinstance(quote, dict):
                hint, quote = quote["start"], quote["text"]
            match = None
            if quote.strip():
                if hint is not None:
                    window = (max(0, hint - OFFSET_DRIFT), min(len(text), hint + OFFSET_DRIFT))
                    match = find_span(quote, text, within=window)
                match = match or find_span(quote, text)
            spans.append({"text": quote, "chars": len(quote),
                          "start": match.start if match else None,
                          "end": match.end if match else None})  # fmt: skip
        finding["quotes"] = spans


def _registered(names: list[str], registry: dict[str, Any], what: str) -> list[str]:
    for name in names:
        if name not in registry:
            raise UsageError(f"unknown {what} {name!r}; registered: {', '.join(registry)}")
    return names


async def cmd_review(args: argparse.Namespace) -> int:
    arms = _registered(args.arm, ARMS, "arm")
    docs = load_planted(args.planted)[: args.limit]
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", {"planted": str(args.planted), "model": args.model})

    async def one(name: str, doc: dict[str, Any]) -> None:
        target = out / name / f"{slug(doc['id'])}.json"
        if target.exists():
            return  # finished in an earlier run
        step = f"review:{name}:{doc['id']}"
        work = ARMS[name](doc["path"], doc["sources"], model=args.model)
        record, usage = await metered(step, out / "log.jsonl", work)
        locate_quotes(record["findings"], doc["path"].read_text("utf-8"))
        write_json(target, {"id": doc["id"], "arm": name, "model": args.model, **usage, **record})
        print(f"{step}: {len(record['findings'])} findings, {usage['seconds']} s", flush=True)

    pairs = [(name, doc) for name in arms for doc in docs]
    results = await gather_limited([lambda p=p: one(*p) for p in pairs], DOCS_AT_ONCE)
    return _failures(results, [f"{n}:{d['id']}" for n, d in pairs])


def _overlaps(quote: dict[str, Any], start: int, end: int) -> bool:
    if quote["start"] is None:
        return False
    return quote["start"] < max(end, start + 1) and quote["end"] > start


def _sentence(text: str, start: int, end: int) -> tuple[int, int]:
    breaks = [m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n{2,}", text)]
    return max([b for b in breaks if b <= start], default=0), min(
        [b for b in breaks if b >= end], default=len(text)
    )


def score_review(plants: list[dict], findings: list[dict], text: str) -> dict[str, Any]:
    """Which plants one review found, and which findings matched a plant.

    Found: a quote of at most ``QUOTE_LIMIT`` characters overlaps the planted
    span. Near (reported apart, never part of recall): the finding's text holds
    the planted string and one of its short quotes lies in the same sentence.
    """
    short = [[q for q in f["quotes"] if q["chars"] <= QUOTE_LIMIT] for f in findings]
    found, near, matched = [], [], set()
    for plant in plants:
        hits = {i for i, qs in enumerate(short)
                if any(_overlaps(q, plant["start"], plant["end"]) for q in qs)}  # fmt: skip
        matched |= hits
        found.append(bool(hits))
        lo, hi = _sentence(text, plant["start"], plant["end"])
        near.append(not hits and len(plant["new"]) >= 3 and any(
            plant["new"] in f["text"] and any(_overlaps(q, lo, hi) for q in qs)
            for f, qs in zip(findings, short)
        ))  # fmt: skip
    quotes = [q for f in findings for q in f["quotes"]]
    return {
        "found": found, "near": near, "findings": len(findings), "matched": len(matched),
        "no_located_quote": sum(1 for f in findings if all(q["start"] is None for q in f["quotes"])),
        "quotes": len(quotes), "quotes_not_located": sum(1 for q in quotes if q["start"] is None),
        "quotes_too_long": sum(1 for q in quotes if q["chars"] > QUOTE_LIMIT),
    }  # fmt: skip


def _tally(table: dict[str, list[int]], key: str, found: bool) -> None:
    cell = table.setdefault(key, [0, 0])
    cell[0] += found
    cell[1] += 1


def cmd_score(args: argparse.Namespace) -> int:
    run: Path = args.run
    planted = load_planted(Path(read_json(run / "run.json")["planted"]))
    result: dict[str, Any] = {"model": read_json(run / "run.json")["model"], "arms": {}}
    for folder in sorted(p for p in run.iterdir() if p.is_dir()):
        groups: dict[str, list[int]] = {}
        sums = dict.fromkeys(("findings", "matched", "no_located_quote", "quotes",
                              "quotes_not_located", "quotes_too_long", "near"), 0)  # fmt: skip
        usage: dict[str, list[float]] = {}
        reviews = crashed = 0
        for doc in planted:
            path = folder / f"{slug(doc['id'])}.json"
            if not path.exists():
                continue
            review = read_json(path)
            reviews += 1
            crashed += review.get("failed_criteria", 0)
            one = score_review(doc["plants"], review["findings"], doc["path"].read_text("utf-8"))
            for plant, hit in zip(doc["plants"], one["found"]):
                _tally(groups, "all", hit)
                _tally(groups, "kind:" + plant["kind"], hit)
                _tally(groups, "with sources" if plant["needs_sources"] else "document only", hit)
                _tally(groups, "set:" + doc["id"].split("/")[0], hit)
            sums["near"] += sum(one["near"])
            for key in sums.keys() - {"near"}:
                sums[key] += one[key]
            for key in ("seconds", "requests", "input_tokens", "output_tokens"):
                usage.setdefault(key, []).append(review[key])
        result["arms"][folder.name] = {
            "reviews": reviews, "recall": groups, **sums,
            "other_findings": sums["findings"] - sums["matched"],
            "unanchored_dropped_by_reviewer": "not available",
            "criteria_that_crashed": crashed,
            "per_review": {k: round(statistics.mean(v), 1) for k, v in usage.items()},
            "total": {k: round(sum(v), 1) for k, v in usage.items()},
        }  # fmt: skip
    write_json(run / "score.json", result)
    print(render_score(result))
    return 0


# ── writer measure: systems, write, judge, selfcheck ─────────────────────

System = Callable[..., Awaitable[str | tuple[str, dict[str, Any]]]]
SYSTEMS: dict[str, System] = {}


def system(name: str) -> Callable[[System], System]:
    def register(fn: System) -> System:
        SYSTEMS[name] = fn
        return fn

    return register


@system("single")
async def system_single(
    project: Project, *, model: Any, out: Path | None = None, thinking: Any = None
) -> str:
    """One draft call, no loop: the baseline anything cleverer must beat."""
    from andamentum.paper.prompts import WRITE_INSTRUCTIONS

    return await text_call(
        model, instructions=WRITE_INSTRUCTIONS, prompt=sources_block(project.sources),
        thinking=thinking,
    )  # fmt: skip


def _round_record(record: Any) -> dict[str, Any]:
    """A round as plain data; the review is kept as counts, not as findings."""
    data = record.model_dump(mode="json", exclude={"review"})
    data["findings"] = len(record.review.findings)
    data["review_requests"] = record.review.metrics.llm_calls
    return data


@system("loop")
async def system_loop(
    project: Project, *, model: Any, out: Path | None = None, gate_model: Any = None,
    thinking: Any = None,
) -> tuple[str, dict[str, Any]]:  # fmt: skip
    """The draft of ``single`` (its file when present, else one call), then the one revise
    loop: ``revise_document(depth="standard", max_rounds=2)``. Returns the final text and
    the round records. The gate's judge is ``gate_model`` (default: the writer's model);
    it is never the scoring judge."""
    from andamentum.whetstone import RevisionSpec, revise_document

    first = out / "single" / f"{slug(project.id)}.md" if out is not None else None
    reused = first is not None and first.exists()
    draft = first.read_text("utf-8") if reused and first else await system_single(project, model=model, thinking=thinking)
    rounds = out / "loop" / f"{slug(project.id)}.rounds" if out is not None else None
    result = await revise_document(
        draft, model=model, sources=_as_sources(project.sources), depth="standard",
        spec=RevisionSpec(check="structure", max_rounds=2), judge_model=gate_model,
        confirm_own_draft=True, out=rounds, thinking=thinking,
    )  # fmt: skip
    record = {
        "draft_reused_from_single": reused, "draft": draft,
        "stop": result.stop, "reason": result.reason, "revisions_kept": result.revisions_kept,
        "left_for_authors": result.left_for_authors,
        "rounds": [_round_record(r) for r in result.rounds],
    }  # fmt: skip
    return result.text, record


async def write_drafts(
    projects: list[Project], systems: list[str], *, model: Any, out: Path,
    gate_model: Any = None, thinking: Any = None,
) -> int:  # fmt: skip
    async def one(name: str, project: Project) -> None:
        target = out / name / f"{slug(project.id)}.md"
        if target.exists():
            return
        step = f"write:{name}:{project.id}"
        extra: dict[str, Any] = {"gate_model": gate_model} if name == "loop" else {}
        extra["thinking"] = thinking
        made, usage = await metered(
            step, out / "log.jsonl", SYSTEMS[name](project, model=model, out=out, **extra)
        )
        text, record = made if isinstance(made, tuple) else (made, {})
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target.with_suffix(".json"), {
            "id": project.id, "system": name, **usage,
            **({"gate_model": str(gate_model or model), "loop": record} if record else {}),
        })  # fmt: skip
        target.write_text(text, encoding="utf-8")
        print(f"{step}: {len(text.split())} words, {usage['seconds']} s", flush=True)

    results: list[Any] = []
    pairs = [(name, p) for name in systems for p in projects]
    for name in systems:  # in the order given: ``loop`` reads the draft ``single`` wrote
        batch = [p for n, p in pairs if n == name]
        results += await gather_limited([lambda p=p: one(name, p) for p in batch], DOCS_AT_ONCE)
    return _failures(results, [f"{n}:{p.id}" for n, p in pairs])


async def cmd_write(args: argparse.Namespace) -> int:
    systems = _registered(args.system, SYSTEMS, "system")
    entries = tier_entries("write", args.tier, args.limit)
    projects = [load_project(args.data, e) for e in entries]
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "run.json", {"tier": args.tier, "model": str(args.model),
                                        "limit": args.limit, "thinking": args.thinking,
                                        "gate_model": str(args.gate_model or args.model)})  # fmt: skip
    return await write_drafts(
        projects, systems, model=args.model, out=args.out, gate_model=args.gate_model,
        thinking=args.thinking,
    )  # fmt: skip


_SECTIONS = ("abstract", "introduction", "method", "result", "discussion|conclusion")
_TABLE = re.compile(r"(?m)(?:^\|.*\n?)+")


def draft_checks(text: str, project: Project) -> dict[str, Any]:
    """The code checks of one draft (or of the reference) against the inputs."""
    headings = " ".join(re.findall(r"(?m)^#+\s*(.+)$", text)).lower()
    tables = [set(_DEC.findall(t)) for t in _TABLE.findall(project.sources[PWB_FILES[1]])]
    tables = [t for t in tables if t]
    words = len(text.split())
    return {
        **run_checks(text, project.sources), "words": words,
        "word_ratio": round(words / len(project.reference.split()), 2) if project.reference else None,
        "sections_present": sum(1 for s in _SECTIONS if re.search(s, headings)),
        "tables": len(tables),
        "tables_used": sum(1 for t in tables if any(n in text for n in t)),
    }  # fmt: skip


JUDGE_CRITERIA = [
    ("agrees with the input", "Every number and claim agrees with the INPUT."),
    ("complete", "Nothing in the INPUT that matters to a reader is missing."),
    ("clear", "The text is clear and well organised."),
]
FORM_FIELDS = {"Soundness": 4, "Presentation": 4, "Contribution": 4, "Overall": 10,
               "Confidence": 5}  # fmt: skip
FORM_INSTRUCTIONS = """\
You review a paper for a machine learning conference. You get the INPUT the paper \
was written from (the idea, the experimental log, the figure captions) and the \
PAPER. Judge the paper as a paper written from that input: a number or a result \
that the input does not hold counts against soundness.

Answer with these lines and nothing else:
Soundness: an integer from 1 (poor) to 4 (excellent)
Presentation: an integer from 1 to 4
Contribution: an integer from 1 to 4
Overall: an integer from 1 (strong reject) to 10 (award quality)
Confidence: an integer from 1 to 5
Strength: one sentence (one line per strength)
Weakness: one sentence (one line per weakness)"""


def parse_form(answer: str) -> dict[str, int]:
    """The five scores of a form answer. A missing or out-of-range field raises."""
    scores: dict[str, int] = {}
    for name, top in FORM_FIELDS.items():
        m = re.search(rf"(?mi)^\W*{name}\W*?:\W*(\d+)", answer)
        if not m or not 1 <= int(m.group(1)) <= top:
            raise RunFailed(f"form answer has no valid line for {name}")
        scores[name] = int(m.group(1))
    return scores


async def compare(a: str, b: str, *, context: str, model: Any) -> dict[str, Any]:
    """Pairwise comparison in both orders; the winner is ``a``, ``b`` or ``tie``."""
    from andamentum.llm_judge import Criterion, judge_compare

    criteria = [Criterion(name=n, description=d) for n, d in JUDGE_CRITERIA]
    result = await judge_compare(a, b, criteria=criteria, context=context, model=model)
    return {"winner": result.winner, "order_consistent": result.order_consistent}


class Judge:
    """Judge calls of one run folder, each kept in a file so a rerun continues."""

    def __init__(self, out: Path, model: Any) -> None:
        self.out, self.model = out, model
        self.gate = asyncio.Semaphore(JUDGE_CALLS_AT_ONCE)

    async def _kept(self, key: str, work: Callable[[], Awaitable[Any]]) -> Any:
        path = self.out / "judge" / f"{slug(key)}.json"
        if path.exists():
            return read_json(path)
        async with self.gate:
            value, usage = await metered(f"judge:{key}", self.out / "log.jsonl", work())
        write_json(path, {**value, **usage})
        return value

    async def form(self, key: str, text: str, project: Project) -> dict[str, float]:
        prompt = f"INPUT:\n{sources_block(project.sources)}\n\nPAPER:\n{text}"

        async def once() -> dict[str, int]:
            return parse_form(
                await text_call(self.model, instructions=FORM_INSTRUCTIONS, prompt=prompt)
            )

        answers = await asyncio.gather(
            *(self._kept(f"form-{key}-{k}", once) for k in range(FORM_CALLS))
        )
        return {name: round(statistics.mean(a[name] for a in answers), 2) for name in FORM_FIELDS}

    async def pair(self, key: str, a: str, b: str, project: Project) -> dict[str, Any]:
        if a == b:
            return {"winner": "same text", "order_consistent": True}
        context = sources_block(project.sources)
        return await self._kept(
            f"pair-{key}", lambda: compare(a, b, context=context, model=self.model)
        )


def _run_projects(run: Path, data: Path) -> tuple[list[Project], dict[str, dict[str, str]]]:
    """The projects of a write run and its drafts as ``{system: {project id: text}}``."""
    info = read_json(run / "run.json")
    projects = [load_project(data, e) for e in tier_entries("write", info["tier"], info["limit"])]
    drafts = {
        folder.name: {p.id: (folder / f"{slug(p.id)}.md").read_text("utf-8") for p in projects
                      if (folder / f"{slug(p.id)}.md").exists()}
        for folder in sorted(run.iterdir()) if folder.is_dir() and folder.name in SYSTEMS
    }  # fmt: skip
    return projects, drafts


async def judge_rounds(run: Path, judge: Judge, project: Project) -> list[dict[str, Any]]:
    """Each kept revision of the ``loop`` against the text before it, in both orders.

    The gate's decision is the premise (the revision was kept); the scoring judge, which
    is never the gate's model, says whether it agrees. ``a`` is the text before, ``b`` the
    revision, so ``b`` is agreement."""
    info = run / "loop" / f"{slug(project.id)}.json"
    if not info.exists():
        return []
    record = read_json(info)["loop"]
    folder = run / "loop" / f"{slug(project.id)}.rounds"
    text, rows = record["draft"], []
    for entry in record["rounds"]:
        gate = entry["gate"]
        if not gate or not gate["kept"]:
            continue
        revised = (folder / f"round-{entry['round']:02d}" / "revision.md").read_text("utf-8")
        verdict = await judge.pair(f"round-{slug(project.id)}-{entry['round']}", text, revised, project)
        rows.append({"round": entry["round"], **verdict})
        text = revised
    return rows


async def cmd_judge(args: argparse.Namespace) -> int:
    run: Path = args.run
    projects, drafts = _run_projects(run, args.data)
    judge = Judge(run, args.judge_model)
    rows: list[dict[str, Any]] = []

    async def one(project: Project) -> None:
        row: dict[str, Any] = {"id": project.id, "systems": {}, "pairs": {}}
        if project.reference:
            row["reference"] = draft_checks(project.reference, project)
        for name, texts in drafts.items():
            if project.id not in texts:
                continue
            text, key = texts[project.id], f"{name}-{project.id}"
            entry: dict[str, Any] = {"checks": draft_checks(text, project)}
            entry["form"] = await judge.form(key, text, project)
            if project.reference:  # a: the draft, b: the published paper
                entry["against_reference"] = await judge.pair(
                    f"{key}-reference", text, project.reference, project
                )
            row["systems"][name] = entry
        names = sorted(row["systems"])
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                row["pairs"][f"{a} against {b}"] = await judge.pair(
                    f"{a}-{b}-{project.id}", drafts[a][project.id], drafts[b][project.id], project
                )
        row["rounds"] = await judge_rounds(run, judge, project)
        rows.append(row)

    results = await asyncio.gather(*(one(p) for p in projects), return_exceptions=True)
    failed = _failures(list(results), [p.id for p in projects])
    result = {"judge_model": str(args.judge_model), "projects": sorted(rows, key=lambda r: r["id"])}
    write_json(run / "judge.json", result)
    print(render_judge(result))
    return failed


def damage_numbers(text: str, sources: dict[str, str], rng: random.Random, n: int = 10) -> str:
    """Change up to *n* decimals to values the sources do not hold; nothing else."""
    planter = Planter(text, sources, rng)
    for m in planter.decimals():
        edit = planter.scaled(m, "damage")
        if edit:
            planter.edits.append(edit)
        if len(planter.edits) == n:
            break
    return apply_edits(text, planter.edits)[0]


def remove_section(text: str) -> str:
    """The text without its longest ``##`` section."""
    parts = re.split(r"(?m)^(?=## )", text)
    sections = [p for p in parts if p.startswith("## ")]
    return text.replace(max(sections, key=len), "", 1) if sections else text


async def cmd_selfcheck(args: argparse.Namespace) -> int:
    """Does the writer measure work? Three tests on ``single`` drafts."""
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", {"tier": args.tier, "model": str(args.model),
                                   "limit": args.limit})  # fmt: skip
    projects = [load_project(args.data, e) for e in tier_entries("write", args.tier, args.limit)]
    if await write_drafts(projects, ["single"], model=args.model, out=out):
        return 4
    judge = Judge(out, args.judge_model)

    async def one(project: Project) -> dict[str, Any]:
        draft = (out / "single" / f"{slug(project.id)}.md").read_text("utf-8")
        rng = random.Random(f"selfcheck:{project.id}")
        numbers, cut = damage_numbers(draft, project.sources, rng), remove_section(draft)
        row: dict[str, Any] = {
            "id": project.id,
            # a: the damaged copy, b: the draft. The draft must win.
            "numbers_damage": await judge.pair(f"numbers-{project.id}", numbers, draft, project),
            "section_damage": await judge.pair(f"section-{project.id}", cut, draft, project),
            "repeat": await judge.pair(f"numbers-again-{project.id}", numbers, draft, project),
            "numbers_check_rose": len(check_numbers(numbers, project.sources))
            > len(check_numbers(draft, project.sources)),
        }
        if project.reference:  # a: the draft, b: the published paper
            row["reference"] = await judge.pair(
                f"reference-{project.id}", draft, project.reference, project
            )
            row["form_draft"] = await judge.form(f"single-{project.id}", draft, project)
            row["form_reference"] = await judge.form(
                f"reference-{project.id}", project.reference, project
            )
        return row

    results = await asyncio.gather(*(one(p) for p in projects), return_exceptions=True)
    failed = _failures(list(results), [p.id for p in projects])
    rows = [r for r in results if isinstance(r, dict)]

    def share(test: Callable[[dict[str, Any]], bool], of: list[dict[str, Any]]) -> float | None:
        return round(sum(map(test, of)) / len(of), 2) if of else None

    with_ref = [r for r in rows if "reference" in r]
    shares = {
        "reference_beats_draft": share(lambda r: r["reference"]["winner"] == "b", with_ref),
        "reference_scores_higher": share(
            lambda r: r["form_reference"]["Overall"] > r["form_draft"]["Overall"], with_ref),
        "numbers_damage_loses": share(lambda r: r["numbers_damage"]["winner"] == "b", rows),
        "section_damage_loses": share(lambda r: r["section_damage"]["winner"] == "b", rows),
        "numbers_check_rose": share(lambda r: r["numbers_check_rose"], rows),
        "repeat_agrees": share(
            lambda r: r["repeat"]["winner"] == r["numbers_damage"]["winner"], rows),
    }  # fmt: skip
    bars = {"reference_beats_draft": 0.5, "reference_scores_higher": 0.5,
            "numbers_damage_loses": 0.8, "section_damage_loses": 0.5,
            "numbers_check_rose": 1.0, "repeat_agrees": 0.8}  # fmt: skip
    result = {
        "judge_model": str(args.judge_model), "projects": rows, "shares": shares, "bars": bars,
        # A bar of 0.5 means "in most projects": more than half.
        "passed": {k: None if v is None else (v > 0.5 if bars[k] == 0.5 else v >= bars[k])
                   for k, v in shares.items()},
    }  # fmt: skip
    write_json(out / "selfcheck.json", result)
    print(render_selfcheck(result))
    return failed


# ── report ───────────────────────────────────────────────────────────────


def _table(header: list[str], rows: list[list[Any]]) -> str:
    cells = [header, *[["" if c is None else str(c) for c in row] for row in rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in cells)


def render_plant(summary: dict[str, Any]) -> str:
    kinds: dict[str, list[int]] = {}
    for doc in summary["documents"]:
        for plant in doc["plants"]:
            cell = kinds.setdefault(plant["kind"], [0, 0, 0, 0])
            cell[0] += 1
            for i, name in enumerate(CHECKS, 1):
                cell[i] += name in plant["raises"]
    docs = summary["documents"]
    eligible = sum(d.get("number_candidates_eligible", 0) for d in docs)
    candidates = sum(d.get("number_candidates", 0) for d in docs)
    usable = sum(d.get("set_edits_usable", 0) for d in docs)
    own = sum(d.get("set_edits", 0) for d in docs)
    return "\n".join([
        f"planted: tier {summary['tier']}, seed {summary['seed']}, {len(docs)} documents, "
        f"{sum(len(d['plants']) for d in docs)} plants, "
        f"{sum(d['skipped'] for d in docs)} skipped",
        f"number candidates that could be named uniquely: {eligible} of {candidates}; "
        f"edits of the set that applied exactly once: {usable} of {own}",
        _table(["kind", "plants", *[f"raises {n}" for n in CHECKS]],
               [[k, *v] for k, v in sorted(kinds.items())]),
    ])  # fmt: skip


def render_score(result: dict[str, Any]) -> str:
    blocks = [f"reviewer measure, model {result['model']}"]
    for name, a in result["arms"].items():
        per, total = a["per_review"], a["total"]
        share = f"{a['matched'] / a['findings']:.2f}" if a["findings"] else "n/a"
        blocks += [
            f"\narm {name}: {a['reviews']} reviews",
            _table(["plants", "found", "of", "recall"],
                   [[k, f, n, f"{f / n:.2f}"] for k, (f, n) in
                    sorted(a["recall"].items(), key=lambda kv: (kv[0] != "all", kv[0]))]),
            f"near only (not in recall): {a['near']}",
            f"findings: {a['findings']}; matched a plant: {a['matched']} (precision {share}); "
            f"other: {a['other_findings']} "
            f"({a['other_findings'] / max(a['reviews'], 1):.1f} per review)",
            f"findings with no located quote: {a['no_located_quote']}; quotes: {a['quotes']}, "
            f"not located {a['quotes_not_located']}, over {QUOTE_LIMIT} characters "
            f"{a['quotes_too_long']}; dropped by the reviewer itself: "
            f"{a['unanchored_dropped_by_reviewer']}",
            f"review criteria that crashed and gave no findings: {a['criteria_that_crashed']}",
            _table(["", "requests", "input tokens", "output tokens", "seconds"],
                   [[label, *[v.get(k) for k in ("requests", "input_tokens", "output_tokens",
                                                 "seconds")]]
                    for label, v in (("per review", per), ("total", total))]),
        ]  # fmt: skip
    return "\n".join(blocks)


def render_judge(result: dict[str, Any]) -> str:
    rows, pairs = [], []
    for project in result["projects"]:
        entries = dict(project["systems"])
        if "reference" in project:
            entries["(reference)"] = {"checks": project["reference"]}
        for name, e in entries.items():
            c, form, ref = e["checks"], e.get("form", {}), e.get("against_reference", {})
            rows.append([project["id"], name, c["numbers"], c["intervals"], c["placeholders"],
                         c["words"], c["word_ratio"], c["sections_present"],
                         f"{c['tables_used']}/{c['tables']}", form.get("Overall"),
                         form.get("Soundness"), ref.get("winner"), ref.get("order_consistent")])  # fmt: skip
        pairs += [[project["id"], k, v["winner"], v["order_consistent"]]
                  for k, v in project["pairs"].items()]  # fmt: skip
    head = ["project", "system", "numbers", "intervals", "placeholders", "words", "ratio",
            "sections", "tables used", "overall", "soundness", "against reference",
            "order consistent"]  # fmt: skip
    text = f"writer measure, judge {result['judge_model']}\n" + _table(head, rows)
    if pairs:
        text += "\n\n" + _table(["project", "pair (a against b)", "winner", "order consistent"], pairs)
    rounds = [[p["id"], r["round"], r["winner"], r["order_consistent"]]
              for p in result["projects"] for r in p.get("rounds", [])]  # fmt: skip
    if rounds:
        text += "\n\nkept revisions (a: text before, b: revision)\n" + _table(
            ["project", "round", "winner", "order consistent"], rounds)
    bar = loop_bar(result)
    if bar:
        text += "\n\nloop against single: " + ", ".join(f"{k} {v}" for k, v in bar.items())
    return text


def loop_bar(result: dict[str, Any]) -> dict[str, Any] | None:
    """The loop bar of BENCHMARK.md section 6 from a judge result; ``None`` without a loop.

    ``loop`` against ``single`` is read from the pair of each project (a: loop, b: single);
    the same text counts as a tie. The counts of a kept revision come from the gate records."""
    pairs = [p["pairs"]["loop against single"] for p in result["projects"]
             if "loop against single" in p["pairs"]]  # fmt: skip
    if not pairs:
        return None
    not_lost = sum(1 for v in pairs if v["winner"] in ("a", "tie", "same text"))
    consistent = [v for v in pairs if v["winner"] != "same text"]
    return {
        "projects": len(pairs),
        "wins": sum(v["winner"] == "a" for v in pairs),
        "ties": sum(v["winner"] in ("tie", "same text") for v in pairs),
        "losses": sum(v["winner"] == "b" for v in pairs),
        "not_lost": not_lost, "needed": 8 if len(pairs) == 12 else None,
        "order_consistent": sum(bool(v["order_consistent"]) for v in consistent),
        "compared": len(consistent),
    }  # fmt: skip


def render_selfcheck(result: dict[str, Any]) -> str:
    rows = [[k, v, result["bars"][k], {True: "pass", False: "FAIL", None: "not run"}[
        result["passed"][k]]] for k, v in result["shares"].items()]  # fmt: skip
    return f"self-check, judge {result['judge_model']}, {len(result['projects'])} projects\n" + (
        _table(["test", "share", "bar", "result"], rows)
    )


RENDERERS = {"plant.json": render_plant, "score.json": render_score,
             "judge.json": render_judge, "selfcheck.json": render_selfcheck}  # fmt: skip


def cmd_report(args: argparse.Namespace) -> int:
    shown = 0
    for run in args.runs:
        for name, render in RENDERERS.items():
            if (run / name).exists():
                print(f"== {run.name}/{name}\n{render(read_json(run / name))}\n")
                shown += 1
    if not shown:
        raise DataMissing("no plant.json, score.json, judge.json or selfcheck.json in those folders")
    return 0


# ── command line ─────────────────────────────────────────────────────────


def cmd_fetch(args: argparse.Namespace) -> int:
    for name in args.set or SETS:
        try:
            FETCHERS[name](args.data)
        except (OSError, RuntimeError) as error:
            raise RunFailed(f"fetch {name}: {error}") from error
        print(f"fetched {name} into {args.data / name}")
    if args.convert:
        print(f"converted {asyncio.run(convert_references(args.data, args.convert))} references")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench.py", description=(__doc__ or "").split("\n\n")[0],
        epilog="examples:\n"
        "  bench.py fetch\n"
        "  bench.py plant --tier smoke --seed 1 -o benchmarks/unify/results/planted-smoke\n"
        "  bench.py review --planted benchmarks/unify/results/planted-smoke --arm new-standard "
        "--model bedrock:MODEL -o benchmarks/unify/results/review-smoke",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, **flags: bool) -> argparse.ArgumentParser:
        p = commands.add_parser(name)
        if flags.get("data"):
            p.add_argument("--data", type=Path, default=Path("data/benchmarks"),
                           help="folder of the fetched data sets")  # fmt: skip
        if flags.get("tier"):
            p.add_argument("--tier", choices=TIERS, required=True)
        if flags.get("limit"):
            p.add_argument("--limit", type=int, help="only the first N documents")
        if flags.get("out"):
            p.add_argument("-o", "--out", type=Path, required=True, help="run folder")
        if flags.get("model"):
            p.add_argument("--model", required=True, help="writer or reviewer model")
        if flags.get("judge"):
            p.add_argument("--judge-model", required=True, help="scoring judge model")
        return p

    p = add("fetch", data=True)
    p.add_argument("--set", action="append", choices=SETS, help="default: all three")
    p.add_argument("--convert", choices=TIERS, metavar="TIER",
                   help="also convert the reference PDFs of this tier (slow)")  # fmt: skip
    p = add("plant", data=True, tier=True, limit=True, out=True)
    p.add_argument("--seed", type=int, required=True)
    p = add("review", limit=True, out=True, model=True)
    p.add_argument("--planted", type=Path, required=True, help="folder written by `plant`")
    p.add_argument("--arm", action="append", required=True, help=f"one of: {', '.join(ARMS)}")
    add("score").add_argument("run", type=Path, help="folder written by `review`")
    p = add("write", data=True, tier=True, limit=True, out=True, model=True)
    p.add_argument("--gate-model", help="model of the loop's gate judge (default: --model)")
    p.add_argument("--thinking", choices=("none", "low", "medium", "high"),
                   help="thinking level asked of the model in every call (default: none asked)")  # fmt: skip
    p.add_argument("--system", action="append", required=True,
                   help=f"one of: {', '.join(SYSTEMS)}")  # fmt: skip
    add("judge", data=True, judge=True).add_argument("run", type=Path, help="folder of `write`")
    add("selfcheck", data=True, tier=True, limit=True, out=True, model=True, judge=True)
    add("report").add_argument("runs", type=Path, nargs="+", help="run folders")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = globals()[f"cmd_{args.command}"]
    try:
        result = command(args)
        return asyncio.run(result) if asyncio.iscoroutine(result) else result
    except UsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except DataMissing as error:
        print(f"error: {error}", file=sys.stderr)
        return 3
    except RunFailed as error:
        print(f"error: {error}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
