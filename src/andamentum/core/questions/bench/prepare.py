"""``prepare``: cases from the user's own draft files, to be labelled by hand.

A source is split at its markdown headings into sections, each section into the
sentences the production site of the task asks about (the task names that
function by dotted path), a fixed-seed sample is drawn and written as
``cases.jsonl`` (``"label": null``) and ``labels.tsv`` for a person to fill in.
Nothing is read from or written to any place but the sources and the folder.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from pathlib import Path

from .run import CASES_FILE, LABELS_FILE, CasesUnreadable
from .tasks import Task

SEED = 7
DEFAULT_CASES = 50
PLAIN_SUFFIXES = {".md", ".markdown", ".txt", ".text", ""}
_HEADING = re.compile(r"^ {0,3}#{1,6}\s+\S")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")


class PrepareError(CasesUnreadable):
    """The task cannot take cases from a draft, or the sources hold none."""


def read_source(path: Path) -> str:
    """The markdown or plain text of a source; other formats go through harvest."""
    if path.suffix.lower() in PLAIN_SUFFIXES:
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise CasesUnreadable(f"cannot read {path}: {exc}") from exc
    import asyncio

    from andamentum.harvest import extract

    try:
        return asyncio.run(extract(path))
    except Exception as exc:  # harvest raises its own family; name the file
        raise CasesUnreadable(f"cannot read {path}: {exc}") from exc


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """``(heading, body)`` pairs at ATX headings; text before the first heading
    is a section with an empty heading; a heading inside a fenced block is text."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not in_fence and _HEADING.match(line):
            sections.append((line.strip().lstrip("#").strip(), []))
        else:
            sections[-1][1].append(line)
    return [
        (heading, "\n".join(lines).strip())
        for heading, lines in sections
        if "\n".join(lines).strip()
    ]


def _one_line(text: str) -> str:
    return " ".join(text.split())


def prepare_cases(
    task: Task,
    *,
    sources: Sequence[Path],
    out: Path,
    cases: int = DEFAULT_CASES,
    seed: int = SEED,
) -> dict[str, object]:
    """Write ``cases.jsonl`` and ``labels.tsv`` into ``out``; return the counts."""
    if task.sentences_ref is None:
        raise PrepareError(f"task {task.name!r} takes no cases from a draft")
    question = task.question()
    if question.kind != "choice":
        raise PrepareError(f"task {task.name!r} is not a choice question")
    split = task.sentence_splitter()
    build = task.state_builder()
    stems = [p.stem for p in sources]
    if len(set(stems)) != len(stems):
        raise PrepareError("two sources share a file name; rename one")
    candidates: list[tuple[str, str, str]] = []
    for path in sources:
        for number, (_heading, body) in enumerate(split_sections(read_source(path))):
            for position, sentence in enumerate(split(body)):
                candidates.append(
                    (f"{path.stem}:{number}:{position}", _one_line(sentence), body)
                )
    if not candidates:
        raise PrepareError("the sources hold no sentence")
    chosen = sorted(random.Random(seed).sample(candidates, min(cases, len(candidates))))
    present = [n for n in (CASES_FILE, LABELS_FILE) if (out / n).exists()]
    if present:
        raise PrepareError(
            f"{out} already holds {', '.join(present)}; a second prepare "
            "would overwrite the labelling work in it. Use a new folder, or "
            "move or delete those files yourself."
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / CASES_FILE).open("w", encoding="utf-8") as handle:
        for case_id, sentence, body in chosen:
            handle.write(
                json.dumps(
                    {
                        "id": case_id,
                        "state": build(sentence=sentence, section_text=body),
                        "label": None,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    allowed = list(question.options or {})
    with (out / LABELS_FILE).open("w", encoding="utf-8") as handle:
        handle.write(f"# id<TAB>sentence<TAB>label; labels: {', '.join(allowed)}\n")
        for case_id, sentence, _body in chosen:
            handle.write(f"{case_id}\t{sentence}\t\n")
    return {
        "task": task.name,
        "sources": len(sources),
        "candidates": len(candidates),
        "sampled": len(chosen),
        "labels": allowed,
        "cases": str(out / CASES_FILE),
        "labels_file": str(out / LABELS_FILE),
    }
