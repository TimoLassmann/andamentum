"""``run``: every case is put to the decision model and to the LLM.

The gate is ``Gate.shadow()``: the decision model's answer is recorded, the LLM
decides. One call at a time. ``records.jsonl`` gets one line per case and a rerun
skips the cases already in it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx

from ...decisions import DecisionModel
from ..ask import _decision_question, ask
from ..errors import QuestionError
from ..record import jsonl_recorder
from ..types import Gate, Question
from .tasks import THINKING_LEVELS, Task

CASES_FILE = "cases.jsonl"
RECORDS_FILE = "records.jsonl"
LABELS_FILE = "labels.tsv"

# What ``run --thinking`` accepts. pydantic-ai's unified ``thinking`` setting is
# dropped for an Ollama model whose profile does not declare thinking support
# (models/__init__.py, ``prepare_request``), so the level goes in the
# provider-specific ``openai_reasoning_effort``, which Ollama's OpenAI-compatible
# endpoint takes as ``reasoning_effort``. ``none`` turns thinking off where the
# model can; a model that always thinks (gpt-oss) takes low, medium or high.


def thinking_settings(level: str | None, *, model: str) -> dict[str, str] | None:
    """The ``model_settings`` for a thinking level; None is the provider default.

    Only an ``ollama:`` or ``openai:`` model reads the setting. Another model
    would ignore it while every record claimed the level, so it is refused.
    """
    if level is None:
        return None
    if not model.startswith(("ollama:", "openai:")):
        raise QuestionError(
            f"--thinking is sent as reasoning_effort, which only an ollama: or "
            f"openai: model reads; {model!r} would ignore it"
        )
    if level not in THINKING_LEVELS:
        raise QuestionError(
            f"unknown thinking level {level!r}; one of {list(THINKING_LEVELS)}"
        )
    from andamentum.core.agents import thinking_settings as settings_for

    return settings_for(level, model=model)  # type: ignore[arg-type]


class CasesUnreadable(QuestionError):
    """The cases folder or file is missing or not in the expected shape."""


@dataclass(frozen=True)
class RunSummary:
    task: str
    cases: int
    answered: int
    skipped: int
    records: str


class _Timed:
    """The decision model, with the time its calls took added up."""

    def __init__(self, inner: DecisionModel) -> None:
        self.inner = inner
        self.name = inner.name
        self.digest = inner.digest
        self.seconds = 0.0

    async def decide(self, state, questions):
        started = time.perf_counter()
        try:
            return await self.inner.decide(state, questions)
        finally:
            self.seconds += time.perf_counter() - started


def read_cases(cases_dir: Path) -> list[dict]:
    path = cases_dir / CASES_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CasesUnreadable(f"cannot read {path}: {exc}") from exc
    cases: list[dict] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            cases.append(
                {"id": case["id"], "state": case["state"], "label": case["label"]}
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise CasesUnreadable(f"{path} line {number}: {exc!r}") from exc
    return cases


def read_labels(path: Path, *, allowed: Sequence[str]) -> dict[str, str]:
    """``labels.tsv``: ``id<TAB>sentence<TAB>label``; ``#`` lines and blank lines
    are skipped, an empty label cell means "not labelled yet", an unknown label
    names its line."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CasesUnreadable(f"cannot read {path}: {exc}") from exc
    labels: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) < 3:
            raise CasesUnreadable(
                f"{path} line {number}: expected id, sentence and label separated by tabs"
            )
        case_id, label = cells[0], cells[2].strip()
        if not label:
            continue
        if label not in allowed:
            raise CasesUnreadable(
                f"{path} line {number}: unknown label {label!r}; one of {list(allowed)}"
            )
        if case_id in labels:
            raise CasesUnreadable(f"{path} line {number}: id {case_id!r} appears twice")
        labels[case_id] = label
    return labels


def apply_labels(
    cases: list[dict], cases_dir: Path, *, question: Question
) -> list[dict]:
    """Fill the labels of ``cases`` from ``labels.tsv`` beside ``cases.jsonl``
    when there is one; refuse a case that still has no label."""
    path = cases_dir / LABELS_FILE
    if path.exists():
        if question.kind != "choice":
            raise CasesUnreadable(
                f"{path}: labels.tsv is for a question with options; "
                f"{question.name!r} is yes/no"
            )
        filled = read_labels(path, allowed=list(question.options or {}))
        unknown_ids = sorted(set(filled) - {c["id"] for c in cases})
        if unknown_ids:
            raise CasesUnreadable(
                f"{path}: id {unknown_ids[0]!r} is not in {CASES_FILE}"
                + (
                    f" (and {len(unknown_ids) - 1} more)"
                    if len(unknown_ids) > 1
                    else ""
                )
            )
        cases = [{**c, "label": filled.get(c["id"], c["label"])} for c in cases]
    missing = [c["id"] for c in cases if c["label"] is None]
    if missing:
        raise CasesUnreadable(
            f"{len(missing)} of {len(cases)} cases have no label (first: "
            f"{missing[0]!r}); fill {cases_dir / LABELS_FILE} and run again"
        )
    return cases


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CasesUnreadable(f"cannot read {path}: {exc}") from exc
    records: list[dict] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise CasesUnreadable(f"{path} line {number}: {exc}") from exc
    return records


async def run_task(
    task: Task,
    *,
    cases_dir: Path,
    out: Path,
    model: str,
    decision_model: str | None = None,
    limit: int | None = None,
    repeat: bool = False,
    thinking: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> RunSummary:
    if repeat and not decision_model:
        raise QuestionError("repeat needs a decision model")
    question = task.question()
    cases = read_cases(cases_dir)
    if limit is not None:
        cases = cases[:limit]
    cases = apply_labels(cases, cases_dir, question=question)
    settings = thinking_settings(thinking, model=model)
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / RECORDS_FILE
    earlier = read_records(records_path)
    levels = {r.get("thinking") for r in earlier}
    if levels and levels != {thinking}:
        raise QuestionError(
            f"{records_path} was written at thinking level "
            f"{sorted(str(v) for v in levels)}, not {thinking!r}; use a new folder"
        )
    done = {record["case_id"] for record in earlier}
    pending = [case for case in cases if case["id"] not in done]
    write = jsonl_recorder(records_path)
    handle = (
        await DecisionModel.open(decision_model, transport=transport)
        if decision_model
        else None
    )
    try:
        timed = _Timed(handle) if handle is not None else None
        for case in pending:
            captured: list[dict[str, object]] = []
            if timed is not None:
                timed.seconds = 0.0
            started = time.perf_counter()
            await ask(
                question,
                case["state"],
                gate=Gate.shadow(),
                decision_model=cast(DecisionModel, timed),
                model=model,
                model_settings=settings,
                record=captured.append,
            )
            total = time.perf_counter() - started
            if len(captured) != 1:
                raise QuestionError(f"expected one record, got {len(captured)}")
            entry = captured[0]
            entry.update(
                task=task.name,
                case_id=case["id"],
                label=case["label"],
                thinking=thinking,
            )
            if timed is not None:
                entry["decision_seconds"] = timed.seconds
                entry["llm_seconds"] = total - timed.seconds
                if repeat:
                    again = (
                        await timed.inner.decide(
                            case["state"], {question.name: _decision_question(question)}
                        )
                    )[question.name]
                    entry["repeat_p_true"] = again.p_true
                    entry["repeat_probabilities"] = (
                        dict(again.probabilities) if question.kind == "choice" else None
                    )
            else:
                entry["llm_seconds"] = total
            write(entry)
    finally:
        if handle is not None:
            await handle.aclose()
    return RunSummary(
        task=task.name,
        cases=len(cases),
        answered=len(pending),
        skipped=len(cases) - len(pending),
        records=str(records_path),
    )
