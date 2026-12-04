"""``run``: every case is put to the decision model and to the LLM.

The gate is ``Gate.shadow()``: the decision model's answer is recorded, the LLM
decides. One call at a time. ``records.jsonl`` gets one line per case and a rerun
skips the cases already in it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx

from ...decisions import DecisionModel
from ..ask import _decision_question, ask
from ..errors import QuestionError
from ..record import jsonl_recorder
from ..types import Gate
from .tasks import Task

CASES_FILE = "cases.jsonl"
RECORDS_FILE = "records.jsonl"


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
    transport: httpx.AsyncBaseTransport | None = None,
) -> RunSummary:
    if repeat and not decision_model:
        raise QuestionError("repeat needs a decision model")
    question = task.question()
    cases = read_cases(cases_dir)
    if limit is not None:
        cases = cases[:limit]
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / RECORDS_FILE
    done = {record["case_id"] for record in read_records(records_path)}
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
                record=captured.append,
            )
            total = time.perf_counter() - started
            if len(captured) != 1:
                raise QuestionError(f"expected one record, got {len(captured)}")
            entry = captured[0]
            entry.update(task=task.name, case_id=case["id"], label=case["label"])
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
