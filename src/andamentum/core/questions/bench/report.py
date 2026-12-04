"""``report``: offline, no model. Reads ``records.jsonl`` and prints the numbers."""

from __future__ import annotations

from pathlib import Path

from .run import RECORDS_FILE, CasesUnreadable, read_records
from .stats import Costly, summarise
from .tasks import get_task


def build_report(directory: Path) -> dict:
    path = directory / RECORDS_FILE
    if not path.exists():
        raise CasesUnreadable(f"no {RECORDS_FILE} in {directory}")
    records = read_records(path)
    if not records:
        raise CasesUnreadable(f"{path} has no records")
    tasks = {r["task"] for r in records}
    if len(tasks) != 1:
        raise CasesUnreadable(f"{path} mixes tasks {sorted(tasks)}")
    task = get_task(tasks.pop())
    return summarise(
        records,
        kind=task.question().kind,
        costly=Costly(task.costly_label),
        task=task.name,
    )


def _f(value: object, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_report(report: dict) -> str:
    kind = report["kind"]
    lines = [
        f"task {report['task']} ({kind}), {report['cases']} cases, "
        f"{report['cases_with_decision_answer']} with a decision-model answer",
        f"costly wrong answer: true label {report['costly']['label']!r} answered otherwise",
        "",
        f"accuracy  llm {_f(report['llm_accuracy'])}  decision {_f(report['decision_accuracy'])}"
        f"  agreement {_f(report['agreement'])}"
        f"  calibration error {_f(report['expected_calibration_error'])}",
        "",
        "bands of the decision model's probability"
        + (" (p_true)" if kind == "yes_no" else " (top option)"),
        "  band         n  decision_acc  llm_acc"
        + ("  fraction_yes" if kind == "yes_no" else ""),
    ]
    for band in report["bands"]:
        row = (
            f"  {band['lower']:.1f}-{band['upper']:.1f}  {band['count']:>4}  "
            f"{_f(band['decision_accuracy']):>12}  {_f(band['llm_accuracy']):>7}"
        )
        if kind == "yes_no":
            row += f"  {_f(band['fraction_positive']):>12}"
        lines.append(row)
    if report["thresholds"]:
        lines += [
            "",
            "rule: p_true >= threshold means yes",
            "  threshold  predicted  precision  recall",
        ]
        for t in report["thresholds"]:
            lines.append(
                f"  {t['threshold']:>9.2f}  {t['predicted']:>9}  "
                f"{_f(t['precision']):>9}  {_f(t['recall']):>6}"
            )
        lines.append(
            f"  lowest bound with precision 0.95: {_f(report['lowest_bound_for_precision_95'])}"
        )
    lines += ["", "candidate gates (accepted = the decision model's answer stands)"]
    if kind == "yes_no":
        lines.append(
            "  accept_yes  accept_no  accepted  acc_of_accepted  escalated  pipeline_acc  costly_errors"
        )
    else:
        lines.append(
            "  accept_at  margin  accepted  acc_of_accepted  escalated  pipeline_acc  costly_errors"
        )
    for g in report["gates"]:
        head = (
            f"  {_f(g['accept_yes']):>10}  {_f(g['accept_no']):>9}"
            if kind == "yes_no"
            else f"  {g['accept_at']:>9.2f}  {g['margin']:>6.2f}"
        )
        lines.append(
            f"{head}  {_f(g['accepted_share']):>8}  {_f(g['accepted_accuracy']):>15}  "
            f"{_f(g['escalated_share']):>9}  {_f(g['pipeline_accuracy']):>12}  "
            f"{g['costly_errors']}/{g['costly_items']} ({_f(g['costly_error_rate'])})"
        )
    rep = report["repeatability"]
    lines += ["", "repeatability"]
    if rep["cases"]:
        lines.append(
            f"  {rep['cases']} cases asked twice: identical probabilities "
            f"{_f(rep['identical_probabilities'])}, identical answer "
            f"{_f(rep['identical_answer'])}, largest gap {_f(rep['largest_probability_gap'], 6)}"
        )
    else:
        lines.append("  not measured (run with --repeat)")
    lines += ["", "seconds per answer"]
    for name, t in report["seconds_per_answer"].items():
        lines.append(
            f"  {name:<8} "
            + (
                f"mean {_f(t['mean'])}  median {_f(t['median'])}  ({t['cases']} cases)"
                if t["cases"]
                else "not measured"
            )
        )
    return "\n".join(lines)
