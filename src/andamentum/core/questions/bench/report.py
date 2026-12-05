"""``report``: offline, no model. Reads ``records.jsonl`` and prints the numbers."""

from __future__ import annotations

from pathlib import Path

from .run import RECORDS_FILE, CasesUnreadable, read_records
from .stats import Costly, compare_runs, summarise, thinking_levels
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
    ) | {"thinking": thinking_levels(records)}


def _records(directory: Path) -> list[dict]:
    path = directory / RECORDS_FILE
    if not path.exists():
        raise CasesUnreadable(f"no {RECORDS_FILE} in {directory}")
    records = read_records(path)
    if not records:
        raise CasesUnreadable(f"{path} has no records")
    return records


def build_comparison(first: Path, second: Path) -> dict:
    """The LLM answers of two run folders over the cases they share."""
    a, b = _records(first), _records(second)
    for folder, records in ((first, a), (second, b)):
        if len({r["task"] for r in records}) != 1:
            raise CasesUnreadable(f"{folder} mixes tasks")
    if a[0]["task"] != b[0]["task"]:
        raise CasesUnreadable(
            f"the runs are for different tasks: {a[0]['task']!r} and {b[0]['task']!r}"
        )
    comparison = compare_runs(a, b)
    if not comparison["shared_cases"]:
        raise CasesUnreadable("the two runs share no case")
    return comparison


def _level(levels: list) -> str:
    return ", ".join("provider default" if v is None else str(v) for v in levels)


def format_comparison(comparison: dict) -> str:
    first, second = comparison["first"], comparison["second"]
    lines = [
        f"comparison over {comparison['shared_cases']} shared cases "
        f"({comparison['only_in_first']} only in the first run, "
        f"{comparison['only_in_second']} only in the second)",
        f"  thinking level  first {_level(first['thinking'])}  second {_level(second['thinking'])}",
        f"  llm accuracy    first {_f(first['llm_accuracy'])}  second {_f(second['llm_accuracy'])}",
        "  accuracy per label",
    ]
    for label in first["per_label_accuracy"]:
        lines.append(
            f"    {label:<16} first {_f(first['per_label_accuracy'][label])}"
            f"  second {_f(second['per_label_accuracy'].get(label))}"
        )
    for name, side in (("first", first), ("second", second)):
        t = side["seconds_per_answer"]
        lines.append(
            f"  seconds per answer, {name}: "
            + (
                f"mean {_f(t['mean'])}  median {_f(t['median'])}"
                if t
                else "not measured"
            )
        )
    lines.append(
        f"  answers changed: {comparison['answers_changed']} of "
        f"{comparison['shared_cases']} ({_f(comparison['answers_changed_share'])})"
    )
    return "\n".join(lines)


def _gate_text(gate: dict, kind: str) -> str:
    if kind == "yes_no":
        return f"accept_yes {_f(gate['accept_yes'])}, accept_no {_f(gate['accept_no'])}"
    return f"accept_at {gate['accept_at']:.2f}, margin {gate['margin']:.2f}"


def _stats_text(stats: dict) -> str:
    return (
        f"accepted {_f(stats['accepted_share'])}, accuracy of accepted "
        f"{_f(stats['accepted_accuracy'])}, costly errors "
        f"{stats['costly_errors']}/{stats['costly_items']}, pipeline accuracy "
        f"{_f(stats['pipeline_accuracy'])}"
    )


def format_holdout(report: dict) -> str:
    holdout = report["holdout"]
    kind = report["kind"]
    lines = [
        "holdout: a gate picked on one half of the cases, scored on the other",
        f"  {holdout['cases']} cases with a decision-model answer, split in two halves "
        f"stratified by label (seed {holdout['seed']}); the pick is the gate that "
        "accepts the largest share with no costly-side error and an accuracy of the "
        f"accepted share of at least {holdout['min_accuracy']:.2f}",
    ]
    if not holdout["folds"]:
        lines.append("  no case has a decision-model answer; nothing to split")
    for fold in holdout["folds"]:
        lines.append(
            f"  picked on half {fold['picked_on']} ({fold['cases_picked_on']} cases, "
            f"{fold['costly_items_picked_on']} costly-side), scored on half "
            f"{fold['tested_on']} ({fold['cases_tested_on']} cases)"
        )
        if fold["gate"] is None:
            lines.append(
                "    no gate meets the conditions on this half: none accepts any case "
                "with zero costly-side errors and accuracy of the accepted share >= "
                f"{holdout['min_accuracy']:.2f}"
            )
            continue
        lines.append(f"    gate: {_gate_text(fold['gate'], kind)}")
        lines.append(
            f"    on half {fold['picked_on']}: {_stats_text(fold['on_picking_half'])}"
        )
        lines.append(
            f"    on half {fold['tested_on']}: {_stats_text(fold['held_out'])}"
        )
    return "\n".join(lines)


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
        f"LLM thinking level: {_level(report['thinking'])}",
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
    lines += ["", format_holdout(report)]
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
