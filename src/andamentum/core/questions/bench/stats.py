"""The numbers of the report. Pure functions over records, no model.

``reliability``, ``threshold_stat`` and ``threshold_for`` are the calibration
helpers removed from ``core.decisions`` (same binning, same ECE, same threshold
rule), working on ``(probability, positive)`` pairs.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from ..ask import _judge_choice, _judge_yes_no
from ..types import Gate

Pairs = list[tuple[float, bool]]
N_BANDS = 10
YES_BOUNDS: tuple[float | None, ...] = (None, 0.6, 0.7, 0.8, 0.9, 0.95)
NO_BOUNDS: tuple[float | None, ...] = (None, 0.4, 0.3, 0.2, 0.1, 0.05)
CHOICE_AT = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CHOICE_MARGIN = (0.0, 0.1, 0.2, 0.3, 0.5)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def band_index(p: float, n_bands: int = N_BANDS) -> int:
    """Equal-width bands [i/n, (i+1)/n); the last one is closed."""
    return min(int(p * n_bands), n_bands - 1)


def reliability(pairs: Pairs, *, n_bins: int = N_BANDS) -> tuple[list[dict], float]:
    """Bins of ``(probability, positive)`` pairs and the ECE: the count-weighted
    mean gap between a bin's mean probability and its positive fraction."""
    if not pairs:
        return [], 0.0
    grouped: list[Pairs] = [[] for _ in range(n_bins)]
    for p, positive in pairs:
        grouped[band_index(p, n_bins)].append((p, positive))
    bins: list[dict] = []
    ece = 0.0
    for i, group in enumerate(grouped):
        mean_p = sum(p for p, _ in group) / len(group) if group else None
        frac = sum(x for _, x in group) / len(group) if group else None
        if mean_p is not None and frac is not None:
            ece += len(group) / len(pairs) * abs(mean_p - frac)
        bins.append(
            {
                "lower": i / n_bins,
                "upper": (i + 1) / n_bins,
                "count": len(group),
                "mean_probability": mean_p,
                "fraction_positive": frac,
            }
        )
    return bins, ece


def threshold_stat(pairs: Pairs, threshold: float) -> dict:
    """Precision and recall of the rule "probability >= threshold"."""
    predicted = [x for p, x in pairs if p >= threshold]
    positives = sum(x for _, x in pairs)
    true_positives = sum(predicted)
    return {
        "threshold": threshold,
        "predicted": len(predicted),
        "precision": true_positives / len(predicted) if predicted else None,
        "recall": true_positives / positives if positives else None,
    }


def threshold_for(
    pairs: Pairs, *, precision: float, min_support: int = 5
) -> float | None:
    """Lowest threshold with at least ``precision`` and ``min_support`` predictions."""
    if not 0.0 < precision <= 1.0:
        raise ValueError("precision must be in (0, 1]")
    for candidate in sorted({p for p, _ in pairs}):
        stat = threshold_stat(pairs, candidate)
        if (
            stat["predicted"] >= min_support
            and stat["precision"] is not None
            and stat["precision"] >= precision
        ):
            return candidate
    return None


def _llm_value(record: dict):
    return record["value"] if record["step"] == "llm" else None


def _top(record: dict) -> float | None:
    probabilities = record.get("probabilities")
    return max(probabilities.values()) if probabilities else None


def _score(record: dict, kind: str) -> float | None:
    return record.get("p_true") if kind == "yes_no" else _top(record)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _share(hits: int, total: int) -> float | None:
    return hits / total if total else None


@dataclass(frozen=True)
class Costly:
    label: bool | str


def evaluate_gate(
    records: Sequence[dict], gate: Gate, *, kind: str, costly: Costly
) -> dict:
    """What the gate would have done on these records: the decision model's
    answer when accepted, the LLM's answer when escalated."""
    accepted = correct_accepted = pipeline_correct = 0
    costly_items = costly_errors = 0
    for record in records:
        label = record["label"]
        value = None
        if kind == "yes_no" and record.get("p_true") is not None:
            value, _ = _judge_yes_no(record["p_true"], gate)
        elif kind == "choice" and record.get("probabilities"):
            value, _ = _judge_choice(record["probabilities"], gate)
        took = value is not None
        shown = value if took else _llm_value(record)
        accepted += took
        correct_accepted += took and value == label
        pipeline_correct += shown == label
        if label == costly.label:
            costly_items += 1
            costly_errors += took and value != label
    total = len(records)
    return {
        "accepted_share": _share(accepted, total),
        "accepted_accuracy": _share(correct_accepted, accepted),
        "escalated_share": _share(total - accepted, total),
        "pipeline_accuracy": _share(pipeline_correct, total),
        "costly_items": costly_items,
        "costly_errors": costly_errors,
        "costly_error_rate": _share(costly_errors, costly_items),
    }


def candidate_gates(
    records: Sequence[dict], *, kind: str, costly: Costly
) -> list[dict]:
    rows: list[dict] = []
    if kind == "yes_no":
        for yes in YES_BOUNDS:
            for no in NO_BOUNDS:
                if yes is None and no is None:
                    continue
                if yes is not None and no is not None and not no < yes:
                    continue
                gate = Gate(
                    accept_yes=yes,
                    accept_no=no,
                    accept_at=None,
                    margin=0.0,
                    never_accept=frozenset(),
                )
                rows.append(
                    {"accept_yes": yes, "accept_no": no}
                    | evaluate_gate(records, gate, kind=kind, costly=costly)
                )
    else:
        never = (
            frozenset({costly.label}) if isinstance(costly.label, str) else frozenset()
        )
        for at in CHOICE_AT:
            for margin in CHOICE_MARGIN:
                gate = Gate(
                    accept_yes=None,
                    accept_no=None,
                    accept_at=at,
                    margin=margin,
                    never_accept=never,
                )
                rows.append(
                    {"accept_at": at, "margin": margin, "never_accept": sorted(never)}
                    | evaluate_gate(records, gate, kind=kind, costly=costly)
                )
    return rows


def band_table(records: Sequence[dict], *, kind: str) -> list[dict]:
    """Ten bands of the decision model's probability (``p_true``, or the top
    option's probability for a choice): counts and accuracy of both steps."""
    scored = [(r, _score(r, kind)) for r in records]
    scored = [(r, s) for r, s in scored if s is not None]
    rows = []
    for i in range(N_BANDS):
        group = [r for r, s in scored if band_index(s) == i]
        decided = [r for r in group if r.get("decision_value") is not None]
        row = {
            "lower": i / N_BANDS,
            "upper": (i + 1) / N_BANDS,
            "count": len(group),
            "decision_accuracy": _share(
                sum(r["decision_value"] == r["label"] for r in decided), len(decided)
            ),
            "llm_accuracy": _share(
                sum(_llm_value(r) == r["label"] for r in group), len(group)
            ),
        }
        if kind == "yes_no":
            row["fraction_positive"] = _share(
                sum(r["label"] is True for r in group), len(group)
            )
        rows.append(row)
    return rows


def repeatability(records: Sequence[dict], *, kind: str) -> dict:
    repeated = [r for r in records if ("repeat_p_true" in r)]
    if not repeated:
        return {"cases": 0}
    if kind == "yes_no":
        same_p = [r["repeat_p_true"] == r["p_true"] for r in repeated]
        same_value = [
            (r["repeat_p_true"] >= 0.5) == (r["p_true"] >= 0.5) for r in repeated
        ]
        gap = max(abs(r["repeat_p_true"] - r["p_true"]) for r in repeated)
    else:
        same_p = [r["repeat_probabilities"] == r["probabilities"] for r in repeated]
        same_value = [
            max(r["repeat_probabilities"], key=r["repeat_probabilities"].get)
            == max(r["probabilities"], key=r["probabilities"].get)
            for r in repeated
        ]
        gap = max(
            abs(r["repeat_probabilities"][k] - r["probabilities"][k])
            for r in repeated
            for k in r["probabilities"]
        )
    return {
        "cases": len(repeated),
        "identical_probabilities": sum(same_p) / len(repeated),
        "identical_answer": sum(same_value) / len(repeated),
        "largest_probability_gap": gap,
    }


def timing(records: Sequence[dict]) -> dict:
    out = {}
    for key, name in (("decision_seconds", "decision"), ("llm_seconds", "llm")):
        values = [r[key] for r in records if r.get(key) is not None]
        out[name] = (
            {
                "cases": len(values),
                "mean": _mean(values),
                "median": statistics.median(values),
            }
            if values
            else {"cases": 0}
        )
    return out


def summarise(records: Sequence[dict], *, kind: str, costly: Costly, task: str) -> dict:
    decided = [r for r in records if r.get("decision_value") is not None]
    llm_hits = sum(_llm_value(r) == r["label"] for r in records)
    pairs: Pairs
    if kind == "yes_no":
        pairs = [
            (r["p_true"], r["label"] is True)
            for r in records
            if r.get("p_true") is not None
        ]
    else:
        pairs = [
            (
                _top(r) or 0.0,
                max(r["probabilities"], key=r["probabilities"].get) == r["label"],
            )
            for r in records
            if r.get("probabilities")
        ]
    bins, ece = reliability(pairs)
    return {
        "task": task,
        "kind": kind,
        "cases": len(records),
        "cases_with_decision_answer": len(decided),
        "llm_accuracy": _share(llm_hits, len(records)),
        "decision_accuracy": _share(
            sum(r["decision_value"] == r["label"] for r in decided), len(decided)
        ),
        "agreement": _share(
            sum(r["decision_value"] == _llm_value(r) for r in decided), len(decided)
        ),
        "expected_calibration_error": ece if pairs else None,
        "reliability_bins": bins,
        "bands": band_table(records, kind=kind),
        "thresholds": (
            [threshold_stat(pairs, t) for t in THRESHOLDS] if kind == "yes_no" else []
        ),
        "lowest_bound_for_precision_95": (
            threshold_for(pairs, precision=0.95) if kind == "yes_no" and pairs else None
        ),
        "costly": {"label": costly.label},
        "gates": candidate_gates(records, kind=kind, costly=costly) if decided else [],
        "repeatability": repeatability(records, kind=kind),
        "seconds_per_answer": timing(records),
    }
