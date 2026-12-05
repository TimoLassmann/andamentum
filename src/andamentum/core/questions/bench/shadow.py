"""``shadow``: read a shadow record file that a production run wrote.

A production site in shadow mode (``core.questions.ask_shadow``) writes the
decision model's answer beside the LLM's verdict, with no true label. This
report therefore shows agreement with the LLM, never accuracy: it says how
often an accept-yes bound would have kept what the LLM kept, and how many
answers it would have settled without the LLM.
"""

from __future__ import annotations

from pathlib import Path

from .run import CasesUnreadable, read_records

BOUNDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
BANDS = tuple((i / 10, (i + 1) / 10) for i in range(10))


def build_shadow_report(path: Path) -> dict:
    if not path.is_file():
        raise CasesUnreadable(f"no record file at {path}")
    records = read_records(path)
    yes_no = [r for r in records if r.get("shadow") and "p_true" in r]
    if not yes_no:
        raise CasesUnreadable(f"{path} holds no shadow record of a yes/no question")
    asked = [r for r in yes_no if r.get("p_true") is not None]
    paired = [r for r in asked if r.get("paired") and isinstance(r.get("value"), bool)]
    bands = []
    for low, high in BANDS:
        inside = [
            r
            for r in asked
            if low <= r["p_true"] < high or (high == 1.0 and r["p_true"] == 1.0)
        ]
        both = [r for r in inside if r in paired]
        bands.append(
            {
                "low": low,
                "high": high,
                "answers": len(inside),
                "paired": len(both),
                "llm_yes": sum(1 for r in both if r["value"]),
            }
        )
    bounds = []
    for bound in BOUNDS:
        accepted = [r for r in asked if r["p_true"] >= bound]
        both = [r for r in accepted if r in paired]
        bounds.append(
            {
                "accept_yes": bound,
                "accepted": len(accepted),
                "share": len(accepted) / len(asked) if asked else None,
                "paired": len(both),
                "llm_no": sum(1 for r in both if not r["value"]),
            }
        )
    return {
        "file": path.name,
        "questions": sorted({str(r.get("question")) for r in yes_no}),
        "records": len(yes_no),
        "too_large": len(yes_no) - len(asked),
        "paired": len(paired),
        "unpaired": len(asked) - len(paired),
        "llm_yes": sum(1 for r in paired if r["value"]),
        "agreement": (
            sum(1 for r in paired if (r["p_true"] >= 0.5) == r["value"]) / len(paired)
            if paired
            else None
        ),
        "bands": bands,
        "bounds": bounds,
    }


def format_shadow_report(report: dict) -> str:
    lines = [
        f"shadow records in {report['file']}: {', '.join(report['questions'])}",
        f"  {report['records']} records: {report['paired']} with an LLM verdict "
        f"({report['llm_yes']} yes), {report['unpaired']} without, "
        f"{report['too_large']} too large for the decision model",
        "  no true label: the numbers show agreement with the LLM, not accuracy",
    ]
    agreement = report["agreement"]
    lines.append(
        "  agreement at 0.5 (decision model and LLM give the same answer): "
        + ("-" if agreement is None else f"{agreement:.3f}")
    )
    lines += ["", "bands of p_true", "  band      answers  with_llm  llm_yes"]
    for band in report["bands"]:
        lines.append(
            f"  {band['low']:.1f}-{band['high']:.1f}  {band['answers']:>7}  "
            f"{band['paired']:>8}  {band['llm_yes']:>7}"
        )
    lines += [
        "",
        "accept yes at a bound (the decision model keeps the item; the rest goes to the LLM)",
        "  bound  accepted  share  with_llm  llm_said_no",
    ]
    for bound in report["bounds"]:
        share = "-" if bound["share"] is None else f"{bound['share']:.3f}"
        lines.append(
            f"  {bound['accept_yes']:.2f}  {bound['accepted']:>8}  {share:>5}  "
            f"{bound['paired']:>8}  {bound['llm_no']:>11}"
        )
    return "\n".join(lines)
