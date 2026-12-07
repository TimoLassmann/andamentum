"""Revise a draft until a stated condition holds.

One loop: review the text, stop when the condition holds, rewrite the whole
document in one call, and keep the revision only if the gate passes (the code
checks of :mod:`.checks`, then a judge that reads both texts against the
sources). A Word file gets the changes as tracked changes, made from the
difference between the first and the final text (:mod:`.diff`).
"""

from .checks import (
    CHECKS,
    Check,
    placeholders,
    unmatched_numbers,
    unsupported_intervals,
)
from .figures import (
    FigureCheckResult,
    FigureTextMatch,
    FigureTextReport,
    check_figure_text_match,
    locate_figure_mentions,
)
from .gate import LENGTH_SLACK, GateResult, gate
from .loop import RevisionResult, RoundRecord, StoppedReason, revise_document
from .references import ReferenceCheckReport, check_references_clean
from .spec import FIXED_CONDITION_TEXT, FigureRef, RevisionCheck, RevisionSpec
from .structure import StructureReport, structure_clean

__all__ = [
    "CHECKS",
    "FIXED_CONDITION_TEXT",
    "LENGTH_SLACK",
    "Check",
    "FigureCheckResult",
    "FigureRef",
    "FigureTextMatch",
    "FigureTextReport",
    "GateResult",
    "ReferenceCheckReport",
    "RevisionCheck",
    "RevisionResult",
    "RevisionSpec",
    "RoundRecord",
    "StoppedReason",
    "StructureReport",
    "check_figure_text_match",
    "check_references_clean",
    "gate",
    "locate_figure_mentions",
    "placeholders",
    "revise_document",
    "structure_clean",
    "unmatched_numbers",
    "unsupported_intervals",
]
