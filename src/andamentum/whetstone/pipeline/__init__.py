"""Whetstone's two modes beside the whole-document review: panel and checklist.

`panel/` is a pydantic-graph of N simulated expert reviews and a synthesis
(`run_panel`). `checklist/` is a fixed bank of quota-driven `Probe`s, one
plain-text call per probe over the whole document and every source, and a
deterministic coverage table (`checklist_document` / `run_checklist`). The
whole-document review itself is :mod:`..review`. All three end in the same
`schemas.ReviewResult`, so the three renderers consume any of them unchanged.
"""

from .checklist import Probe, checklist_document, probe_bank_for, run_checklist
from .criteria import Criterion, criterion_set_for
from .extract_criteria import extract_criteria_from_guidelines
from .reviewers import (
    DEFAULT_PROFILE_NAME,
    PROFILES,
    ReviewerProfile,
    author_for,
    fits,
    resolve,
)

__all__ = [
    "Criterion",
    "criterion_set_for",
    "extract_criteria_from_guidelines",
    "PROFILES",
    "DEFAULT_PROFILE_NAME",
    "ReviewerProfile",
    "author_for",
    "fits",
    "resolve",
    "Probe",
    "probe_bank_for",
    "checklist_document",
    "run_checklist",
]
