"""Whetstone review pipeline — whole-document, digest-focused, criterion review.

The core shift: reasoning happens once, over the whole paper, via a compact
verified *document model* (claims as located verbatim spans), instead of
section-by-section lens reads. Only extraction is per-section; everything else
reasons over the model. Every LLM-emitted span is string-match-verified against
the source (the `locate` primitive), so hallucinations cannot survive.

Two graphs live here, one per mode: `panel/` (N simulated expert reviews +
a synthesis — `run_panel`) and `checklist/` (a fixed bank of quota-driven
`Probe`s + a deterministic coverage table — `checklist_document` /
`run_checklist`). The whole-document review itself is :mod:`..review`, which is
not a graph. All three end in the same `schemas.ReviewResult`, so the three
renderers consume any of them unchanged. Checklist builds the claim list and
document model (`extract.build_claims` → `digest.build_document_model`); panel
reasons from the section list alone.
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
