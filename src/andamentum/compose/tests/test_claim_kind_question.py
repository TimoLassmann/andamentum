"""The claim-kind question keeps the labels and words of the production prompt."""

from __future__ import annotations

from andamentum.compose.harness.draft.claim_kind_question import (
    CLAIM_KIND_QUESTION,
    claim_kind_state,
)
from andamentum.compose.harness.draft.claims import CLASSIFY_INSTRUCTIONS


def test_options_are_the_production_labels():
    flat = CLASSIFY_INSTRUCTIONS.replace("\\\n", "").replace("\n  ", " ")
    assert CLAIM_KIND_QUESTION.options is not None
    for option, description in CLAIM_KIND_QUESTION.options.items():
        assert f"- {option}: {description}" in flat
    assert "When a sentence mixes kinds, pick interpretation." in CLASSIFY_INSTRUCTIONS


def test_state_is_the_section_then_the_sentence():
    assert claim_kind_state("S.", "Sec.") == "SECTION:\nSec.\n\nSENTENCE:\nS."
