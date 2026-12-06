"""The recheck question's state is the message ``gaps._satisfy_recheck`` sends."""

from __future__ import annotations

from andamentum.whetstone.pipeline.recheck_question import (
    RECHECK_QUESTION,
    recheck_state,
)


def test_state_is_the_production_message():
    assert recheck_state("i", "q", "t") == "FINDING: i\nQUOTE: 'q'\n\nDOCUMENT TEXT:\nt"


def test_question_is_yes_no_with_the_production_wording():
    assert RECHECK_QUESTION.kind == "yes_no"
    assert "genuinely supported by the document text" in RECHECK_QUESTION.instructions
