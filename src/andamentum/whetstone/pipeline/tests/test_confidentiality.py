"""Confidentiality-marker tripwire wiring in ``review_document``.

The tripwire itself (the marker list, the regex matching, the exception class)
is exercised in ``tests/test_confidentiality.py``. These tests cover the wiring:
``review_document`` invokes the tripwire as the very first step (before the
classifier, before any model call) and ``confirm_own_draft=True`` bypasses it
cleanly.
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from andamentum.core.tests._text_stub import TextStub
from andamentum.whetstone import review_document
from andamentum.whetstone._confidentiality import ConfidentialityMarkerError
from andamentum.whetstone.pipeline.criteria import Criterion

CLEAN_MD = "# Methods\n\nWe trained a small transformer on synthetic data.\n"
MARKER_MD = "# Methods\n\nManuscript ID: NEJM-2026-001\n\nDetails follow below.\n"
ONE = [Criterion(name="Evidence", questions=["Is it true?"])]


def _stub() -> TextStub:
    return TextStub(lambda _instructions, _prompt: "NONE")


async def test_refuses_markered_input_by_default() -> None:
    """A draft containing a confidentiality marker raises
    ConfidentialityMarkerError on default invocation; the error names
    the matched marker so the user knows what triggered the refusal."""
    stub = _stub()
    with pytest.raises(ConfidentialityMarkerError) as excinfo:
        await review_document(
            MARKER_MD, model=cast(Any, stub.model), document_type="academic"
        )
    assert "Manuscript ID:" in str(excinfo.value)
    assert excinfo.value.marker == "Manuscript ID:"
    assert stub.calls == []


async def test_confirm_own_draft_bypasses_tripwire() -> None:
    """confirm_own_draft=True is the explicit attestation that this is
    the user's own draft; even markered text is reviewed."""
    stub = _stub()
    await review_document(
        MARKER_MD, model=cast(Any, stub.model), document_type="academic",
        criteria=ONE, confirm_own_draft=True, editor=False,
    )  # fmt: skip
    assert stub.calls


async def test_clean_input_passes_through_without_flag() -> None:
    """Markdown with no confidentiality markers proceeds normally."""
    stub = _stub()
    await review_document(
        CLEAN_MD, model=cast(Any, stub.model), document_type="academic",
        criteria=ONE, editor=False,
    )  # fmt: skip
    assert stub.calls


async def test_tripwire_fires_before_any_llm_call() -> None:
    """The refusal happens BEFORE the document-type classifier, so no model
    ever sees confidential text."""
    stub = _stub()
    with patch(
        "andamentum.whetstone._document_type.classify", new=AsyncMock()
    ) as mock_classify:
        with pytest.raises(ConfidentialityMarkerError):
            # document_type="auto" would normally invoke the classifier
            await review_document(
                MARKER_MD, model=cast(Any, stub.model), document_type="auto"
            )
    mock_classify.assert_not_awaited()
    assert stub.calls == []


async def test_review_document_tripwires_a_file(tmp_path) -> None:
    """The path entry applies the same check after the harvest step."""
    draft = tmp_path / "draft.md"
    draft.write_text(MARKER_MD)
    with pytest.raises(ConfidentialityMarkerError):
        await review_document(str(draft), model="stub", document_type="academic")
