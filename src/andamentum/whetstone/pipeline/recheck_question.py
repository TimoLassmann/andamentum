"""The recheck question as a closed question: is a review finding borne out by
the document text? The words follow the prompt of ``gaps._satisfy_recheck``.

A "no" drops a real finding, so that is the costly wrong answer: a gate for this
question accepts only "yes" from a decision model (``accept_no=None``), with the
bound set from a measurement. No deterministic rule is defined: a finding about
something the text lacks has an empty quote and is still a real finding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from andamentum.core.questions import Question, Record, ask_shadow

if TYPE_CHECKING:
    from andamentum.core.decisions import DecisionModel

RECHECK_QUESTION = Question(
    name="finding_borne_out",
    kind="yes_no",
    text=(
        "The document text really bears out the finding: what the finding says "
        "is supported by the quote and the text shown."
    ),
    instructions=(
        "Decide whether a review finding is genuinely supported by the document "
        "text shown. Answer true only if the text really bears out the finding; "
        "otherwise false."
    ),
)


def recheck_state(issue: str, quote: str, document_text: str) -> str:
    """The state put to every step, laid out as the production message is."""
    return f"FINDING: {issue}\nQUOTE: {quote!r}\n\nDOCUMENT TEXT:\n{document_text}"


@dataclass(frozen=True)
class RecheckShadow:
    """Shadow mode for the recheck: the decision model is asked the recheck
    question and its answer is recorded; nothing it says decides anything.

    ``note`` is one decision request. With ``llm_keep`` (the production
    recheck's verdict for the same finding) the record is paired; without it
    the finding never went through the LLM recheck and the record is unpaired.
    A decision-model error other than a too-large request propagates.
    ``llm_model`` is the review model, named in a paired record.
    """

    decision_model: "DecisionModel"
    record: Record
    llm_model: str

    async def note(
        self, issue: str, quote: str, document_text: str, *, llm_keep: bool | None
    ) -> None:
        await ask_shadow(
            RECHECK_QUESTION,
            recheck_state(issue, quote, document_text),
            decision_model=self.decision_model,
            record=self.record,
            value=llm_keep,
            llm_model=None if llm_keep is None else self.llm_model,
        )
