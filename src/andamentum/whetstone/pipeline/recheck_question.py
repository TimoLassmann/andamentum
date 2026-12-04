"""The recheck question as a closed question: is a review finding borne out by
the document text? The words follow the prompt of ``gaps._satisfy_recheck``.

A "no" drops a real finding, so that is the costly wrong answer: a gate for this
question accepts only "yes" from a decision model (``accept_no=None``), with the
bound set from a measurement. No deterministic rule is defined: a finding about
something the text lacks has an empty quote and is still a real finding.
"""

from __future__ import annotations

from andamentum.core.questions import Question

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
