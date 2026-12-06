"""The four kinds of claim a sentence can make, defined once.

``harness/draft/claims.py`` (the Word draft labels sentences with them),
``harness/draft/claim_kind_question.py`` (the same question as a closed
question) and ``checks/grounding.py`` (which sentences without a marker need
support) all read this one definition. It lives here, not in the harness,
because compose proper must not import the harness.
"""

from __future__ import annotations

CLAIM_KINDS: dict[str, str] = {
    "result": "reports what the authors' own data or analysis showed.",
    "method": "describes what was done or how it was done.",
    "background": (
        "states established knowledge or context from outside the authors' own work."
    ),
    "interpretation": (
        "draws an inference, explains why, evaluates, recommends or predicts; "
        "a judgement the authors must own."
    ),
}

MIXED_KINDS_RULE = "When a sentence mixes kinds, pick interpretation."


def kind_lines() -> str:
    """The labels as prompt lines: ``- result: reports ...``."""
    return "\n".join(f"- {kind}: {text}" for kind, text in CLAIM_KINDS.items())
