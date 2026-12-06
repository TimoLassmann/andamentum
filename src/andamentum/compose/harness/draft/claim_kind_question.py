"""The sentence label as a closed question: what kind of claim does a sentence
make? The words follow ``claims.CLASSIFY_INSTRUCTIONS``.

Labelling an "interpretation" as anything else is the costly wrong answer (the
authors would not be asked to own a judgement), so a gate for this question
lists ``interpretation`` in ``never_accept``. No deterministic rule is defined:
the sentences a marker settles never reach the question (``_fixed_kind``).
"""

from __future__ import annotations

from andamentum.core.questions import Question

CLAIM_KIND_QUESTION = Question(
    name="claim_kind",
    kind="choice",
    text=(
        "What kind of claim does the SENTENCE make, within its section? "
        "When a sentence mixes kinds, pick interpretation."
    ),
    options={
        "result": "reports what the authors' own data or analysis showed.",
        "method": "describes what was done or how it was done.",
        "background": (
            "states established knowledge or context from outside the authors' "
            "own work."
        ),
        "interpretation": (
            "draws an inference, explains why, evaluates, recommends or "
            "predicts; a judgement the authors must own."
        ),
    },
    instructions=(
        "You label one sentence of a section of a document by what kind of claim "
        "it makes, using the section for context. Answer with one label."
        "\nWhen a sentence mixes kinds, pick interpretation."
    ),
)


def claim_kind_state(sentence: str, section_text: str) -> str:
    """The state put to every step: the section, then the sentence to label."""
    return f"SECTION:\n{section_text}\n\nSENTENCE:\n{sentence}"


def section_sentences(body: str) -> list[str]:
    """The sentences of a section body that the production site asks about: the
    drafted body cut into paragraphs and sentences as ``claims.analyse_section``
    does it (table rows and ``[TO FILL]`` placeholders left out)."""
    from .body import parse_body
    from .claims import raw_sentences

    found, _unknown = raw_sentences(parse_body(body), known={})
    return [sentence.text for sentence in found]
