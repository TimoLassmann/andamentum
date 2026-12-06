"""The tasks of the benchmark: a question, its data and the costly wrong answer.

A task names its question and its state builder by dotted path (``pkg.mod.NAME``),
imported when used, so ``core`` imports no other sub-module statically.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ..types import Question


THINKING_LEVELS = ("none", "low", "medium", "high")
"""What ``run --thinking`` accepts; see ``run.thinking_settings``."""


def resolve(ref: str) -> object:
    """The object a dotted path ``pkg.mod.NAME`` names."""
    module_name, _, attr = ref.rpartition(".")
    if not module_name:
        raise ValueError(f"{ref!r} is not a dotted path to an object")
    return getattr(importlib.import_module(module_name), attr)


@dataclass(frozen=True)
class Task:
    """One question measured against one public dataset.

    ``costly_label`` is the true answer that must not be answered otherwise:
    for ``claim-supported`` a real finding (label True) judged not borne out,
    for ``sentence-role`` an "interpretation" labelled as something else.
    """

    name: str
    question_ref: str
    state_ref: str
    adapter: str
    urls: Mapping[str, str]
    licence: str
    label_mapping: Mapping[str, str]
    costly_label: bool | str
    costly_note: str
    # ``pkg.mod.NAME`` of ``(section_body: str) -> list[str]``: how the production
    # site cuts a section into the sentences it asks about. None: the task has no
    # sentences to draw from a draft, so ``prepare`` refuses it.
    sentences_ref: str | None = None

    def question(self) -> Question:
        question = resolve(self.question_ref)
        if not isinstance(question, Question):
            raise TypeError(f"{self.question_ref} is not a Question")
        return question

    def sentence_splitter(self) -> Callable[[str], list[str]]:
        if self.sentences_ref is None:
            raise TypeError(f"task {self.name} has no sentence splitter")
        splitter = resolve(self.sentences_ref)
        if not callable(splitter):
            raise TypeError(f"{self.sentences_ref} is not callable")
        return splitter  # type: ignore[return-value]

    def state_builder(self) -> Callable[..., str]:
        builder = resolve(self.state_ref)
        if not callable(builder):
            raise TypeError(f"{self.state_ref} is not callable")
        return builder  # type: ignore[return-value]


_SENTENCES = "andamentum.compose.harness.draft.claim_kind_question.section_sentences"

TASKS: dict[str, Task] = {
    "claim-supported": Task(
        name="claim-supported",
        question_ref="andamentum.whetstone.pipeline.recheck_question.RECHECK_QUESTION",
        state_ref="andamentum.whetstone.pipeline.recheck_question.recheck_state",
        adapter="scifact",
        urls={
            "scifact": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
        },
        licence=(
            "SciFact: the Hugging Face card (allenai/scifact) declares cc-by-nc-2.0; "
            "the GitHub repository states no licence. Non-commercial."
        ),
        label_mapping={
            "SUPPORT": "yes (the text bears out the claim)",
            "CONTRADICT": "no (the text refutes the claim)",
            "no evidence entry": "dropped",
            "mixed labels": "dropped",
        },
        costly_label=True,
        costly_note="a real finding judged not borne out (it would be dropped)",
    ),
    "sentence-role": Task(
        name="sentence-role",
        question_ref="andamentum.compose.harness.draft.claim_kind_question.CLAIM_KIND_QUESTION",
        state_ref="andamentum.compose.harness.draft.claim_kind_question.claim_kind_state",
        adapter="csabstruct",
        urls={
            "csabstruct-dev": (
                "https://raw.githubusercontent.com/allenai/"
                "sequential_sentence_classification/master/data/CSAbstruct/dev.jsonl"
            )
        },
        licence=(
            "CSAbstruct: the Hugging Face card (allenai/csabstruct) declares apache-2.0."
        ),
        label_mapping={
            "background": "background",
            "method": "method",
            "result": "result",
            "objective": "dropped (no clean mapping)",
            "other labels": "dropped",
            "interpretation": "no counterpart in the data",
        },
        costly_label="interpretation",
        costly_note=(
            "an interpretation labelled as something else; CSAbstruct has no "
            "interpretation sentences, so this side cannot be measured here"
        ),
        sentences_ref=_SENTENCES,
    ),
    "sentence-role-pubmed": Task(
        name="sentence-role-pubmed",
        question_ref="andamentum.compose.harness.draft.claim_kind_question.CLAIM_KIND_QUESTION",
        state_ref="andamentum.compose.harness.draft.claim_kind_question.claim_kind_state",
        adapter="pubmed-rct",
        urls={
            "pubmed-rct-dev": (
                "https://raw.githubusercontent.com/Franck-Dernoncourt/"
                "pubmed-rct/master/PubMed_20k_RCT/dev.txt"
            )
        },
        licence=(
            "PubMed 20k RCT: the repository states no licence for the data; its "
            "README says the abstracts come from MEDLINE/PubMed and that some may "
            "be protected by copyright. Local evaluation only."
        ),
        label_mapping={
            "BACKGROUND": "background",
            "METHODS": "method",
            "RESULTS": "result",
            "CONCLUSIONS": "interpretation (the closest label; not the same thing)",
            "OBJECTIVE": "dropped (no clean mapping)",
        },
        costly_label="interpretation",
        costly_note=(
            "an interpretation labelled as something else; CONCLUSIONS stands in "
            "for interpretation, and a conclusion sentence can also restate a result"
        ),
        sentences_ref=_SENTENCES,
    ),
    "sentence-role-invented": Task(
        name="sentence-role-invented",
        question_ref="andamentum.compose.harness.draft.claim_kind_question.CLAIM_KIND_QUESTION",
        state_ref="andamentum.compose.harness.draft.claim_kind_question.claim_kind_state",
        adapter="invented",
        urls={},
        licence="Invented for this benchmark; shipped with the package.",
        label_mapping={
            "background": "background",
            "method": "method",
            "result": "result",
            "interpretation": "interpretation",
        },
        costly_label="interpretation",
        costly_note=(
            "an interpretation labelled as something else; the sentences and "
            "their labels were written for the four production labels"
        ),
        sentences_ref=_SENTENCES,
    ),
}


def get_task(name: str) -> Task:
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}; one of {sorted(TASKS)}") from None
