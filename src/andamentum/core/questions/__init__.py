"""Closed questions answered by the lowest step that does the job.

Order: deterministic rule, then a decision model (``core.decisions``), then an
LLM. Escalation goes up only; the ``Gate`` says when a decision-model answer
is accepted; every answer records the step that gave it. With no decision
model every item goes to the LLM. A decision model never writes text that a
user reads. Failures are loud. Importing this package loads no model library.
"""

from .ask import ask, ask_many
from .errors import NoModelForQuestion, QuestionError
from .record import Record, input_hash, jsonl_recorder
from .types import Answered, Gate, Question, Rule

__all__ = [
    "Answered",
    "Gate",
    "NoModelForQuestion",
    "Question",
    "QuestionError",
    "Record",
    "Rule",
    "ask",
    "ask_many",
    "input_hash",
    "jsonl_recorder",
]
