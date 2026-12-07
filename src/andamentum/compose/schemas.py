"""Data models for compose. Flat on purpose: small models fill them."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

Role = Literal["drafter", "critic", "judge", "reader"]
ROLE_NAMES: tuple[Role, ...] = ("drafter", "critic", "judge", "reader")
StopReason = Literal["goal_met", "no_progress", "cap_reached", "unresolvable"]


#: Thinking level of the judge role (the grounding check and the reader's judge).
#: Measured on one local model, one grounding call over 15 sentences with 7
#: planted defects: default 228 s, 13,835 tokens, 7 of 7 found; low 60 s, 2,950
#: tokens, 7 of 7; none 3 s, 0 of 7 (with the schema enforced the model has no
#: room to reason). Other roles keep the model's default.
JUDGE_THINKING = "low"


class Roles(BaseModel):
    """The model id used for each job. No defaults: every role is named."""

    model_config = ConfigDict(frozen=True)

    drafter: str
    critic: str
    judge: str
    reader: str

    @classmethod
    def all(cls, model: str) -> Roles:
        return cls(drafter=model, critic=model, judge=model, reader=model)


class ReaderQuestion(BaseModel):
    question: str
    expected_answer: str


class Brief(BaseModel):
    """What the document must do. Compiled once, then frozen."""

    model_config = ConfigDict(frozen=True)

    task: str
    genre: str
    title: str
    audience: str
    purpose: str
    key_messages: list[str]
    must_include: list[str]
    constraints: list[str]
    word_range: tuple[int, int]
    reader_questions: list[ReaderQuestion]
    guidelines: str = ""
    email_subject: str = ""


class Source(BaseModel):
    id: str
    path: str
    title: str
    sha256: str
    chars: int
    kind: Literal["file", "url", "research"]
    label: str = ""
    """What a reader of the finished document sees: the file name, the URL, or
    a description of the research report. ``path`` stays machine-specific
    (resume needs it) and never reaches a document."""
    work_id: str = ""
    """For a ``research`` source, the id of its work in the research store."""


class Fact(BaseModel):
    id: str
    source_id: str
    statement: str
    quote: str
    start: int
    end: int


class FigurePlan(BaseModel):
    source_id: str
    kind: str
    x: str
    y: str
    caption: str
    label: str


class SectionPlan(BaseModel):
    title: str
    purpose: str
    key_points: list[str]
    fact_ids: list[str]
    target_words: int
    figure: FigurePlan | None = None


class Outline(BaseModel):
    sections: list[SectionPlan]


class CheckResult(BaseModel):
    name: str
    passed: bool
    details: list[str]
    section_id: str | None = None


class WorkItem(BaseModel):
    level: Literal["section", "outline"]
    section_id: str | None
    reason: str
    source: str  # the name of the check that raised it


class RoundRecord(BaseModel):
    round: int
    checks: list[CheckResult]
    work: list[WorkItem]
    changed_sections: list[str]
    goal_met: bool


class ForAuthors(BaseModel):
    """What is still open when the run stops, for the people who own the document."""

    to_fill: list[str] = []
    """``[TO FILL: ...]`` markers left in the text."""
    weak_statements: list[str] = []
    """Statements the grounding judge still rejected in the last round."""
    partly_read: list[str] = []
    """Sources the run read only in part: cut at the size limit, or research findings only."""


class ComposeResult(BaseModel):
    folder: Path
    outputs: list[Path]
    goal_met: bool
    stop_reason: StopReason
    rounds: list[RoundRecord]
    open_questions: list[str]
    for_authors: ForAuthors
    brief: Brief
    usage: dict[str, int]  # tokens per role

    @property
    def failing_checks(self) -> list[str]:
        """Names of the error-level checks that failed in the last round, in order."""
        from .checks.deterministic import failing_names  # that module imports this one

        return failing_names(self.rounds[-1].checks) if self.rounds else []

    def summary_lines(self) -> list[str]:
        """What the CLI prints after a run."""
        lines = [
            f"folder: {self.folder}",
            f"goal met: {'yes' if self.goal_met else 'no'} ({self.stop_reason})",
        ]
        if self.failing_checks:
            lines.append(f"failing: {', '.join(self.failing_checks)}")
        lines += [f"output: {path}" for path in self.outputs]
        lines.append(f"report: {self.folder / 'report.md'}")
        lines += [f"open: {question}" for question in self.open_questions]
        authors = self.for_authors
        lines.append(
            f"for the authors: {len(authors.to_fill)} to fill, "
            f"{len(authors.weak_statements)} weak statements, "
            f"{len(authors.partly_read)} sources partly read"
        )
        return lines
