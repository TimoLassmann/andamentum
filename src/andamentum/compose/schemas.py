"""Data models for compose. Flat on purpose: small models fill them."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

# "reader" is no role of ``Roles``; the Word draft's cite loop still logs its
# per-sentence verdict under that name (``harness/draft/cite.py``).
Role = Literal["drafter", "critic", "judge", "reader"]
ROLE_NAMES: tuple[Role, ...] = ("drafter", "critic", "judge")
StopReason = Literal["goal_met", "no_progress", "cap_reached", "unresolvable"]


class Roles(BaseModel):
    """The model id used for each job. No defaults: every role is named."""

    model_config = ConfigDict(frozen=True)

    drafter: str
    critic: str
    judge: str

    @classmethod
    def all(cls, model: str) -> Roles:
        return cls(drafter=model, critic=model, judge=model)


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
    """One round of the revise loop: what the review found and what the gate did."""

    round: int
    findings: int
    blocking: int
    """Findings of major or moderate severity: what keeps the condition from holding."""
    goal_met: bool
    reason: str
    """Why the condition held or did not."""
    gate: str = ""
    """What the gate decided about the revision: ``kept``, or the reason it was
    refused (``length``, ``numbers``, ``extra``, ``judge``, ...); empty when no
    revision was made."""
    gate_detail: str = ""


class Improvement(BaseModel):
    """What the revise loop did to the document (``improve.json``)."""

    stop_reason: StopReason
    reason: str
    rounds: list[RoundRecord]
    changed_sections: list[str]
    checks: list[CheckResult]
    """The deterministic checks over the final text."""
    open_findings: list[str]
    """The findings of the last review, one line each (empty when it was clean)."""
    left_for_authors: list[str]
    """What the code checks still find: ``check: item``."""


class ForAuthors(BaseModel):
    """What is still open when the run stops, for the people who own the document."""

    to_fill: list[str] = []
    """``[TO FILL: ...]`` markers left in the text."""
    open_findings: list[str] = []
    """Findings the last review still held, and what the code checks still found
    (numbers no source gives, intervals no source line holds)."""
    partly_read: list[str] = []
    """Sources the run read only in part: cut at the size limit, or research findings only."""


class ComposeResult(BaseModel):
    folder: Path
    outputs: list[Path]
    goal_met: bool
    stop_reason: StopReason
    rounds: list[RoundRecord]
    failing_checks: list[str]
    """Names of the error-level deterministic checks that fail on the final text."""
    open_questions: list[str]
    for_authors: ForAuthors
    brief: Brief
    usage: dict[str, int]  # tokens per role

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
            f"{len(authors.open_findings)} open findings, "
            f"{len(authors.partly_read)} sources partly read"
        )
        return lines
