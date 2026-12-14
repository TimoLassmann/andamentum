"""What every pass of one review shares: the input, the pieces, the counters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ...chunker import chunk
from ...core.agents import TextCutError, ThinkingLevel, run_text
from ..errors import InputTooLongError
from ..pipeline.criteria import Criterion
from ..pipeline.model import Section
from ..reviewed_document import ReviewedDocument
from ..sources import Source, sources_block


# How many more times a call is sent when its answer stops at the output limit.
# Measured on one local model whose thinking sometimes does not end: 2 to 4 of
# 15 review calls of a run stopped at the limit with no text, at 32,000 tokens
# and at 64,000 tokens alike, and the same request completed in the other calls.
CUT_RETRIES = 3


@dataclass(frozen=True)
class Piece:
    """The part of the document one call reads, and where it starts."""

    text: str
    start: int


@dataclass
class ReviewInput:
    model: Any
    sections: list[Section]
    pieces: list[Piece]
    sources: list[Source]
    sources_text: str
    criteria: list[Criterion]
    max_output_tokens: int
    brief: str = ""  # the reviewer's stance, at the top of every finding call
    thinking: ThinkingLevel | None = None  # None: the model's own default
    progress: Callable[[str], None] | None = None
    requests: int = 0
    failed: list[str] = field(default_factory=list)  # criteria whose call failed
    failed_steps: list[str] = field(default_factory=list)  # "repair" / "refute" cut
    piece_of: dict[str, int] = field(default_factory=dict)  # finding id -> piece index
    log: list[str] = field(default_factory=list)  # what was dropped, and why
    unanchored: int = 0
    repaired: int = 0
    dropped: int = 0

    async def ask(self, prompt: str, *, instructions: str) -> str:
        """One plain-text call, counted. A cut answer is asked for again.

        An answer of a review call is short, so one that stops at the output
        limit is a failed call, not a long one. The same request is sent up to
        ``CUT_RETRIES`` more times; the last ``TextCutError`` is raised.
        """
        for attempt in range(CUT_RETRIES + 1):
            try:
                result = await run_text(
                    prompt,
                    model=self.model,
                    instructions=instructions,
                    max_tokens=self.max_output_tokens,
                    thinking=self.thinking,
                )
            except TextCutError as exc:
                if attempt == CUT_RETRIES:
                    raise
                self.note(f"call cut, asked again ({attempt + 1} of {CUT_RETRIES}): {exc}")
                continue
            self.requests += result.requests
            return result.text
        raise AssertionError("unreachable")

    def note(self, line: str) -> None:
        self.log.append(line)
        if self.progress:
            self.progress(line)


def split_input(
    text: str, sources: Sequence[Source], *, max_input_chars: int
) -> tuple[list[Piece], str]:
    """The pieces of *text* and the sources block every piece goes with.

    One piece (the whole text) when text and sources fit in *max_input_chars*;
    otherwise the text is cut at headings, paragraphs and sentences.
    """
    block = sources_block(sources)
    room = max_input_chars - len(block)
    if room < 1:
        raise InputTooLongError(
            f"the sources hold {len(block)} characters; the limit of one call is {max_input_chars}"
        )
    if len(text) <= room:
        return [Piece(text, 0)], block
    return [Piece(c.text, c.start) for c in chunk(text, max_chars=room)], block


def make_input(
    document: ReviewedDocument,
    *,
    model: Any,
    sources: Sequence[Source],
    criteria: Sequence[Criterion],
    max_input_chars: int,
    max_output_tokens: int,
    brief: str,
    progress: Callable[[str], None] | None,
    thinking: ThinkingLevel | None = None,
) -> ReviewInput:
    pieces, block = split_input(document.text, sources, max_input_chars=max_input_chars)
    return ReviewInput(
        model=model,
        sections=document.sections,
        pieces=pieces,
        sources=list(sources),
        sources_text=block,
        criteria=list(criteria),
        max_output_tokens=max_output_tokens,
        brief=brief,
        progress=progress,
        thinking=thinking,
    )
