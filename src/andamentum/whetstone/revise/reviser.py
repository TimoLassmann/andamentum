"""The reviser: one plain-text call that writes the whole document again.

The prompt holds the sources, the current text and the findings in the line
format the reviewer writes (``review/lines.py``); the answer is the new text.
Nothing is parsed out of it but a code fence the model may have put around it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from andamentum.core.agents import ThinkingLevel, run_text

from ..review.lines import format_findings
from ..schemas import Finding
from .gate import LENGTH_SLACK, words
from ..sources import Source, sources_block

_RULES = """\
You revise a document. You are given the current text, a list of findings about it and, \
when there are any, the sources it was written from. Write the whole document again, \
with the findings fixed.

Rules:
- Answer with the document and nothing else: no comment, no list of changes, no code fence.
- Fix every finding you can fix from the text and the sources. Where a fix needs a fact \
you do not have, leave that place as it is.
- Keep every paragraph that no finding touches exactly as it is, character for character.
{form}
- Every number in the document comes from the sources or from the text as it is. Where a \
number disagrees with a source, write the source's number. Never write a number that \
neither gives.
- Leave no placeholder such as [TO FILL ...] or [CITE ...] that was not there before.\
"""

_MARKDOWN_FORM = """\
- Keep the form of the text: it is markdown. Keep every heading at its level, every \
list, table, code fence and piece of emphasis as it is written, except where a finding \
needs a change in it, and keep blocks separated by a blank line."""

_WORD_FORM = """\
- Keep the form of the text: a heading is a line that starts with # (one # per level), a \
table is lines of | cell | cell |, every other paragraph is one line, and blocks are \
separated by a blank line."""

_WORD_RULES = """\
- The text is for a Word file. Do not add a heading, change a heading's level, turn a \
heading into a paragraph or the other way round, and do not add, remove or reshape a \
table (the same rows and the same cells in each). A table cell may change its words. \
Changes of these kinds cannot be carried into the file.\
"""

_FENCE = re.compile(r"^```[\w-]*\s*\n(.*)\n```\s*$", re.DOTALL)
_TAGGED = re.compile(r"^<document>\s*\n?(.*?)\n?\s*</document>\s*$", re.DOTALL)


@dataclass(frozen=True)
class Revision:
    text: str
    requests: int
    seconds: float
    input_tokens: int
    output_tokens: int


def _bare(answer: str) -> str:
    """*answer* without a fence or a ``<document>`` tag around all of it."""
    text = answer.strip()
    for pattern in (_FENCE, _TAGGED):
        match = pattern.match(text)
        if match:
            text = match.group(1).strip()
    return text


def instructions(
    *,
    word_input: bool,
    markdown: bool,
    words_now: int,
    length_slack: float = LENGTH_SLACK,
    rules: str = "",
    target_words: tuple[int, int] | None = None,
) -> str:
    form = _MARKDOWN_FORM if markdown else _WORD_FORM
    parts = [_RULES.format(form=form) + ("\n" + _WORD_RULES if word_input else "")]
    # The gate refuses a length outside this range, so the reviser is told it.
    low, high = target_words or (
        round(words_now * (1 - length_slack)),
        round(words_now * (1 + length_slack)),
    )
    parts.append(
        f"The document is {words_now} words now. The revision must be between {low} "
        f"and {high} words: fix the findings by changing words, not by adding "
        "sections or passages the text does not need."
    )
    if rules.strip():
        parts.append(f"The writer's own rules, which you keep:\n{rules.strip()}")
    return "\n\n".join(parts)


def prompt(
    text: str,
    findings: Sequence[Finding],
    sources: Sequence[Source],
    refusal: str = "",
) -> str:
    block = sources_block(sources)
    return (
        (f"{block}\n\n" if block else "")
        + f"<document>\n{text}\n</document>\n\n"
        + f"Findings:\n\n{format_findings(list(findings))}"
        + (f"\n\n{refusal}" if refusal else "")
    )


async def revise_text(
    text: str,
    findings: Sequence[Finding],
    *,
    model: Any,
    sources: Sequence[Source],
    word_input: bool,
    markdown: bool,
    length_slack: float = LENGTH_SLACK,
    rules: str = "",
    target_words: tuple[int, int] | None = None,
    max_output_tokens: int = 32_000,
    refusal: str = "",
    thinking: ThinkingLevel | None = None,
) -> Revision:
    """The document again, with *findings* fixed. Raises ``TextCutError`` when cut.

    *refusal* is the plain statement of why an earlier attempt was refused (the
    retry of a round); it is added after the findings.
    """
    answer = await run_text(
        prompt(text, findings, sources, refusal),
        model=model,
        instructions=instructions(
            word_input=word_input,
            markdown=markdown,
            words_now=words(text),
            length_slack=length_slack,
            rules=rules,
            target_words=target_words,
        ),
        max_tokens=max_output_tokens,
        thinking=thinking,
    )
    return Revision(
        text=_bare(answer.text),
        requests=answer.requests,
        seconds=answer.seconds,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
    )
