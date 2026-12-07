"""The two prompts of a probe call: one for each shape.

A probe call sends the whole document and every source (the same material
block the reviewer sends), the check, and how many instances to report. The
answer is plain text in blocks that code reads (``review.lines``); a
``presence`` block quotes the document, an ``absence`` block names what is
missing and the search terms that would show it present.
"""

from __future__ import annotations

from ...brief import brief_block
from ...review.context import ReviewInput
from ...review.prompts import material
from .probes import Probe, ProbeShape

_RULES = """\
Rules:
- severity is major (the document is wrong, unsupported or unusable as it stands), \
moderate (a competent reader will notice it and it weakens the document), or minor \
(a local improvement). When unsure between two, pick the lower.
- Write to the author as "you", in plain words. issue: what is wrong and what it \
costs the reader. fix: ONE concrete action, starting with a verb; not a list of \
options.
- Report only instances of the check named below. Ignore every other problem; \
other checks cover those."""

_PRESENCE_FORMAT = f"""\
Answer with one block per instance, exactly in this form:

FINDING
severity: major | moderate | minor
quote: "words copied exactly from the document"
issue: what is wrong and what it costs the reader
fix: one action for the author, starting with a verb
END

{_RULES}
- quote copies the document's own words, the shortest span that shows the problem \
(a sentence at most). Never paraphrase inside a quote; a quote that is not in the \
document is looked up and, if it cannot be found, the finding is dropped.
- A finding that rests on a source file adds a line: source: SOURCE NAME | "words \
copied exactly from that source".
- If there is no instance, answer with the single line NONE."""

_ABSENCE_FORMAT = f"""\
This check is about something that is MISSING, so there is nothing to quote. Answer \
with one block per instance, exactly in this form:

FINDING
severity: major | moderate | minor
missing: the specific thing that is absent, named concretely
terms: term one | term two | term three
issue: what is missing and what its absence costs the reader
fix: one action for the author, starting with a verb
END

{_RULES}
- terms are 2 to 4 words or short phrases you would expect to find in the document \
if the missing thing were present, separated by bars. The document is searched for \
them, and if ANY of them appears the finding is discarded as mistaken. Search the \
document yourself before you report.
- If nothing is missing, answer with the single line NONE."""

_SOURCE_NOTE = (
    "The sources are what the document was written from. Use them to judge the "
    "document; a finding may quote one."
)


def instructions_for(shape: ProbeShape) -> str:
    """The static half of a probe call; it varies only by shape."""
    intro = (
        "You run ONE named check over a document its author wants to improve. You "
        "read all of it, and all the source files it was written from when any "
        "are given.\n\n"
    )
    return intro + (_PRESENCE_FORMAT if shape == "presence" else _ABSENCE_FORMAT)


def _quota_clause(probe: Probe) -> str:
    """How many instances to return — the field that carries the mode.

    A quota turns the task into a ranking with a fixed output size. No quota has
    to bless the empty answer, or the model invents an instance rather than
    return nothing.
    """
    if probe.quota is not None:
        return (
            f"Find the {probe.quota} MOST SERIOUS instances. Report exactly "
            f"{probe.quota} unless the document genuinely contains fewer."
        )
    return (
        "Report every instance you find. If there are none, answer NONE — that "
        "is a valid and useful answer."
    )


def _tags_clause(probe: Probe) -> str:
    """The closed label set, when the probe declares one."""
    if not probe.tags:
        return ""
    return (
        "\n\nAdd a line `tag: LABEL` to each block, with LABEL exactly one of: "
        f"{', '.join(probe.tags)}."
    )


def probe_prompt(ctx: ReviewInput, piece: int, probe: Probe) -> str:
    """The prompt of one probe over one piece: the stance, the material, the check."""
    note = f"{_SOURCE_NOTE}\n\n" if ctx.sources_text else ""
    return (
        f"{brief_block(ctx.brief)}{material(ctx, piece)}\n\n{note}"
        f"CHECK: {probe.title}\n\n{probe.instruction.strip()}\n\n"
        f"{_quota_clause(probe)}{_tags_clause(probe)}"
    )
