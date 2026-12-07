"""The reviewer's brief, as the opening of a call's user prompt."""

from __future__ import annotations


def brief_block(brief: str) -> str:
    """The reviewer's stance, as the opening of the call's user prompt.

    The one thing a reviewer profile contributes that no argument can express:
    the stance the questions are read from, the bar a finding has to clear, and
    what this reviewer will not report. It goes at the top of the *user* prompt
    rather than into the instructions deliberately — the shared scaffold is the
    general rule and the brief is the specific one, and the later, more
    specific statement is the one a model follows.

    Rendered by every call a profile can reach (the review call, the checklist
    probe call and the editor call) so a brief means the same thing in each.

    Returns the empty string for an empty brief, and the callers interpolate
    the result directly — so the default reviewer's prompts are byte-identical
    to the prompts the same run produced before profiles existed.
    """
    stripped = brief.strip()
    if not stripped:
        return ""
    return (
        "REVIEWER BRIEF — the stance this review is written from, and the "
        f"bar a finding has to clear:\n{stripped}\n\n"
    )
