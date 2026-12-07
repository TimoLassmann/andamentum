"""The brief slot in the prompts a reviewer profile can reach in checklist and the editor (the review's own is pinned in ``review/tests``).

A profile's brief is the one thing no argument can express, and it costs a
change to prompt text that every existing run also goes through. So the
property under test here is not "the brief appears" — it is that **an empty
brief changes nothing**: the default reviewer's probe and editor
prompts have to be byte-identical to the prompts those functions built before
profiles existed, or every run in the field starts producing different findings
because a feature nobody enabled was added.

The pin is structural rather than a stored copy of each prompt. Each test
asserts that the only difference a brief makes is a prefix, and that an empty
brief renders no prefix at all:

    prompt(brief=B) == brief_block(B) + prompt(brief="")

which forces ``prompt(brief="") == prompt-with-no-slot`` without a golden file
that would go stale the first time an unrelated line of the scaffold changes.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from andamentum.whetstone.pipeline.checklist.bank import probe_bank_for
from andamentum.whetstone.pipeline.checklist.prompts import probe_prompt
from andamentum.whetstone.pipeline.editor import EditorOutput, _run_editor_on_section
from andamentum.whetstone.pipeline.model import Section
from andamentum.whetstone.brief import brief_block
from andamentum.whetstone.review.context import Piece, ReviewInput
from andamentum.whetstone.pipeline.reviewers import DEFAULT_PROFILE_NAME, PROFILES

BRIEF = PROFILES["methods"].brief

SOURCE = (
    "# Introduction\n\nWe propose a fast method.\n\n"
    "# Results\n\nWe achieve 95% accuracy on the benchmark.\n"
)

SECTIONS = [
    Section(
        id="s1", title="Introduction", text="We propose a fast method.", start=0, end=45
    ),
    Section(
        id="s2",
        title="Results",
        text="We achieve 95% accuracy on the benchmark.",
        start=45,
        end=len(SOURCE),
    ),
]


def _ctx(brief: str = "") -> ReviewInput:
    return ReviewInput(
        model="stub",
        sections=SECTIONS,
        pieces=[Piece(SOURCE, 0)],
        sources=[],
        sources_text="",
        criteria=[],
        max_output_tokens=1000,
        brief=brief,
    )


# ── the block itself ────────────────────────────────────────────────────────


def test_an_empty_brief_renders_nothing_at_all() -> None:
    assert brief_block("") == ""


def test_whitespace_is_not_a_brief() -> None:
    """Otherwise a profile with a stray newline would silently change every
    prompt it reaches while looking, in the profile table, like no brief."""
    assert brief_block("   \n  ") == ""


def test_a_brief_renders_one_block_carrying_its_own_words() -> None:
    block = brief_block(BRIEF)
    assert block.count("REVIEWER BRIEF") == 1
    assert BRIEF in block
    assert block.endswith("\n\n")


# ── the probe prompt ────────────────────────────────────────────────────────


def test_the_probe_prompt_is_unchanged_by_an_empty_brief() -> None:
    probe = probe_bank_for("academic")[0]

    plain = probe_prompt(_ctx(), 0, probe)
    assert plain.startswith("<document>")
    assert "REVIEWER BRIEF" not in plain

    briefed = probe_prompt(_ctx(BRIEF), 0, probe)
    assert briefed == brief_block(BRIEF) + plain


def test_two_probe_prompts_with_the_same_brief_are_identical() -> None:
    """Checklist mode sells comparability run to run; a stance must not make
    the prompt depend on anything but the probe, the document and itself."""
    probe = probe_bank_for("academic")[0]
    assert probe_prompt(_ctx(BRIEF), 0, probe) == probe_prompt(_ctx(BRIEF), 0, probe)


# ── the editor prompt ───────────────────────────────────────────────────────


class _CapturingEditorAgent:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def output_validator(self, fn: Any) -> Any:
        return fn

    async def run(self, prompt: str, **_kwargs: Any) -> Any:
        self.prompts.append(prompt)
        return SimpleNamespace(output=EditorOutput(edits=[]))


async def _editor_prompt(brief: str) -> str:
    agent = _CapturingEditorAgent()
    with (
        patch(
            "andamentum.whetstone.pipeline.editor.build_pydantic_ai_agent",
            return_value=agent,
        ),
        patch("andamentum.whetstone.pipeline.editor.resolve_model", return_value="stub"),
    ):
        await _run_editor_on_section(
            SECTIONS[0],
            ["clarity"],
            [],
            agent_model="stub:none",
            brief=brief,
        )
    return agent.prompts[0]


async def test_the_editor_prompt_is_unchanged_by_an_empty_brief() -> None:
    plain = await _editor_prompt("")
    assert plain.startswith("SECTION TITLE: ")
    assert "REVIEWER BRIEF" not in plain

    briefed = await _editor_prompt(BRIEF)
    assert briefed == brief_block(BRIEF) + plain


# ── the default reviewer carries no brief to carry ──────────────────────────


def test_the_default_reviewer_has_nothing_to_render() -> None:
    assert brief_block(PROFILES["default"].brief) == ""


@pytest.mark.parametrize("name", [n for n in PROFILES if n != DEFAULT_PROFILE_NAME])
def test_every_specialist_renders_exactly_one_block(name: str) -> None:
    block = brief_block(PROFILES[name].brief)
    assert block and block.count("REVIEWER BRIEF") == 1
