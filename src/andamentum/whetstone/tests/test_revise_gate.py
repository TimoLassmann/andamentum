"""The gate: code checks first and cheapest first, the judge only after them.

``judge_compare`` is patched: no model is called. The texts are synthetic.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from andamentum.whetstone import Source
from andamentum.whetstone.revise import Check, gate

SOURCES = [
    Source(
        "table.csv",
        "mine,coverage,low,high\nNorth,91.4,88.2,94.1\nSouth,87.3,83.0,90.5",
    )
]
BEFORE = (
    "The Apollo service logged salt readings in the north mine. Coverage there was "
    "91.4 (88.2-94.1) over the study period and the team judged it adequate for daily use."
)
GOOD = (
    "The Apollo service logged salt readings in the north mine. Coverage there was "
    "91.4 (88.2-94.1) over the whole study period, and the team judged that adequate "
    "for daily use."
)


def judge(winner: str = "b", *, consistent: bool = True) -> AsyncMock:
    return AsyncMock(
        return_value=SimpleNamespace(
            winner=winner, confidence=0.8, order_consistent=consistent
        )
    )


async def run(after: str, mock: AsyncMock, **kwargs):
    with patch("andamentum.llm_judge.judge_compare", mock):
        return await gate(
            BEFORE, after, sources=kwargs.pop("sources", SOURCES), judge_model="j", **kwargs
        )


async def test_kept_when_the_counts_hold_and_the_judge_prefers_the_revision() -> None:
    mock = judge("b")
    result = await run(GOOD, mock)
    assert result.kept and result.reason == "kept"
    assert result.counts_before == result.counts_after == {
        "numbers": 0,
        "intervals": 0,
        "placeholders": 0,
    }
    assert (result.judge_winner, result.judge_confidence) == ("b", 0.8)
    assert result.order_consistent is True
    mock.assert_awaited_once()
    # the judge compares the text before (a) with the revision (b)
    assert mock.await_args_list[-1].args == (BEFORE, GOOD)


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        (GOOD.replace("91.4", "93.7"), "numbers"),
        (GOOD.replace("(88.2-94.1)", "(88.2-90.5)"), "intervals"),
        (GOOD + " [TO FILL: sample size]", "placeholders"),
    ],
)
async def test_refused_when_a_counter_goes_up_and_the_judge_is_not_called(
    after: str, reason: str
) -> None:
    mock = judge("b")
    result = await run(after, mock)
    assert not result.kept and result.reason == reason
    assert result.counts_after[reason] == result.counts_before[reason] + 1
    assert result.judge_winner is None
    mock.assert_not_called()


async def test_a_counter_that_stays_the_same_is_no_reason_to_refuse() -> None:
    before = BEFORE + " The south mine reached 99.9."  # 99.9 is in no source
    mock = judge("b")
    with patch("andamentum.llm_judge.judge_compare", mock):
        result = await gate(
            before, GOOD + " The south mine reached 99.9.", sources=SOURCES, judge_model="j"
        )
    assert result.kept
    assert result.counts_before["numbers"] == result.counts_after["numbers"] == 1


async def test_a_caller_check_must_not_go_up_either() -> None:
    figures = Check("figures", lambda text, _s: re.findall(r"Figure \d+", text))
    mock = judge("b")
    result = await run(GOOD + " See Figure 9.", mock, extra_checks=[figures])
    assert not result.kept and result.reason == "extra"
    assert "figures" in result.detail and "Figure 9" in result.detail
    assert result.counts_after["figures"] == 1
    mock.assert_not_called()


async def test_two_checks_with_one_name_are_refused() -> None:
    twin = Check("numbers", lambda _t, _s: [])
    with pytest.raises(ValueError, match="differ"):
        await gate(BEFORE, GOOD, sources=SOURCES, judge_model="j", extra_checks=[twin])


async def test_refused_for_length_without_a_target_beyond_the_slack() -> None:
    from andamentum.whetstone.revise import LENGTH_SLACK

    assert LENGTH_SLACK == 0.5
    mock = judge("b")
    short = "The Apollo service logged salt readings in the north mine."
    result = await run(short, mock)
    assert not result.kept and result.reason == "length"
    assert (result.words_before, result.words_after) == (28, 10)
    mock.assert_not_called()
    # 40% longer is inside the default; 60% longer is not
    inside = BEFORE + " " + " ".join(["more"] * 11)
    assert (await run(inside, judge("b"))).reason == "kept"
    outside = BEFORE + " " + " ".join(["more"] * 17)
    assert (await run(outside, judge("b"))).reason == "length"


async def test_length_slack_is_an_argument_of_the_gate() -> None:
    longer = GOOD + " " + " ".join(["more"] * 8)  # 14 words more
    assert (await run(longer, judge("b"), length_slack=0.25)).reason == "length"
    assert (await run(longer, judge("b"), length_slack=0.5)).kept


async def test_a_target_replaces_the_share_of_the_text_before() -> None:
    mock = judge("b")
    inside = await run(GOOD, mock, target_words=(28, 40))
    assert inside.kept
    outside = await run(GOOD, judge("b"), target_words=(5, 10))
    assert not outside.kept and outside.reason == "length"
    assert "target is 5 to 10" in outside.detail


async def test_refused_when_the_judge_prefers_the_text_before() -> None:
    result = await run(GOOD, judge("a"))
    assert not result.kept and result.reason == "judge"
    assert result.judge_winner == "a"


async def test_a_tie_is_not_kept() -> None:
    result = await run(GOOD, judge("tie", consistent=False))
    assert not result.kept and result.reason == "judge"
    assert (result.judge_winner, result.order_consistent) == ("tie", False)


async def test_a_win_in_one_order_only_counts_as_a_tie() -> None:
    result = await run(GOOD, judge("b", consistent=False))
    assert not result.kept and result.reason == "judge_order"
    assert "one order only" in result.detail
    assert (result.judge_winner, result.order_consistent) == ("b", False)


async def test_the_same_text_is_refused_without_the_judge() -> None:
    mock = judge("b")
    result = await run(BEFORE + "\n", mock)
    assert not result.kept and result.reason == "unchanged"
    mock.assert_not_called()


async def test_the_sources_reach_the_judge_as_its_context() -> None:
    mock = judge("b")
    await run(GOOD, mock)
    context = mock.await_args_list[-1].kwargs["context"]
    assert context.startswith("The task was to write the document from these inputs:")
    assert '<source name="table.csv">' in context and "North,91.4" in context
    assert mock.await_args_list[-1].kwargs["model"] == "j"


async def test_with_no_sources_the_judge_gets_no_context() -> None:
    mock = judge("b")
    await run(GOOD, mock, sources=[])
    assert mock.await_args_list[-1].kwargs["context"] is None


async def test_the_judge_criteria_reach_the_judge() -> None:
    mock = judge("b")
    criteria = [SimpleNamespace(name="clarity", description="clear")]
    await run(GOOD, mock, judge_criteria=criteria)
    assert mock.await_args_list[-1].kwargs["criteria"] == criteria
