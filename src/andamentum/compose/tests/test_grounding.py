from __future__ import annotations

from ._stub import with_usage
from andamentum.compose.checks import grounding
from andamentum.compose.checks.grounding import (
    GroundingVerdict,
    Unsupported,
    check_grounding,
    cited_sentences,
    sentences,
    unmarked_sentences,
)
from andamentum.compose.log import ActionLog
from andamentum.compose.schemas import JUDGE_THINKING, Fact
from andamentum.compose.bundle import Section

FACTS = [
    Fact(
        id="f1",
        source_id="a",
        statement="Apollo cut costs 12%",
        quote="costs fell by 12%",
        start=0,
        end=5,
    ),
    Fact(
        id="f2",
        source_id="a",
        statement="Launch in May",
        quote="launch is set for May",
        start=6,
        end=9,
    ),
]


def sec(i: int, body: str) -> Section:
    return Section(
        id=f"s{i:02d}",
        title=f"T{i}",
        order=i * 10,
        revision=1,
        status="drafted",
        body=body,
    )


def test_marker_attaches_to_preceding_sentence():
    pairs = cited_sentences(
        "Costs fell. [[f1]] Launch is in May [[f2]]. Nothing cited here."
    )
    assert pairs == [("Costs fell.", ["f1"]), ("Launch is in May.", ["f2"])]


def test_sentences_without_markers_are_ignored():
    assert cited_sentences("Plain sentence. Another one.") == []


async def test_one_call_per_changed_section_and_cache(tmp_path, monkeypatch):
    calls: list[str] = []

    async def fake(model, *, instructions, output_type, user_message, **kw):
        calls.append(user_message)
        assert model == "judge:m"
        assert output_type is GroundingVerdict
        if "Launch" in user_message:
            return GroundingVerdict(
                unsupported=[
                    Unsupported(
                        marker="f2",
                        sentence="Launch is in June.",
                        reason="quote says May",
                    )
                ]
            )
        return GroundingVerdict(unsupported=[])

    monkeypatch.setattr(grounding, "run_agent_with_usage", with_usage(fake))
    log = ActionLog(tmp_path)
    cache: dict = {}
    sections = [
        sec(1, "Costs fell 12%. [[f1]]"),
        sec(2, "Launch is in June. [[f2]]"),
        sec(3, "No citations at all."),
    ]
    results = await check_grounding(
        sections, facts=FACTS, model="judge:m", log=log, cache=cache, require_support=False
    )
    assert len(calls) == 2
    assert [(r.section_id, r.passed) for r in results] == [
        ("s01", True),
        ("s02", False),
    ]
    assert "f2" in results[1].details[0]
    assert "quote says May" in calls[1] or "launch is set for May" in calls[1]

    again = await check_grounding(
        sections, facts=FACTS, model="judge:m", log=log, cache=cache, require_support=False
    )
    assert len(calls) == 2  # all cached
    assert [r.passed for r in again] == [True, False]

    changed = [sec(1, "Costs fell 12%. [[f1]]"), sec(2, "Launch is in May. [[f2]]")]
    await check_grounding(
        changed,
        facts=FACTS,
        model="judge:m",
        log=log,
        cache=cache,
        require_support=False,
    )
    assert len(calls) == 3  # only the changed section was re-judged
    assert all(r["role"] == "judge" for r in log.records())


async def test_unknown_fact_ids_are_left_to_deterministic_check(tmp_path, monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("no model call expected")

    monkeypatch.setattr(grounding, "run_agent_with_usage", boom)
    results = await check_grounding(
        [sec(1, "Claim. [[f99]]")],
        facts=FACTS,
        model="m",
        log=ActionLog(tmp_path),
        cache={},
        require_support=False,
    )
    assert results == []


def test_sentences_include_the_unmarked_ones_and_cited_sentences_filter_them():
    body = "Plain claim. Costs fell. [[f1]] Another plain one."
    assert sentences(body) == [
        ("Plain claim.", []),
        ("Costs fell.", ["f1"]),
        ("Another plain one.", []),
    ]
    assert cited_sentences(body) == [("Costs fell.", ["f1"])]


def test_to_fill_tables_and_figures_are_not_unmarked_claims():
    body = (
        "Revenue doubled.\n\n"
        "[TO FILL: the exact figure]\n\n"
        "| group | score |\n|---|---|\n| A | 1 |\n\n"
        "![Scores by group](figures/scores.png){#fig:scores}\n\n"
        "Costs fell 12%. [[f1]]"
    )
    assert unmarked_sentences(body) == ["Revenue doubled."]


def test_a_claim_with_a_placeholder_beside_it_is_still_judged():
    body = (
        "Our method reproduced the benchmark [TO FILL: marker]. "
        "[TO FILL: the pilot size]\n\n"
        "We used [TO FILL: software name] for every step."
    )
    assert unmarked_sentences(body) == [
        "Our method reproduced the benchmark.",
        "We used for every step.",
    ]


def test_a_lead_in_line_above_a_table_is_judged_alone():
    body = (
        "Scores by group follow.\n| a | b |\n|---|---|\n| 1 | 2 |\n"
        "![Plot](figures/p.png)\nWe saw gains."
    )
    assert unmarked_sentences(body) == ["Scores by group follow.", "We saw gains."]


class Scripted:
    """A judge that records its calls and returns a fixed verdict."""

    def __init__(self, verdict: GroundingVerdict) -> None:
        self.verdict = verdict
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, model, *, instructions, user_message, **kw):
        self.calls.append((instructions, user_message))
        return self.verdict


async def grounded(tmp_path, monkeypatch, sections, *, require_support, verdict):
    judge = Scripted(verdict)
    monkeypatch.setattr(grounding, "run_agent_with_usage", with_usage(judge))
    results = await check_grounding(
        sections,
        facts=FACTS,
        model="judge:m",
        log=ActionLog(tmp_path),
        cache={},
        require_support=require_support,
    )
    return judge, results


async def test_unmarked_sentences_are_sent_only_when_support_is_required(
    tmp_path, monkeypatch
):
    body = "Costs fell 12%. [[f1]] Sales doubled in Perth."
    empty = GroundingVerdict(unsupported=[])
    off, _ = await grounded(
        tmp_path, monkeypatch, [sec(1, body)], require_support=False, verdict=empty
    )
    on, _ = await grounded(
        tmp_path, monkeypatch, [sec(1, body)], require_support=True, verdict=empty
    )
    assert "SENTENCES WITHOUT A MARKER" not in off.calls[0][1]
    assert "u1. Sales doubled in Perth." in on.calls[0][1]
    assert "SENTENCES WITHOUT A MARKER" in on.calls[0][1]
    assert off.calls[0][0] == grounding.GROUNDING_INSTRUCTIONS
    assert grounding.UNMARKED_INSTRUCTIONS in on.calls[0][0]


async def test_an_unmarked_claim_fails_grounding(tmp_path, monkeypatch):
    verdict = GroundingVerdict(
        unsupported=[
            Unsupported(
                marker="none",
                sentence="Sales doubled in Perth.",
                reason="a result without evidence",
            )
        ]
    )
    _, results = await grounded(
        tmp_path,
        monkeypatch,
        [sec(1, "Sales doubled in Perth.")],
        require_support=True,
        verdict=verdict,
    )
    (result,) = results
    assert result.passed is False and result.section_id == "s01"
    assert result.details == [
        "unmarked: Sales doubled in Perth. (a result without evidence)"
    ]


async def test_a_section_without_markers_is_judged_only_when_support_is_required(
    tmp_path, monkeypatch
):
    empty = GroundingVerdict(unsupported=[])
    sections = [sec(1, "We chose a paired design.")]
    off, none = await grounded(
        tmp_path, monkeypatch, sections, require_support=False, verdict=empty
    )
    on, judged = await grounded(
        tmp_path, monkeypatch, sections, require_support=True, verdict=empty
    )
    assert off.calls == [] and none == []
    assert len(on.calls) == 1 and [r.passed for r in judged] == [True]


async def test_nothing_is_sent_when_every_unmarked_line_is_a_placeholder(
    tmp_path, monkeypatch
):
    judge, results = await grounded(
        tmp_path,
        monkeypatch,
        [sec(1, "[TO FILL: the pilot size]\n\n| a | b |\n|---|---|\n| 1 | 2 |")],
        require_support=True,
        verdict=GroundingVerdict(unsupported=[]),
    )
    assert judge.calls == [] and results == []


def test_the_grounding_prompt_carries_the_claim_kind_labels_verbatim():
    from andamentum.compose.harness.draft.claim_kind_question import (
        CLAIM_KIND_QUESTION,
    )

    assert CLAIM_KIND_QUESTION.options is not None
    for kind, description in CLAIM_KIND_QUESTION.options.items():
        assert f"- {kind}: {description}" in grounding.UNMARKED_INSTRUCTIONS
    # The labelling tie-break would let a result inside a judgement pass.
    assert "pick interpretation" not in grounding.UNMARKED_INSTRUCTIONS
    assert "in any part needs a marker" in grounding.UNMARKED_INSTRUCTIONS


def test_a_full_stop_before_a_lower_case_word_does_not_end_the_sentence():
    body = "SaltLog runs per site, e.g. in Apollo and Jane. It rose by 4% [[f1]]. Then it fell."
    assert [s for s, _ in grounding.sentences(body)] == [
        "SaltLog runs per site, e.g. in Apollo and Jane.",
        "It rose by 4%.",
        "Then it fell.",
    ]


async def test_the_judge_thinks_at_the_judge_level(tmp_path, monkeypatch):
    sent: list[object] = []

    async def fake(model, *, instructions, output_type, user_message, **kw):
        sent.append(kw.get("model_settings"))
        return GroundingVerdict(unsupported=[])

    monkeypatch.setattr(grounding, "run_agent_with_usage", with_usage(fake))
    for model in ("ollama:apollo", "anthropic:claude-haiku-4-5"):
        await check_grounding(
            [sec(1, "Apollo cut costs. [[f1]]")],
            facts=FACTS,
            model=model,
            log=ActionLog(tmp_path),
            cache={},
            require_support=False,
        )
    assert sent == [{"openai_reasoning_effort": JUDGE_THINKING}, None]
