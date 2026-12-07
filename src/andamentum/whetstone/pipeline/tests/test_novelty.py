"""Novelty helpers: extractor, searches, verdicts.

Coverage:
  - severity scaling: ≥0.7 → major / high, ≥0.4 → moderate / medium,
    else minor / low
  - is_novel=True verdicts produce NO Finding (silence on confirmation)
  - per-target deep_research crash does not abort the loop
"""

from __future__ import annotations

from unittest.mock import patch


from andamentum.whetstone.pipeline.novelty import (
    NoveltyEvidence,
    NoveltyTarget,
    SimilarWorkRef,
    flag_novelty_targets,
    judge_novelty,
    run_novelty_searches,
    verdicts_to_findings,
)


# ── Helpers ────────────────────────────────────────────────────────────────


_TARGET = NoveltyTarget(
    claim_text="We present the first end-to-end neural framework for X.",
    short_summary="First end-to-end neural framework for X",
    why_load_bearing="Contribution statement in the abstract.",
)


# ── Pure-function tests ────────────────────────────────────────────────────


def test_judge_novelty_high_confidence_yields_major_severity() -> None:
    """confidence >= 0.7 -> major severity, high confidence band."""
    ev = NoveltyEvidence(
        target=_TARGET, is_novel=False, confidence=0.85, assessment="..."
    )
    verdicts = judge_novelty([ev])
    assert len(verdicts) == 1
    assert verdicts[0].severity == "major"
    assert verdicts[0].confidence_band == "high"
    assert verdicts[0].is_novel is False


def test_judge_novelty_moderate_confidence_yields_moderate_severity() -> None:
    """0.4 <= confidence < 0.7 -> moderate severity, medium band."""
    ev = NoveltyEvidence(
        target=_TARGET, is_novel=False, confidence=0.55, assessment="..."
    )
    verdicts = judge_novelty([ev])
    assert verdicts[0].severity == "moderate"
    assert verdicts[0].confidence_band == "medium"


def test_judge_novelty_low_confidence_yields_minor_severity() -> None:
    """confidence < 0.4 -> minor severity, low band."""
    ev = NoveltyEvidence(
        target=_TARGET, is_novel=False, confidence=0.2, assessment="..."
    )
    verdicts = judge_novelty([ev])
    assert verdicts[0].severity == "minor"
    assert verdicts[0].confidence_band == "low"


def test_judge_novelty_is_novel_true_produces_no_finding() -> None:
    """is_novel=True yields verdict with severity=None;
    verdicts_to_findings drops it (silence on confirmation)."""
    ev = NoveltyEvidence(
        target=_TARGET, is_novel=True, confidence=0.95, assessment="confirmed novel"
    )
    verdicts = judge_novelty([ev])
    assert verdicts[0].severity is None
    findings = verdicts_to_findings(verdicts)
    assert findings == []


def test_judge_novelty_evidence_with_error_skipped() -> None:
    """A NoveltyEvidence carrying an error (the per-target search
    crashed) produces no verdict — we have no signal to report on."""
    ev = NoveltyEvidence(target=_TARGET, error="deep_research timeout")
    verdicts = judge_novelty([ev])
    assert verdicts == []


def test_verdicts_to_findings_maps_severity_into_finding() -> None:
    """Contradicted claim → a public Finding with category 'novelty', no
    quote and severity matching the verdict."""
    ev = NoveltyEvidence(
        target=_TARGET,
        is_novel=False,
        confidence=0.85,
        assessment="...",
        similar_work=[
            SimilarWorkRef(
                title="A 2024 paper on X",
                url="https://example.org/x",
                relevance="direct",
                summary="Already presents an end-to-end neural pipeline.",
            )
        ],
    )
    verdicts = judge_novelty([ev])
    findings = verdicts_to_findings(verdicts)
    assert len(findings) == 1
    f = findings[0]
    assert f.category == "novelty"
    assert f.quotes == []
    assert f.severity == "major"
    assert "Literature search" in f.rationale


async def test_run_novelty_searches_helper_isolates_per_target_failures() -> None:
    """If deep_research crashes for one target, others still produce
    evidence — the failed target gets error=... in its NoveltyEvidence."""
    targets = [
        NoveltyTarget(
            claim_text="claim 1",
            short_summary="claim 1 summary",
            why_load_bearing="why 1",
        ),
        NoveltyTarget(
            claim_text="claim 2",
            short_summary="claim 2 summary",
            why_load_bearing="why 2",
        ),
    ]

    from andamentum.deep_research.novelty import NoveltyReport

    call_count = [0]

    async def _stub_run_novelty_check(claim, **_kw):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("simulated deep_research crash")
        return NoveltyReport(
            claim=claim, is_novel=False, confidence=0.8, assessment="found prior work"
        )

    with patch(
        "andamentum.deep_research.run_novelty_check",
        new=_stub_run_novelty_check,
    ):
        evidence = await run_novelty_searches(
            targets, agent_model="stub", search_depth=1
        )
    assert len(evidence) == 2
    assert evidence[0].error is not None
    assert evidence[1].error is None
    assert evidence[1].is_novel is False


async def test_flag_novelty_targets_empty_source_returns_no_targets() -> None:
    """A whitespace-only source skips the extractor LLM call entirely."""
    targets = await flag_novelty_targets([], "   \n\n   ", agent_model="stub", cap=8)
    assert targets == []


async def test_novelty_extractor_asks_a_self_hosted_ollama_for_a_native_schema() -> None:
    """The extractor's output type is a NativeOutput only for a self-hosted model."""
    from pydantic_ai.output import NativeOutput

    seen: list[object] = []

    class _Stop(Exception):
        pass

    def fake_agent(model, *, output_type, instructions):
        seen.append(output_type)
        raise _Stop

    with patch("andamentum.whetstone.pipeline.novelty.Agent", fake_agent):
        for model in ("ollama:apollo", "openai:gpt-5.4-nano", "ollama:apollo-cloud"):
            await flag_novelty_targets([], "text", agent_model=model, cap=1)

    assert isinstance(seen[0], NativeOutput)
    assert not isinstance(seen[1], NativeOutput)
    assert not isinstance(seen[2], NativeOutput)
