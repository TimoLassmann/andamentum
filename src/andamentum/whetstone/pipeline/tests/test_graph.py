"""End-to-end smoke test of the v3 graph with all agents stubbed."""

from __future__ import annotations

import types
from contextlib import ExitStack
from unittest.mock import patch

from andamentum.whetstone.pipeline.consolidate import _Consolidation
from andamentum.whetstone.pipeline.checklist.extract import _ClaimSpans, _Requote
from andamentum.whetstone.pipeline.gaps import _DemandList
from andamentum.whetstone.pipeline.graph import run_review
from andamentum.whetstone.pipeline.review import _CriterionFindings, _RawFinding
from andamentum.whetstone.pipeline.synth import StructuredReview

SRC = (
    "# Introduction\n\nWe propose a fast method.\n\n"
    "# Results\n\nWe achieve 95% accuracy on the benchmark.\n"
)


def _router(defn, _model):
    """Stub for the legacy build_pydantic_ai_agent path (extract, gaps,
    consolidate, synth — everything except review, which now constructs
    its own Agent via ``review._build_agent``)."""
    name = defn.name

    class _Agent:
        def output_validator(self, fn):  # absorbs the lock-and-refine validator
            return fn

        async def run(self, _prompt, **_kwargs):
            if name == "extract_claims":
                out = _ClaimSpans(
                    claims=[
                        "We propose a fast method.",
                        "We achieve 95% accuracy on the benchmark.",
                    ]
                )
            elif name == "requote":
                out = _Requote(quote="")  # give up → unmatched claims drop
            elif name == "gap_analysis":
                out = _DemandList(demands=[])  # no gaps → loop exits at once
            elif name == "consolidate":
                out = _Consolidation(groups=[])  # no merges in this smoke test
            elif name in ("synthesise", "critique_revise"):
                out = StructuredReview(
                    synopsis="A short methods paper.",
                    strengths=["clear contribution"],
                    weaknesses=["accuracy claim lacks a baseline"],
                )
            else:
                out = _CriterionFindings(findings=[])
            return types.SimpleNamespace(output=out)

    return _Agent()


def _build_review_agent_stub(_criterion, _agent_model):
    """Stub for the new ``review._build_agent`` helper. Returns one finding
    per criterion regardless of which criterion is asking — the test
    only cares that the cascade produces *something* per stage."""

    class _Agent:
        def output_validator(self, fn):  # absorbs the lock-and-refine validator
            return fn

        async def run(self, _prompt, **_kwargs):
            return types.SimpleNamespace(
                output=_CriterionFindings(
                    findings=[
                        _RawFinding(
                            issue="accuracy unsupported by a baseline",
                            quote="We achieve 95% accuracy on the benchmark.",
                            severity="major",
                        )
                    ]
                )
            )

    return _Agent()


async def test_graph_runs_end_to_end_to_review_result() -> None:
    mods_using_legacy = ["checklist.extract", "gaps", "consolidate", "synth"]
    with ExitStack() as stack:
        for m in mods_using_legacy:
            stack.enter_context(
                patch(
                    f"andamentum.whetstone.pipeline.{m}.build_pydantic_ai_agent", new=_router
                )
            )
            stack.enter_context(
                patch(f"andamentum.whetstone.pipeline.{m}.resolve_model", new=lambda x: None)
            )
        # review.py no longer uses build_pydantic_ai_agent; it constructs
        # its own Agent via _build_agent. Stub that directly.
        stack.enter_context(
            patch(
                "andamentum.whetstone.pipeline.review._build_agent",
                new=_build_review_agent_stub,
            )
        )
        # Explicit document_type="academic" — the test asserts the
        # SPECS criterion category set, so we must skip the classifier
        # (which with model="stub" would default to "general" → GENERAL
        # criterion set with different category names).
        result = await run_review(SRC, model="stub", cap=1, document_type="academic")

    # It produced a ReviewResult the renderers can consume.
    assert result.summary.startswith("## Summary")
    assert "accuracy claim lacks a baseline" in result.summary
    # Findings survived verification and carry located, section-relative quotes.
    assert result.findings
    f = result.findings[0]
    assert f.quotes and f.quotes[0].text == "We achieve 95% accuracy on the benchmark."
    assert f.category in {
        c.lower()
        for c in ("Story", "Presentation", "Evaluations", "Correctness", "Significance")
    }
    # Document map reflects the sections.
    assert result.document_map
    # Green run: the aggregate-failure gate must not trip.
    assert not result.degraded
    assert result.degraded_reason == ""


async def test_all_criteria_crashed_flags_the_result_degraded() -> None:
    """When EVERY criterion-review call crashes, the run still completes
    (the per-criterion quarantine keeps the pipeline alive) but the
    result must not come back green — the aggregate-failure gate flags
    it with a reason naming the crashed criteria."""

    def _crashing_review_agent(_criterion, _agent_model):
        class _Agent:
            def output_validator(self, fn):
                return fn

            async def run(self, _prompt, **_kwargs):
                raise RuntimeError("simulated criterion crash")

        return _Agent()

    mods_using_legacy = ["checklist.extract", "gaps", "consolidate", "synth"]
    with ExitStack() as stack:
        for m in mods_using_legacy:
            stack.enter_context(
                patch(
                    f"andamentum.whetstone.pipeline.{m}.build_pydantic_ai_agent", new=_router
                )
            )
            stack.enter_context(
                patch(f"andamentum.whetstone.pipeline.{m}.resolve_model", new=lambda x: None)
            )
        stack.enter_context(
            patch(
                "andamentum.whetstone.pipeline.review._build_agent",
                new=_crashing_review_agent,
            )
        )
        result = await run_review(SRC, model="stub", cap=1, document_type="academic")

    # Every criterion is recorded as failed and the gate tripped.
    assert len(result.failed_criteria) == 5
    assert result.degraded
    assert "5/5" in result.degraded_reason
    # The signal already acquired is still returned whole (here: none,
    # but the synthesis summary is still produced rather than raising).
    assert result.findings == []
    assert result.summary
