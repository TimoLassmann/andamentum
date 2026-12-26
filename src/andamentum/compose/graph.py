"""The compose orchestrator: a pydantic-graph state machine over a bundle.

    Ingest -> CompileBrief -> Research -> Evidence -> Plan -> Draft -> Improve -> Finish
        Research -> Evidence      skipped unless the run was started with --research
    Draft -> Finish               nothing could be drafted (unresolvable)

``Improve`` joins the sections under their headings, runs the one revise loop
(``whetstone.revise_document``: review, rewrite the whole document, gate) and
writes the sections it kept back. The loop is bounded by
``ComposeDeps.max_rounds`` (dialect L5). The bundle on disk is the durable store
(L1): every node saves what it produced, and a node whose output is already
there is skipped, so a resumed run continues where the last one stopped (a
finished ``Improve`` leaves ``improve.json``). Nodes only route and assign
state; the work is in workers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_graph import BaseNode, End, GraphBuilder, GraphRunContext

from andamentum.compose.bundle import Bundle

from . import store
from .brief import compile_brief
from .checks.deterministic import failing_names, to_fill_items
from .evidence import (
    extract_facts,
    ingest_sources,
    is_tabular,
    stored_source_path,
    table_facts,
    was_cut,
)
from .genres import Genre, genre_for
from .log import ActionLog
from .improve import improve
from .plan import make_outline
from .render import ProvenanceRequired, render_outputs
from .research import (
    RESEARCH_DB,
    ResearchSetup,
    ResearchSetupError,
    degraded_notes,
    research_facts,
    research_sources,
    run_research,
)
from .schemas import (
    Brief,
    ComposeResult,
    Fact,
    ForAuthors,
    Improvement,
    Outline,
    Roles,
    Source,
    StopReason,
)
from .steps import (
    add_figure,
    call_counts,
    first_sentences,
    plan_for,
    sync_sections,
    write_report,
)
from .write import draft_section

if TYPE_CHECKING:
    from andamentum.deep_research import ResearchResult

DEFAULT_MAX_ROUNDS = 4


@dataclass(frozen=True)
class ComposeDeps:
    """What a run is given."""

    roles: Roles
    bundle_dir: Path
    task: str
    genre_spec: str | None  # a pack name or YAML path; None = the brief picks
    source_paths: tuple[str, ...]
    log: ActionLog
    progress: Callable[[str], None]
    max_rounds: int = DEFAULT_MAX_ROUNDS
    research: ResearchSetup | None = None
    research_requested: bool = False  # the bundle was started with --research
    confirm_own_sources: bool = False
    provenance: bool = True
    formats: tuple[str, ...] | None = None


@dataclass
class ComposeState:
    """The run's artefacts. Written only by nodes."""

    brief: Brief | None = None
    genre: Genre | None = None
    sources: list[Source] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    research: ResearchResult | None = None
    outline: Outline | None = None
    improvement: Improvement | None = None
    open_questions: list[str] = field(default_factory=list)
    cut_sources: list[str] = field(
        default_factory=list
    )  # labels of sources read in part
    stop_reason: StopReason | None = None


Ctx = GraphRunContext[ComposeState, ComposeDeps]


def _note(state: ComposeState, text: str) -> None:
    if text not in state.open_questions:
        state.open_questions.append(text)


def _source_label(source: Source) -> str:
    return source.label or source.title


def _partly_read(state: ComposeState) -> list[str]:
    """Sources the run read in part: cut at the size limit, or research findings only."""
    research = [_source_label(s) for s in state.sources if s.kind == "research"]
    return list(dict.fromkeys([*state.cut_sources, *research]))


def require_provenance(genre: Genre, *, provenance: bool) -> None:
    """Refuse early, before any model call, what render would refuse at the end."""
    if not provenance and genre.provenance_required:
        raise ProvenanceRequired(
            f"genre {genre.name!r} requires provenance markers; "
            "they cannot be switched off"
        )


def _tabular(state: ComposeState) -> list[Source]:
    return [s for s in state.sources if is_tabular(s.path)]


def _text_sources(state: ComposeState) -> list[Source]:
    return [s for s in state.sources if not is_tabular(s.path)]


def _was_cut(deps: ComposeDeps, source: Source) -> bool:
    """Whether this source was read only in part (recomputed when a run resumes)."""
    if not is_tabular(source.path):
        return was_cut(source.chars)
    text = stored_source_path(deps.bundle_dir, source).read_text(encoding="utf-8")
    return table_facts(source, text, first_number=1).cut


def _need(state: ComposeState) -> tuple[Brief, Genre]:
    assert state.brief is not None and state.genre is not None  # topology
    return state.brief, state.genre


@dataclass
class Ingest(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Harvest every source into the bundle (skipped when already done)."""

    async def run(self, ctx: Ctx) -> CompileBrief:
        deps, state = ctx.deps, ctx.state
        if store.has(deps.bundle_dir, store.SOURCES):
            state.sources = store.load_sources(deps.bundle_dir)
            return CompileBrief()
        paths = list(deps.source_paths)
        deps.progress(f"Ingest: {len(paths)} source(s)")
        sources = await ingest_sources(
            paths,
            bundle_dir=deps.bundle_dir,
            confirm_own_sources=deps.confirm_own_sources,
        )
        state.sources = sources
        store.save_sources(deps.bundle_dir, sources)
        return CompileBrief()


@dataclass
class CompileBrief(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Compile the task into the frozen brief (skipped when brief.json exists)."""

    async def run(self, ctx: Ctx) -> Research:
        deps, state = ctx.deps, ctx.state
        bundle = Bundle.open(deps.bundle_dir)
        if store.has(deps.bundle_dir, store.BRIEF):
            state.brief = store.load_brief(deps.bundle_dir)
        else:
            deps.progress("Brief: compiling the task")
            source_text = {
                s.id: stored_source_path(deps.bundle_dir, s).read_text(encoding="utf-8")
                for s in _text_sources(state)
            }
            preset = genre_for(deps.genre_spec) if deps.genre_spec else None
            state.brief = await compile_brief(
                deps.task,
                genre=preset,
                sources=state.sources,
                source_text=source_text,
                model=deps.roles.drafter,
                log=deps.log,
            )
            store.save_brief(deps.bundle_dir, state.brief)
            bundle.set_title(state.brief.title)
        spec = deps.genre_spec or str(bundle.metadata.get("genre") or state.brief.genre)
        state.genre = genre_for(spec)
        if bundle.metadata.get("genre") != spec:
            bundle.set_metadata(genre=spec)
        require_provenance(state.genre, provenance=deps.provenance)
        return Research()


@dataclass
class Research(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Run research once, in the genre's mode, and add its works as sources.

    Skipped unless the bundle was started with ``--research``. The research
    result is saved whole (``evidence/research.json``), so a resumed run reuses
    it; each work with a finding becomes a source whose text is the passages
    the findings quote (see ``research.py``).
    """

    async def run(self, ctx: Ctx) -> Evidence:
        deps, state = ctx.deps, ctx.state
        if not deps.research_requested:
            return Evidence()
        _brief, genre = _need(state)
        if store.has(deps.bundle_dir, store.RESEARCH):
            result = store.load_research(deps.bundle_dir)
        else:
            if deps.research is None:
                raise ResearchSetupError(
                    "this folder was started with research and the research did "
                    "not finish; give the research settings again (research= in "
                    "Python; on the command line, --searxng-url or --browser)"
                )
            result = await run_research(
                deps.task,
                genre=genre,
                setup=deps.research,
                model=deps.roles.drafter,
                database=deps.bundle_dir / RESEARCH_DB,
                progress=deps.progress,
            )
            store.save_research(deps.bundle_dir, result)
            deps.log.call(
                node="Research",
                role="drafter",
                model=deps.roles.drafter,
                prompt="deep_research",
                input_text=deps.task,
                output_text=result.run_id,
                input_tokens=result.stats.input_tokens,
                output_tokens=result.stats.output_tokens,
            )
            deps.log.event(
                node="Research",
                event="research",
                run_id=result.run_id,
                mode=result.mode,
                works=len(result.works),
                findings=len(result.findings),
                stop_reason=result.stop_reason,
                degraded=len(result.degraded),
            )
        state.research = result
        for note in degraded_notes(result):
            _note(state, note)
        if not any(s.kind == "research" and s.work_id for s in state.sources):
            added = research_sources(
                result,
                bundle_dir=deps.bundle_dir,
                first_number=len(state.sources) + 1,
            )
            state.sources = [*state.sources, *added]
            store.save_sources(deps.bundle_dir, state.sources)
            deps.progress(f"Research: {len(added)} source(s) with findings")
        return Evidence()


@dataclass
class Evidence(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Extract quote-checked facts, one source at a time (skipped when saved)."""

    async def run(self, ctx: Ctx) -> Plan:
        deps, state = ctx.deps, ctx.state
        brief, genre = _need(state)
        if store.has(deps.bundle_dir, store.FACTS):
            state.facts = store.load_facts(deps.bundle_dir)
            state.cut_sources = [
                _source_label(s) for s in state.sources if _was_cut(deps, s)
            ]
        else:
            facts: list[Fact] = []
            for source in state.sources:
                deps.progress(f"Evidence: reading {source.title}")
                text = stored_source_path(deps.bundle_dir, source).read_text(
                    encoding="utf-8"
                )
                if is_tabular(source.path):
                    table = table_facts(
                        source, text, first_number=len(facts) + 1, log=deps.log
                    )
                    for note in table.notes:
                        _note(state, note)
                    facts += table.facts
                    if table.cut:
                        state.cut_sources.append(_source_label(source))
                    continue
                if source.kind == "research" and source.work_id:
                    assert state.research is not None  # Research saved the sources
                    found, dropped = research_facts(
                        state.research,
                        source,
                        text,
                        first_number=len(facts) + 1,
                    )
                    for note in dropped:
                        deps.log.event(
                            node="evidence", event="finding_dropped", note=note
                        )
                    facts += found
                    continue
                found, cut = await extract_facts(
                    source,
                    text,
                    brief=brief,
                    first_number=len(facts) + 1,
                    model=deps.roles.drafter,
                    log=deps.log,
                )
                facts += found
                if cut:
                    state.cut_sources.append(_source_label(source))
            state.facts = facts
            store.save_facts(deps.bundle_dir, facts)
        if not state.facts and genre.cites:
            _note(
                state,
                "No source facts were available, so a statement of a result or of "
                "background has no fact to rest on.",
            )
        return Plan()


@dataclass
class Plan(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Make the outline and lay out empty sections (skipped when saved)."""

    async def run(self, ctx: Ctx) -> Draft:
        deps, state = ctx.deps, ctx.state
        brief, genre = _need(state)
        if store.has(deps.bundle_dir, store.OUTLINE):
            state.outline = store.load_outline(deps.bundle_dir)
        else:
            deps.progress("Plan: outlining")
            state.outline = await make_outline(
                brief,
                genre,
                state.facts,
                tabular_sources=_tabular(state),
                model=deps.roles.drafter,
                log=deps.log,
            )
            store.save_outline(deps.bundle_dir, state.outline)
        sync_sections(Bundle.open(deps.bundle_dir), state.outline)
        return Draft()


async def _draft_planned(ctx: Ctx) -> int:
    """Draft every section still ``planned``, in order. Returns how many."""
    deps, state = ctx.deps, ctx.state
    brief, genre = _need(state)
    outline = state.outline
    assert outline is not None
    bundle = Bundle.open(deps.bundle_dir)
    done = 0
    for section in bundle.sections():
        if section.status != "planned":
            continue
        deps.progress(f"Draft: {section.title}")
        summaries = [
            f"{s.title}: {first_sentences(s.body)}"
            for s in bundle.sections()
            if s.order < section.order and s.status != "planned"
        ]
        plan = plan_for(outline, title=section.title)
        body = await draft_section(
            plan,
            brief=brief,
            genre=genre,
            outline=outline,
            facts=state.facts,
            previous_summaries=summaries,
            model=deps.roles.drafter,
            log=deps.log,
        )
        bundle.write_section(
            section.id,
            body=body,
            expected_revision=section.revision,
            status="drafted",
        )
        done += 1
        if plan.figure is not None:
            problem = add_figure(
                bundle, section.id, figure=plan.figure, sources=state.sources
            )
            if problem is not None:
                _note(state, problem)
                deps.log.event(node="Draft", event="figure_failed", problem=problem)
    return done


@dataclass
class Draft(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Draft sections one by one (only the ones still planned: resume skips the rest)."""

    async def run(self, ctx: Ctx) -> Improve | Finish:
        await _draft_planned(ctx)
        sections = Bundle.open(ctx.deps.bundle_dir).sections()
        if not any(s.body.strip() for s in sections):
            ctx.state.stop_reason = "unresolvable"
            _note(ctx.state, "No section could be drafted.")
            return Finish()
        return Improve()


@dataclass
class Improve(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Run the revise loop over the whole document (skipped when ``improve.json`` exists)."""

    async def run(self, ctx: Ctx) -> Finish:
        deps, state = ctx.deps, ctx.state
        brief, genre = _need(state)
        if store.has(deps.bundle_dir, store.IMPROVEMENT):
            state.improvement = store.load_improvement(deps.bundle_dir)
        else:
            deps.progress("Improve: reviewing and revising the whole document")
            state.improvement = await improve(
                Bundle.open(deps.bundle_dir),
                brief=brief,
                genre=genre,
                outline=state.outline,
                facts=state.facts,
                sources=state.sources,
                roles=deps.roles,
                max_rounds=deps.max_rounds,
                log=deps.log,
                progress=deps.progress,
            )
            store.save_improvement(deps.bundle_dir, state.improvement)
        state.stop_reason = state.improvement.stop_reason
        deps.log.event(
            node="Improve",
            event="decision",
            stop_reason=state.stop_reason,
            failing=failing_names(state.improvement.checks),
        )
        return Finish()


@dataclass
class Finish(BaseNode[ComposeState, ComposeDeps, ComposeResult]):
    """Render the outputs, write the report, build the result."""

    async def run(self, ctx: Ctx) -> End[ComposeResult]:
        deps, state = ctx.deps, ctx.state
        brief, genre = _need(state)
        stop = state.stop_reason
        assert stop is not None  # every edge into Finish sets it
        bundle = Bundle.open(deps.bundle_dir)
        outputs: list[Path] = []
        if stop != "unresolvable":
            deps.progress("Finish: rendering")
            outputs = render_outputs(
                bundle,
                brief=brief,
                genre=genre,
                facts=state.facts,
                sources=state.sources,
                model=deps.roles.drafter,
                formats=deps.formats,
                provenance=deps.provenance,
            )
        improvement = state.improvement
        last = improvement.checks if improvement is not None else []
        for_authors = ForAuthors(
            to_fill=to_fill_items(last),
            open_findings=(
                [*improvement.open_findings, *improvement.left_for_authors]
                if improvement is not None
                else []
            ),
            partly_read=_partly_read(state),
        )
        failing = failing_names(last)
        rounds = improvement.rounds if improvement is not None else []
        deps.log.event(
            node="Finish", event="stop", stop_reason=stop, failing_checks=failing
        )
        write_report(
            deps.bundle_dir,
            title=brief.title,
            stop_reason=stop,
            improvement=improvement,
            failing_checks=failing,
            for_authors=for_authors,
            open_questions=state.open_questions,
            roles=deps.roles,
            usage=deps.log.usage(),
            calls=call_counts(deps.log),
            outputs=outputs,
        )
        return End(
            ComposeResult(
                folder=deps.bundle_dir,
                outputs=outputs,
                goal_met=stop in ("goal_met", "rounds_done"),
                stop_reason=stop,
                rounds=rounds,
                failing_checks=failing,
                open_questions=state.open_questions,
                for_authors=for_authors,
                brief=brief,
                usage=deps.log.usage(),
            )
        )


_builder = GraphBuilder[ComposeState, ComposeDeps, Ingest, ComposeResult](
    state_type=ComposeState,
    deps_type=ComposeDeps,
    input_type=Ingest,
    output_type=ComposeResult,
)
_builder.add(
    _builder.edge_from(_builder.start_node).to(Ingest),
    _builder.node(Ingest),
    _builder.node(CompileBrief),
    _builder.node(Research),
    _builder.node(Evidence),
    _builder.node(Plan),
    _builder.node(Draft),
    _builder.node(Improve),
    _builder.node(Finish),
)
graph = _builder.build()


async def run_graph(deps: ComposeDeps) -> ComposeResult:
    """Run (or resume) the pipeline over ``deps.bundle_dir``."""
    state = ComposeState()
    return await graph.run(state=state, deps=deps, inputs=Ingest())
