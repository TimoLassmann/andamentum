"""CLI for whetstone — ``andamentum-whetstone``.

Review your own draft and write the review as markdown, HTML or tracked
changes in Word. Subcommands:

    andamentum-whetstone [review] INPUT --model M -o OUT [...]
        Whole-document review (the default; the word ``review`` is optional
        when the first argument is a file).

    andamentum-whetstone revise INPUT (--until TEXT | --until-clean KIND)
            --model M -o OUT [...]
        Review, rewrite the whole document and review again until a
        condition holds.

    andamentum-whetstone panel INPUT --model M -o OUT --i-am-the-author [...]
        Multi-expert simulated peer review.

    andamentum-whetstone checklist INPUT --model M -o OUT [...]
        Quota-driven defect extraction against a probe bank, summarised
        by a deterministic coverage table. Same outputs as review.

    andamentum-whetstone reviewers [--document-type TYPE]
        List the named reviewers. No model, no input.

    andamentum-whetstone verify-provenance INPUT.docx [--json]
        Read-only: report which whetstone AI-provenance markers a .docx
        contains.

The reference check is the separate command ``andamentum-references``; the
readability and style check is ``andamentum-proofread``. ``review`` runs the
reference check as one of its default steps (``--no-references`` skips it).

Exit codes:
    0 — success (``revise``: the condition held, or ``--until-clean structure``
        made its rounds)
    1 — ran, negative result: ``revise`` stopped before its condition held
        (its output is still written); ``verify-provenance`` found no
        marker
    2 — usage error: a wrong or missing argument, or a refusal (for example
        the confidentiality check)
    3 — the input could not be read (missing file, unreachable URL,
        unsupported format)
    4 — the run failed (model or network error, crash)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, Sequence

from andamentum.core.secrets import load_secrets
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:
    from andamentum.core.decisions import DecisionModel
    from andamentum.deep_research import NoveltyResearch

    from .sources import Source

_LOGGER_NAME = "andamentum.whetstone"

# Exit codes (docs/interface.md).
_EXIT_NEGATIVE = 1
_EXIT_USAGE = 2
_EXIT_INPUT = 3
_EXIT_FAILED = 4


_HELP_DESCRIPTION = """\
Sharpen YOUR OWN DRAFT with structured review.

Whetstone is NOT a peer-review tool. Do not run it on manuscripts,
grants, or any other documents shared with you in confidence (as a
journal reviewer, grant panel member, examiner, or editor). Most
publishers and funders currently prohibit sharing such documents
with AI tools, including cloud LLMs. See RESPONSIBLE_USE.md.

Which one do I want? (the first word; `review` is the default when the
first argument is a file):

  review      "help me improve this draft" — the default, and most of
              what you need in one run: findings as comments, rewrites
              as tracked changes, the reference check, and a list of
              what the draft claims as new (with --check-novelty).
              --no-editor and --no-references turn parts off;
              --offline keeps the run off the network; --depth sets how
              hard it looks; --source adds the files the draft was
              written from, so numbers and claims are checked against
              them.
  revise      "revise it until this holds" — review, rewrite the whole
              document and review again until a condition holds: one
              you state (--until) or a fixed check coming back clean
              (--until-clean). A rewrite is kept only if it adds no
              number, interval or placeholder the sources do not give,
              keeps its length, and a judge prefers it.
  checklist   "run the standard check" — fixed probe bank, one call per
              probe, same shape every run, deterministic coverage table.
              Pre-submission, draft-vs-draft, CI. The output centres on that
              table; findings hang off it rather than off synthesised prose.
              --source adds the files the draft was written from.
  panel       simulated multi-expert peer review of your own draft
  reviewers   list the named reviewers you can pass to --reviewer

One further command, not a review:

  verify-provenance  read-only: report AI-provenance markers in a .docx

INPUT is a path or URL to a document. Supported: .pdf, .docx, .html,
.md, .txt; URLs auto-detect article vs index page. OUTPUT: pass
-o/--out FILE one or more times; the format is taken from the extension
(.md / .html / .docx). Nothing is written anywhere else.

Whetstone reviews the text of the document it annotates. A .docx INPUT
is read directly; anything else is harvested to markdown and written out
as a clean baseline .docx FIRST, and the review then reads that file.
Either way a quote's offsets are already an address in the output.

For the reference check on its own use `andamentum-references`; for the
readability and style check use `andamentum-proofread`.
"""


_HELP_EXAMPLES = """\
EXAMPLES

    # The default run: review, rewrites as tracked changes, and the
    # reference check with its Crossref lookup — one Word file, one report
    andamentum-whetstone draft.docx --model anthropic:claude-haiku-4-5 \\
        -o draft.reviewed.docx

    # Turn parts off: comments only, and no network call besides the model
    andamentum-whetstone draft.docx --model anthropic:claude-haiku-4-5 \\
        --no-editor --offline -o draft.reviewed.docx

    # Several output formats in one pass
    andamentum-whetstone paper.pdf --model anthropic:claude-haiku-4-5 \\
        -o review.md -o review.html -o paper.reviewed.docx

    # A second round over the first round's output. No round flag: the input
    # file carries round one's changes, and the review reads them as accepted.
    # Give it its own name or Word shows both rounds as one reviewer.
    andamentum-whetstone draft.reviewed.docx --model anthropic:claude-haiku-4-5 \\
        --patch-author "Second pass (AI)" --allow-author-override \\
        -o draft.reviewed2.docx

    # Review against your own brief: journal guidelines, or what you want
    # looked at, in plain words (one model call turns it into criteria)
    andamentum-whetstone draft.md --model anthropic:claude-haiku-4-5 \\
        --brief @author-guidelines.md -o review.md

    # A named reviewer: its own criteria, probes and stance
    andamentum-whetstone draft.md --model anthropic:claude-haiku-4-5 \\
        --reviewer methods -o review.md

    # Revise until a condition in your words holds (or stop honestly): the
    # condition is one more criterion of every round's review
    andamentum-whetstone revise draft.docx --model anthropic:claude-haiku-4-5 \\
        --reviewer reader --until "the flow is correct" \\
        -o draft.revised.docx

    # Revise against the table the draft was written from, until the review
    # raises no major or moderate problem
    andamentum-whetstone revise draft.md --model anthropic:claude-haiku-4-5 \\
        --until-clean structure --source results.csv -o draft.revised.md

    # Which reviewers exist, and which suit this kind of document
    andamentum-whetstone reviewers --document-type academic

    # Multi-expert panel review (different shape — N expert reviews + synthesis)
    andamentum-whetstone panel draft.md --model anthropic:claude-haiku-4-5 \\
        --n-experts 4 --i-am-the-author -o panel-review.md

    # Checklist: one quota-driven probe per defect class + coverage table
    andamentum-whetstone checklist draft.md --model anthropic:claude-haiku-4-5 \\
        -o checklist.md

    # The same, with the table the draft was written from
    andamentum-whetstone checklist draft.md --model anthropic:claude-haiku-4-5 \\
        --source results.csv -o checklist.md

    # Checklist against the non-academic bank, straight into Word
    andamentum-whetstone checklist memo.docx --model anthropic:claude-haiku-4-5 \\
        --document-type external_communication -o memo.reviewed.docx

    # Read-only: report AI-provenance markers in a .docx
    andamentum-whetstone verify-provenance suspicious.docx
    andamentum-whetstone verify-provenance suspicious.docx --json

EXIT CODES
    0  success
    1  ran, negative result: revise stopped before its condition held (output
       still written); verify-provenance found no marker
    2  usage error: a wrong or missing argument, or a refusal
    3  the input could not be read (missing file, unreachable URL, unsupported format)
    4  the run failed (model or network error, crash)
"""

_REVISE_EPILOG = """\
EXAMPLES

    # A condition in your own words, as one more criterion of every round
    andamentum-whetstone revise draft.docx --model anthropic:claude-haiku-4-5 \\
        --until "the introduction motivates the study" -o draft.revised.docx

    # Until the review raises no major or moderate problem, against the table
    # the draft was written from; Markdown and Word at once
    andamentum-whetstone revise draft.md --model anthropic:claude-haiku-4-5 \\
        --until-clean structure --source results.csv \\
        -o draft.revised.md -o draft.revised.docx

    # Until every named figure matches its caption and the text
    andamentum-whetstone revise draft.docx --model anthropic:claude-haiku-4-5 \\
        --until-clean figures --figure "Figure 1=fig1.png" \\
        --figure-model ollama:inkling-2-mini -o draft.revised.docx

OUTPUT
    -o FILE.md      the revised text; .html the same, typeset; .docx the input
                    with every change as a tracked change (a new heading, a
                    table that changes shape and a changed heading level cannot
                    be carried into a Word file; the run lists them as not done)

EXIT CODES
    0  the condition held, or --until-clean structure made its rounds
    1  stopped before it held (a revision the gate did not keep, the round
       cap of another check, or a check that cannot be made); the output is
       the last kept text
    2  usage error: a wrong or missing argument, or a refusal
    3  the input, a --source or a --figure file could not be read
    4  the run failed (model or network error, crash)
"""



_REVIEW_EPILOG = """\
EXAMPLES

    # Review: findings as comments, rewrites as tracked changes, and the
    # reference check, in one Word file
    andamentum-whetstone review draft.docx --model anthropic:claude-haiku-4-5 \\
        -o draft.reviewed.docx

    # Comments only, no network call besides the model, Markdown and Word
    andamentum-whetstone review draft.docx --model anthropic:claude-haiku-4-5 \\
        --no-editor --offline -o review.md -o draft.reviewed.docx

    # A named reviewer, against your own guidelines
    andamentum-whetstone review draft.md --model anthropic:claude-haiku-4-5 \\
        --reviewer methods --brief @guidelines.md -o review.md

    # Check the draft against the table it was written from, looking harder
    andamentum-whetstone review draft.md --model anthropic:claude-haiku-4-5 \\
        --source results.csv --depth deep -o review.md
"""

_CHECKLIST_EPILOG = """\
EXAMPLES

    # The standard check, with its coverage table
    andamentum-whetstone checklist draft.md --model anthropic:claude-haiku-4-5 \\
        -o checklist.md

    # Against the results table the draft was written from
    andamentum-whetstone checklist draft.md --model anthropic:claude-haiku-4-5 \\
        --source results.csv -o checklist.md

    # The non-academic probe bank, straight into Word
    andamentum-whetstone checklist memo.docx --model anthropic:claude-haiku-4-5 \\
        --document-type external_communication -o memo.reviewed.docx
"""

_PANEL_EPILOG = """\
EXAMPLES

    # Four simulated experts and a synthesis of their reviews
    andamentum-whetstone panel draft.md --model anthropic:claude-haiku-4-5 \\
        --i-am-the-author -o panel-review.md

    # Three experts from disciplines you name
    andamentum-whetstone panel draft.md --model anthropic:claude-haiku-4-5 \\
        --n-experts 3 --panel-disciplines "ecology,statistics" \\
        --i-am-the-author -o panel-review.md
"""

_REVIEWERS_EPILOG = """\
EXAMPLES

    andamentum-whetstone reviewers
    andamentum-whetstone reviewers --document-type academic --json
"""

_PROVENANCE_EPILOG = """\
EXAMPLES

    andamentum-whetstone verify-provenance draft.reviewed.docx
    andamentum-whetstone verify-provenance draft.reviewed.docx --json
"""

_SUPPORTED_OUT_EXTENSIONS = {".md", ".html", ".docx"}

_UNTIL_CLEAN_CHOICES: tuple[str, ...] = ("structure", "citations", "figures")

# The values of ``review.Depth``, written out here so that ``--help`` loads no
# model library; a test holds the two lists equal.
_DEPTH_CHOICES: tuple[str, ...] = ("quick", "standard", "deep")

_COMMANDS: tuple[str, ...] = (
    "review",
    "revise",
    "panel",
    "checklist",
    "reviewers",
    "verify-provenance",
)

# One list of document types, read by every parser that takes one. Two lists
# would let a typo pass the second parser and print a fit column against a
# type the first one refuses.
_DOCUMENT_TYPE_CHOICES: tuple[str, ...] = (
    "auto",
    "academic",
    "external_communication",
    "essay",
    "tutorial",
    "creative",
    "general",
)

def _group(parser: argparse.ArgumentParser, title: str) -> argparse._ArgumentGroup:
    """The help group called *title* on *parser*, made on first use, so a flag
    added by a shared helper lands beside the command's own flags."""
    for existing in parser._action_groups:
        if existing.title == title:
            return existing
    return parser.add_argument_group(title)


def _add_author_flags(parser: argparse.ArgumentParser) -> None:
    """The tracked-change author flags, shared by every command that writes a
    .docx. A second review round over the first round's output is just another
    run with another name here — the input file already carries round one's
    changes, so there is no round number to pass and no sequential mode."""
    editing = _group(parser, "editing")
    editing.add_argument(
        "--patch-author",
        default=None,
        metavar="NAME",
        help="Track-changes author attribution. Default: 'andamentum-"
        "whetstone (AI)'. Overriding requires --allow-author-override. "
        "Give a second review round a different name to tell the two "
        "apart in Word's reviewing pane; the same name twice is valid "
        "but indistinguishable there.",
    )
    editing.add_argument(
        "--allow-author-override",
        action="store_true",
        help="Explicitly authorise a non-default --patch-author value. "
        "Misrepresenting AI-generated edits as a human reviewer's may "
        "constitute research misconduct.",
    )


def _add_run_flags(parser: argparse.ArgumentParser) -> None:
    """Input, model, outputs and watermark: what review, revise, panel and
    checklist all take."""
    # Created in reading order; a group that stays empty is not printed.
    io = _group(parser, "input and output")
    model_group = _group(parser, "model")
    for title in ("when to stop", "what to check", "editing"):
        _group(parser, title)
    _add_author_flags(parser)
    io.add_argument("input", help="Path or URL to the document.")
    io.add_argument(
        "-o",
        "--out",
        action="append",
        type=Path,
        required=True,
        metavar="FILE",
        help="Output file. Repeat for several formats. "
        "Format taken from the extension (.md / .html / .docx).",
    )
    model_group.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="Language model to use, for example anthropic:claude-haiku-4-5 or "
        "ollama:inkling-2-mini.",
    )
    io.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print phase-by-phase progress to stderr.",
    )
    visible_wm = io.add_mutually_exclusive_group()
    visible_wm.add_argument(
        "--visible-watermark",
        dest="visible_watermark",
        action="store_true",
        default=True,
        help="Include a visible 'AI-generated review content' banner "
        "in the review report (default).",
    )
    visible_wm.add_argument(
        "--no-visible-watermark",
        dest="visible_watermark",
        action="store_false",
        # The HTML renderer writes no provenance meta tag — it never has, and
        # the help text used to say it did. What it does write, banner or not,
        # is the AI-content disclaimer callout.
        help="Suppress the visible banner. Invisible provenance metadata "
        "(docx core properties and customXml) is written regardless, and the "
        "HTML report keeps a short disclaimer callout.",
    )


def _add_typed_flags(
    parser: argparse.ArgumentParser, *, one_reviewer: bool = False
) -> None:
    """What review, revise and checklist share: the same six document types
    route to a criterion set in one mode and to a probe bank in the other, and
    one reviewer selects a criterion set in one and a probe bank in the other.
    Deliberately ONE definition of each flag — a differently-named twin would
    make the same question look like two questions.

    *one_reviewer* is for the commands that take a single reviewer (revise
    and checklist); review takes a list."""
    from .pipeline.reviewers import DEFAULT_PROFILE_NAME

    model_group = _group(parser, "model")
    checks = _group(parser, "what to check")
    checks.add_argument(
        "--document-type",
        choices=_DOCUMENT_TYPE_CHOICES,
        default="auto",
        help=(
            "Document type. In review mode it routes to one of six criterion "
            "sets; in checklist mode to the matching probe bank. 'auto' "
            "(default) runs a one-shot classifier using --model; an explicit "
            "value skips the classifier."
        ),
    )
    model_group.add_argument(
        "--decision-model",
        default=None,
        metavar="NAME",
        help=(
            "A local Ollama decision model (for example nimble:9b) that "
            "answers the document-type question under --document-type auto "
            "instead of the --model classifier, and the citation candidates "
            "the reference check's rules leave open instead of --model. "
            "Off by default."
        ),
    )
    if one_reviewer:
        reviewer_help = (
            "Who reads the draft: one reviewer name. Leave it out for "
            f"'{DEFAULT_PROFILE_NAME}', the ordinary review: the criteria that "
            "suit this kind of document. Run `andamentum-whetstone reviewers` "
            "to see them all."
        )
        reviewer_metavar = "NAME"
    else:
        reviewer_help = (
            "Who reads the draft. One name, or several separated by commas to "
            "run them in that order — each reviewer comments on the same "
            "unchanged text, a run with more than one ends with a summary "
            "reconciling them, and a single editor pass then rewrites against "
            "every reviewer's findings at once (unless --no-editor). Leave it "
            "out for "
            f"'{DEFAULT_PROFILE_NAME}', the ordinary review: the criteria that "
            "suit this kind of document. Put "
            f"'{DEFAULT_PROFILE_NAME}' in the list to have that "
            "review as well as a specialist. Run "
            "`andamentum-whetstone reviewers` to see them all."
        )
        reviewer_metavar = "NAME[,NAME...]"
    checks.add_argument(
        "--reviewer",
        # NOT argparse choices: the value may be a comma-separated list, which
        # choices cannot express. Validated by _parse_reviewers, which reports
        # the unknown name and the full list rather than argparse's one-liner.
        default=DEFAULT_PROFILE_NAME,
        metavar=reviewer_metavar,
        help=reviewer_help,
    )
    checks.add_argument(
        "--confirm-own-draft",
        action="store_true",
        help=(
            "Bypass the confidentiality-marker tripwire (which refuses "
            "to run on text containing 'Manuscript ID:', 'Reviewer "
            "Instructions', 'Editorial Office', etc.). Pass this only "
            "when the matched marker is a false positive in your own draft."
        ),
    )


def _add_depth_and_source_flags(parser: argparse.ArgumentParser) -> None:
    """``--depth``, ``--thinking`` and ``--source``: review and revise."""
    checks = _group(parser, "what to check")
    checks.add_argument(
        "--depth",
        choices=_DEPTH_CHOICES,
        default="standard",
        help="How hard the review looks. 'quick': one call for all criteria. "
        "'standard' (default): one call per criterion, each reading the whole "
        "draft and every --source. 'deep': also gap rounds (until one finds "
        "nothing new) and one call per finding that checks it against the text.",
    )
    checks.add_argument(
        "--thinking",
        choices=("none", "low", "medium", "high"),
        default=None,
        help="The thinking level asked of the model in the review calls and, "
        "with revise, in the rewrite and the judge calls. Default: none asked, "
        "so the model's own default applies. Only Ollama and OpenAI models read "
        "it; 'none' makes a local model several times faster.",
    )
    _add_source_flag(
        parser,
        help="A file or web address the draft was written from: a results table, "
        "notes, a brief. Repeat for several. Every call reads all of them, and a "
        "finding may quote one; a finding about a source appears in the report "
        "with the source's name. With revise the rewrite and the judge read them "
        "too, and a rewrite that adds a number, interval or placeholder they do "
        "not give is not kept. An unreadable one exits 3; a web address is "
        "refused with --offline.",
    )


def _add_source_flag(parser: argparse.ArgumentParser, *, help: str) -> None:
    """``--source``: review, revise and checklist."""
    _group(parser, "what to check").add_argument(
        "--source",
        action="append",
        default=[],
        metavar="FILE_OR_URL",
        help=help,
    )


def _add_brief_flag(parser: argparse.ArgumentParser) -> None:
    """``--brief``: what the review should look for, in the user's words."""
    _group(parser, "what to check").add_argument(
        "--brief",
        default="",
        metavar="TEXT",
        help="What to review against, in plain words: journal or funder "
        "guidelines, or the questions you want asked. @FILE reads it from a "
        "file. One model call turns the text into review criteria, which "
        "replace the reviewer's and the document type's own.",
    )


def _add_references_flags(
    parser: argparse.ArgumentParser, *, references_help: str
) -> None:
    """``--references/--no-references`` and ``--offline``: review and revise."""
    checks = _group(parser, "what to check")
    checks.add_argument(
        "--references",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=references_help,
    )
    checks.add_argument(
        "--offline",
        action="store_true",
        help="Make no network call besides the model: the reference check "
        "runs on the text alone, without the Crossref lookup. A web address "
        "as the input is refused; save the page as a file first.",
    )


def build_parser() -> argparse.ArgumentParser:
    """The argparse tree: one subparser per command, each with only the flags
    that apply to it."""
    from andamentum import __version__

    parser = argparse.ArgumentParser(
        prog="andamentum-whetstone",
        description=_HELP_DESCRIPTION,
        epilog=_HELP_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def add(name: str, summary: str, **kwargs: Any) -> argparse.ArgumentParser:
        return commands.add_parser(
            name,
            help=summary,
            description=summary,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            **kwargs,
        )

    # ── review ─────────────────────────────────────────────────────────
    review = add(
        "review",
        "Review a draft: findings as comments, rewrites as tracked changes, "
        "the reference check (the default command).",
        epilog=_REVIEW_EPILOG,
    )
    review.set_defaults(mode="review")
    _add_run_flags(review)
    _add_typed_flags(review)
    _add_depth_and_source_flags(review)
    _add_brief_flag(review)
    checks = _group(review, "what to check")
    editing = _group(review, "editing")
    editing.add_argument(
        "--editor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Concrete rewrites, as tracked changes in the .docx. On by "
        "default; --no-editor gives comments only. Adds one LLM call per "
        "section. With a list of reviewers the rewrites come from one editor "
        "pass AFTER the last reviewer, over all of their findings — not from "
        "each reviewer in turn.",
    )
    _add_references_flags(
        review,
        references_help="Check the citations against the reference list, in "
        "any citation style, before the review — so the editor answers the "
        "problems too. On by default; --no-references skips it. The same "
        "check as `andamentum-references`.",
    )
    checks.add_argument(
        "--check-novelty",
        action="store_true",
        help="List what the draft claims as new and VERIFY those claims against "
        "the literature, by searching the scholarly sources (OpenAlex, Europe "
        "PMC, arXiv) and judging what they report with the review model; a "
        "claim the search cannot settle is reported as not assessed, never "
        "guessed. This sends those sentences to a search engine, so it is off "
        "by default: an unpublished manuscript should not reach a third party "
        "without you deciding it should. Adds one extraction call, then one "
        "search and one judge call per claim, over at most 8 claims. With a "
        "list of reviewers this runs once, with the first reviewer — never once "
        "per reviewer. Refused with --offline.",
    )

    # ── revise ─────────────────────────────────────────────────────────
    revise = add(
        "revise",
        "Revise a draft until a condition holds: review, rewrite the whole "
        "document, keep the rewrite if it passes the gate, and review again, "
        "until the condition holds, a rewrite is not kept, or 4 revisions are "
        "made.",
        epilog=_REVISE_EPILOG,
    )
    revise.set_defaults(mode="revise")
    _add_run_flags(revise)
    stop = _group(revise, "when to stop")
    until = stop.add_mutually_exclusive_group(required=True)
    until.add_argument(
        "--until",
        default=None,
        metavar="TEXT",
        help="A condition in your own words, for example \"the flow is "
        "correct\". It becomes one more criterion of every round's review, "
        "and holds when that criterion raises no major or moderate finding.",
    )
    until.add_argument(
        "--until-clean",
        choices=_UNTIL_CLEAN_CHOICES,
        default=None,
        help="Stop when a fixed check comes back clean. 'structure': the "
        "review (see --reviewer, --brief) raises no major or moderate "
        'finding; for "the flow is correct", pair it with --reviewer '
        "reader. It makes at most 4 rounds and stops early when the review is "
        "clean; the rounds ending is a normal end (exit 0), with the findings "
        "left open listed. 'citations': the reference check (the same one as "
        "`andamentum-references`, no Crossref lookup) finds no problem — "
        "every citation points to an entry and every entry is cited; its "
        "problems go to the rewrite each round. Never whether a citation "
        "says what the sentence claims. 'figures': each --figure image "
        "matches its caption and the sentences that mention it.",
    )
    stop.add_argument(
        "--figure",
        action="append",
        default=None,
        metavar="LABEL=FILE",
        help="A figure to check with --until-clean figures, e.g. "
        "'Figure 1=fig1.png'. LABEL is matched against \"Figure N\" / "
        '"Fig. N" mentions in the text, not required to be the literal '
        "caption. Repeat for more than one figure. Whetstone does not find "
        "embedded images on its own — name each figure you want checked.",
    )
    stop.add_argument(
        "--figure-model",
        default=None,
        metavar="MODEL",
        help="A multimodal model for --until-clean figures (for example "
        "ollama:inkling-2-mini). No default; required with --until-clean figures.",
    )
    _add_typed_flags(revise, one_reviewer=True)
    _add_depth_and_source_flags(revise)
    _add_brief_flag(revise)
    _add_references_flags(
        revise,
        references_help="Check the citations of the revised draft against the "
        "reference list, once, after the last round, and print the problems. "
        "On by default; --no-references skips it. With "
        "--until-clean citations the check already runs every round.",
    )

    # ── checklist ──────────────────────────────────────────────────────
    #
    # Checklist mode has one flag of its own, --source. Otherwise it is
    # configured by --document-type (which bank) and --model, both shared with
    # review, and it writes the same -o formats. There is no --depth: one call
    # per probe is the cost the mode promises. That is not an oversight: the
    # mode's whole proposition is that the machinery is fixed and only the probe
    # bank varies, so a knob here would be a knob that makes two runs less
    # comparable. A caller who wants a different bank passes ``probes=[...]``
    # to ``run_checklist`` in Python rather than assembling one from flags.
    checklist = add(
        "checklist",
        "Run the standard check: a fixed probe bank and a deterministic "
        "coverage table.",
        epilog=_CHECKLIST_EPILOG,
    )
    checklist.set_defaults(mode="checklist")
    _add_run_flags(checklist)
    _add_typed_flags(checklist)
    _add_source_flag(
        checklist,
        help="A file or web address the draft was written from: a results table, "
        "notes, a brief. Repeat for several. Every probe call reads all of them, "
        "and a finding may quote one; a finding about a source appears in the "
        "report with the source's name. An unreadable one exits 3.",
    )

    # ── panel ──────────────────────────────────────────────────────────
    panel = add(
        "panel",
        "Simulated multi-expert peer review of your own draft.",
        epilog=_PANEL_EPILOG,
    )
    panel.set_defaults(mode="panel")
    _add_run_flags(panel)
    panel.add_argument(
        "--n-experts",
        type=int,
        default=4,
        metavar="N",
        help="Number of fictional expert reviewers to generate. Default: 4.",
    )
    panel.add_argument(
        "--panel-disciplines",
        default="",
        metavar="LIST",
        help="Comma-separated explicit discipline list. When supplied, "
        "skips the keyword-extraction LLM call.",
    )
    panel.add_argument(
        "--i-am-the-author",
        action="store_true",
        help="Required. Affirms that INPUT is your own draft, not a "
        "manuscript shared with you confidentially.",
    )

    # ── reviewers ──────────────────────────────────────────────────────
    reviewers = add(
        "reviewers",
        "List the named reviewers, and which suit a document type. Needs no "
        "input and no model.",
        epilog=_REVIEWERS_EPILOG,
    )
    reviewers.set_defaults(mode="reviewers")
    reviewers.add_argument(
        "--document-type",
        choices=_DOCUMENT_TYPE_CHOICES,
        default="auto",
        help="Show which reviewers suit this document type.",
    )
    reviewers.add_argument(
        "--json",
        action="store_true",
        help="Print the reviewers as JSON: name, default flag, description and, "
        "with --document-type, whether each suits it.",
    )

    # ── verify-provenance ──────────────────────────────────────────────
    provenance = add(
        "verify-provenance",
        "Report which whetstone AI-provenance markers a .docx contains. "
        "Read-only: never modifies the file. Exit 0 if a marker is present, "
        "1 if none, 3 if the file cannot be read.",
        epilog=_PROVENANCE_EPILOG,
    )
    provenance.set_defaults(mode="verify-provenance")
    provenance.add_argument("input", type=Path, help="Path to a .docx file.")
    provenance.add_argument(
        "--json",
        action="store_true",
        help="Print the markers as JSON.",
    )

    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Validation that argparse can't express directly.

    Raises ``SystemExit(2)`` with a friendly message on any violation.
    """
    if args.command in ("reviewers", "verify-provenance"):
        return

    _validate_author_args(args)
    if args.mode == "panel":
        if not args.i_am_the_author:
            _die(
                _EXIT_USAGE,
                "panel requires --i-am-the-author. Panel-mode output "
                "is shaped exactly like a journal peer-review report (3-5 "
                "fictional reviewer biosketches + Accept/Reject recommendation). "
                "Affirm that the document being reviewed is your own draft, not "
                "a manuscript shared with you confidentially. Pass "
                "--i-am-the-author.",
            )
        if args.n_experts < 1:
            _die(_EXIT_USAGE, "--n-experts must be at least 1.")
    else:
        # Parsed here rather than at run time: an unknown reviewer should cost
        # you nothing, and by run time the document has been loaded and, for a
        # URL, fetched. The parsed list is kept so the run does not parse it
        # twice.
        args.reviewers = _parse_reviewers(args.reviewer)
        args.final_editor = _split_off_the_final_editor(args)
        _validate_decision_args(args)
    if args.mode == "checklist":
        _reject_the_line_editor_under_checklist(args)
        if len(args.reviewers) > 1:
            _die(
                _EXIT_USAGE,
                "checklist mode takes one reviewer, not a list. Its output is "
                "a coverage table whose rows come from one probe bank, and two "
                "banks in one run would produce two tables that cannot be "
                "compared with each other or with the last run — which is the "
                "property checklist exists for. Run it once per reviewer, or "
                "use review mode, which stacks them.",
            )
    if args.mode in ("review", "revise"):
        _validate_offline_args(args)
    if args.mode == "review":
        _reject_a_review_that_would_review_nothing(args)
    if args.mode == "revise":
        _validate_revise_args(args)
    for out in args.out:
        ext = out.suffix.lower()
        if ext not in _SUPPORTED_OUT_EXTENSIONS:
            _die(
                _EXIT_USAGE,
                f"Unsupported output extension {ext!r} for {out}. "
                f"Supported: {', '.join(sorted(_SUPPORTED_OUT_EXTENSIONS))}",
            )


def _validate_decision_args(args: argparse.Namespace) -> None:
    """Refuse a decision-model flag that would be ignored, naming it.

    The decision model answers only the document-type question, which only
    review, revise and checklist ask, and only under ``--document-type auto``.
    """
    if args.decision_model is None:
        return
    if args.document_type != "auto":
        _die(
            _EXIT_USAGE,
            "--decision-model answers the document-type question, which "
            f"--document-type {args.document_type} already settles. Drop one.",
        )


def _validate_offline_args(args: argparse.Namespace) -> None:
    """Refuse what --offline rules out: fetching a web address as the input,
    and --check-novelty, which is a literature search.

    ``--offline`` means no network call besides the model, so a URL input is
    refused rather than fetched. A ``file://`` address reads a local file and
    is allowed.
    """
    if not args.offline:
        return
    if args.input.startswith(("http://", "https://")):
        _die(
            _EXIT_USAGE,
            f"--offline rules out fetching {args.input}; save it as a file first",
        )
    for source in getattr(args, "source", []):
        if source.startswith(("http://", "https://")):
            _die(
                _EXIT_USAGE,
                f"--offline rules out fetching the source {source}; save it as "
                "a file first",
            )
    if getattr(args, "check_novelty", False):
        _die(
            _EXIT_USAGE,
            "--check-novelty searches the scholarly sources, which --offline "
            "rules out. Drop one of them.",
        )


def _default_reviewer_name() -> str:
    """The name of the reviewer that runs when none is asked for.

    Read from the profile registry rather than written here: the checks below
    detect "was this passed" by comparing against the default, which is sound
    only while there is one definition of it.
    """
    from .pipeline.reviewers import DEFAULT_PROFILE_NAME

    return DEFAULT_PROFILE_NAME


def _parse_figures(values: list[str]) -> list[tuple[str, Path]]:
    """``--figure LABEL=PATH`` (repeatable) into ``(label, path)`` pairs.

    Refused here, not left to crash later opening the file: a typo in a
    figure path should cost nothing (exit 3, the input could not be read),
    not run three rounds first.
    """
    parsed: list[tuple[str, Path]] = []
    for value in values:
        label, sep, raw_path = value.partition("=")
        if not sep or not label.strip() or not raw_path.strip():
            _die(
                _EXIT_USAGE,
                f"--figure {value!r} is not LABEL=FILE. Example: "
                "--figure 'Figure 1=fig1.png'.",
            )
        path = Path(raw_path.strip())
        if not path.exists():
            _die(_EXIT_INPUT, f"--figure {value!r}: no such file {raw_path.strip()!r}.")
        parsed.append((label.strip(), path))
    return parsed


def _validate_revise_args(args: argparse.Namespace) -> None:
    """Refuse an unworkable revise run before anything is loaded.

    Called once ``args.reviewers`` exists (see ``_validate_args``).
    """
    if len(args.reviewers) > 1:
        _die(
            _EXIT_USAGE,
            "revise takes one reviewer, not a list: the loop reviews with "
            "the same reviewer every round, and reconciling several "
            "reviewers' findings every round is not what this loop does. "
            "Drop --reviewer to use the default, or name one reviewer.",
        )
    if args.until_clean == "citations" and not args.references:
        _die(
            _EXIT_USAGE,
            "--until-clean citations runs the reference check every round; "
            "drop --no-references",
        )
    if args.until is not None and not args.until.strip():
        _die(_EXIT_USAGE, "--until needs a condition, for example --until 'the flow is correct'.")
    if args.until_clean == "figures":
        if not args.figure:
            _die(
                _EXIT_USAGE,
                "--until-clean figures needs at least one --figure "
                "(e.g. --figure 'Figure 1=fig1.png').",
            )
        if not args.figure_model:
            _die(
                _EXIT_USAGE,
                "--until-clean figures needs --figure-model (a multimodal "
                "model, e.g. ollama:inkling-2-mini).",
            )
        args.figures = _parse_figures(args.figure)
        return
    if args.figure:
        _die(
            _EXIT_USAGE,
            "--figure only applies to --until-clean figures. Drop the flag, "
            "or use --until-clean figures.",
        )
    if args.figure_model:
        _die(
            _EXIT_USAGE,
            "--figure-model only applies to --until-clean figures. Drop the "
            "flag, or use --until-clean figures.",
        )


def _reject_the_line_editor_under_checklist(args: argparse.Namespace) -> None:
    """The one reviewer checklist mode cannot run.

    The line editor selects no probes — it is a prose pass, and its whole
    output is tracked changes the editor produces in review mode. Running it here would produce a coverage table with no rows, which
    reads like a document that passed every check rather than like a run that
    checked nothing.
    """
    from .pipeline.reviewers import PROFILES

    for name in getattr(args, "reviewers", None) or [args.reviewer]:
        profile = PROFILES[name]
        if profile.probes == ():
            _die(
                _EXIT_USAGE,
                f"the {profile.identity.lower()} runs no checks; use review "
                "mode, where the editor runs by default.",
            )


def _split_off_the_final_editor(args: argparse.Namespace) -> bool:
    """Whether this run ends with ONE editor pass over every reviewer's findings.

    A list of reviewers does not edit round by round. Each reviewer reads the
    draft and raises findings; when the last has finished, the line editor
    runs once over the unchanged text with all of them in front of it (see
    :func:`~.pipeline.editor.edit_findings`). Per-round editing gave every reviewer
    a style quota over the same abstract, and each re-edited the last one's
    insertions — five colours of tracked changes and no paper underneath.

    It runs by default, and ``--no-editor`` turns it off. Naming the line
    editor in the list (``--reviewer claims,methods,editor``) asks for the
    same pass, so it is refused beside ``--no-editor``. The line editor named
    in a list is taken OUT of the rounds here —
    as a round it would run no criterion and produce nothing, and its one job
    is the final pass. ``args.reviewers``
    is left holding the rounds only.

    A single reviewer keeps its in-graph editor: there is one set of findings
    and the pass already sees all of it.
    """
    from .pipeline.reviewers import EDITOR_PROFILE

    names: list[str] = args.reviewers
    if len(names) == 1 or args.mode != "review":
        # Checklist refuses a list and the line editor on its own terms, and
        # those refusals read the list as typed.
        return False
    if EDITOR_PROFILE.name in names:
        if not args.editor:
            _die(
                _EXIT_USAGE,
                "--no-editor contradicts 'editor' in the --reviewer list, which "
                "asks for the editor pass. Drop one of them.",
            )
        args.reviewers = [n for n in names if n != EDITOR_PROFILE.name]
        return True
    return bool(args.editor)


def _reject_a_review_that_would_review_nothing(args: argparse.Namespace) -> None:
    """A review with no criteria and no editor makes no judgement at all.

    The mirror of :func:`_reject_the_line_editor_under_checklist`, and refused
    for the same reason: a reviewer that selects no criteria has nothing for
    the reviewer to run, so with ``--no-editor`` the run makes no model call
    and produces a report with no findings and no edits — which reads like a draft that passed rather
    than like a run that examined nothing.

    Stated as "does this run examine anything" rather than as the name of a
    profile, so a later prose-only reviewer is covered without an edit here.
    ``--brief`` overrides a profile's criteria, so it makes the run a real
    review again.
    """
    from .pipeline.reviewers import PROFILES

    names = getattr(args, "reviewers", None) or [args.reviewer]
    # A list is a real review as long as ONE of its reviewers examines
    # something: `default,editor` is a review followed by a prose pass, which
    # is a sensible thing to ask for.
    if any(PROFILES[n].criteria != () for n in names):
        return
    if args.brief or args.editor:
        return
    if getattr(args, "final_editor", False):
        return
    named = ", ".join(PROFILES[n].identity.lower() for n in names)
    _die(
        _EXIT_USAGE,
        f"the {named} runs no review criteria, so with --no-editor this run "
        "would examine nothing and report nothing. Drop --no-editor to get "
        "the tracked changes it exists for, name a reviewer that runs checks, "
        "or pass a --brief of your own.",
    )


def _outputs(args: argparse.Namespace) -> list[Path]:
    """The files the run writes."""
    out = args.out
    return list(out) if isinstance(out, list) else [out]


def _validate_author_args(args: argparse.Namespace) -> None:
    """The author flags pair up the same way on every path that writes a .docx.

    Review mode takes ``--patch-author`` too, because a second reviewer needs a
    second name: round two opens round one's output, reads it as Word will show
    it with the changes accepted, and writes its own tracked changes beside
    them. One name for both rounds is legal and produces a valid document — it
    just cannot be told apart in Word's reviewing pane.

    Which is exactly why the misconduct rail stays on both paths: a second name
    is more tempting to make a human one, not less.
    """
    if args.patch_author is not None and not args.allow_author_override:
        _die(
            _EXIT_USAGE,
            "--patch-author overrides the AI-attribution default — "
            "pass --allow-author-override to confirm you intend this. "
            "Attributing AI-generated edits to a human name may "
            "constitute research misconduct under most institutional codes.",
        )
    if args.allow_author_override and args.patch_author is None:
        _die(_EXIT_USAGE, "--allow-author-override requires --patch-author NAME.")
    if args.patch_author is not None and not any(
        out.suffix.lower() == ".docx" for out in _outputs(args)
    ):
        # An author is a property of tracked changes, and only .docx carries
        # them. Accepting the flag and writing nowhere it applies would report
        # success on a run that ignored what was asked for.
        _die(
            _EXIT_USAGE,
            "--patch-author names the author of tracked changes, so it needs "
            "a .docx output. Add -o FILE.docx, or drop the flag.",
        )


def _resolve_author(args: argparse.Namespace) -> str:
    """The tracked-change author, and the warning that overriding it earns.

    A named reviewer signs its own changes — "Methods reviewer
    (andamentum-whetstone, AI)" — which is what lets two reviewers' rounds be
    told apart in Word's reviewing pane. The composition itself lives in
    ``reviewers.author_for``, which the pipeline calls too, so the report
    header and the tracked changes cannot name different authors. A profile
    supplies only the identity half and can never drop the machine-authorship
    marker; the one path that writes an unmarked name is ``--patch-author``,
    still gated behind ``--allow-author-override``.
    """
    from .pipeline.reviewers import EDITOR_PROFILE, PROFILES, author_for

    # The LAST reviewer in the list signs the tracked changes and any comment
    # without a reviewer of its own. In a list, each reviewer's comments are
    # signed by that reviewer (see comment_authors in _review_and_write), and a
    # list whose final entry is the line editor is signed by the line editor.
    names = getattr(args, "reviewers", None) or _parse_reviewers(
        getattr(args, "reviewer", _default_reviewer_name())
    )
    # When a list ends in the single editor pass, the line editor is the one
    # whose changes the final render writes, so it signs them.
    signing = (
        EDITOR_PROFILE if getattr(args, "final_editor", False) else PROFILES[names[-1]]
    )
    default_author = author_for(profile=signing)
    if args.patch_author is None:
        return default_author
    print(
        f"WARNING: attributing AI-generated changes to '{args.patch_author}' "
        f"instead of the default '{default_author}'. Misrepresenting "
        f"AI work as human authorship may constitute research misconduct.",
        file=sys.stderr,
    )
    return args.patch_author


_RECOMMENDED_SEQUENCE = """\
Recommended sequence for a manuscript:

  General first; it is free. Then claims, methods and adversary — the three
  that change what goes out. Fix. Then reader, before anything leaves the
  group. Editor last: in a list it is one pass over every reviewer's
  findings after the last has read, so the prose it edits no longer moves.
  Anything two reviewers raise independently goes to the top of the list."""


def _print_reviewer_listing(*, document_type: str = "auto", as_json: bool = False) -> None:
    """Print every reviewer, one line each, and how to sequence them.

    The fit column appears only when the document type was actually stated.
    Under ``--document-type auto`` the type is decided by a classifier during
    the run, and printing a fit marker against a type nobody has determined
    yet would be an answer to a question that has not been asked.
    """
    from .pipeline.reviewers import DEFAULT_PROFILE_NAME, PROFILES, fits

    known_type = document_type != "auto"
    if as_json:
        import json

        listing = []
        for name, profile in PROFILES.items():
            entry: dict[str, object] = {
                "name": name,
                "default": name == DEFAULT_PROFILE_NAME,
                "description": profile.description,
            }
            if known_type:
                entry["suits_document_type"] = fits(
                    profile=profile, document_type=document_type
                )
            listing.append(entry)
        print(json.dumps(listing, indent=2))
        return
    labels = {
        name: name + (" (default)" if name == DEFAULT_PROFILE_NAME else "")
        for name in PROFILES
    }
    width = max(len(label) for label in labels.values())
    print("Reviewers — pass one to --reviewer NAME:\n")
    if known_type:
        print(f"  {'reviewer':<{width}}  suits {document_type}?  what it does")
    for name, profile in PROFILES.items():
        fit = ""
        if known_type:
            suits = (
                "yes" if fits(profile=profile, document_type=document_type) else "no"
            )
            # Width of the "suits <type>?" heading above, so the column of
            # answers lines up under the question it answers.
            fit = f"  {suits:<{len(document_type) + 7}}"
        print(f"  {labels[name]:<{width}}{fit}  {profile.description}")
    print()
    if known_type:
        print(
            "A reviewer that does not suit this document type still runs when "
            "you ask for it.\nIt warns once in the terminal, and the same line "
            "goes into the report.\n"
        )
    else:
        print(
            "Pass --document-type TYPE as well to see which reviewers suit "
            "that kind of document.\n"
        )
    print(_RECOMMENDED_SEQUENCE)


def _die(code: int, message: str) -> NoReturn:
    """Print to stderr and exit with the given code."""
    print(f"error: {message}", file=sys.stderr)
    sys.exit(code)


def _resolve_brief(value: str) -> str:
    """Resolve a --brief value, expanding ``@path`` to the file's contents.

    A leading ``@`` selects file mode; everything else is the brief itself.
    An unreadable file exits 3.
    """
    if value.startswith("@"):
        path = Path(value[1:])
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            _die(_EXIT_INPUT, f"could not read brief file {path}: {exc}")
    return value


async def _check_references(
    args: argparse.Namespace,
    console: Console,
    document: Any,
    *,
    decision_model: DecisionModel | None = None,
) -> Any:
    """The reference check of the default review, as a ``ReviewResult``.

    The run's model settles only what the text leaves open; the lookup sends
    the entries to Crossref unless ``--offline``. The confidentiality
    tripwire runs inside, before anything leaves the machine.
    """
    from .references_check import check_open_document

    lookup = not args.offline
    console.print(
        "[dim]reference check"
        + (" with the Crossref lookup" if lookup else ", offline")
        + "[/dim]"
    )
    return await check_open_document(
        document,
        model=args.model,
        lookup=lookup,
        confirm_own_draft=args.confirm_own_draft,
        decision_model=decision_model,
    )


def _with_references(result: Any, references: Any) -> Any:
    """*result* with the reference check's problems and summary added."""
    return result.model_copy(
        update={
            "findings": [*result.findings, *references.findings],
            "reference_summary": references.summary,
        }
    )


def _sign_references(comment_authors: dict[str, str] | None) -> dict[str, str]:
    """Who signs the reference checker's comments: the checker, whoever signs
    the rest."""
    from .references_check import REFERENCE_CHECKER, REFERENCE_CHECKER_AUTHOR

    return {**(comment_authors or {}), REFERENCE_CHECKER: REFERENCE_CHECKER_AUTHOR}


def _next_steps(args: argparse.Namespace, result: Any) -> list[str]:
    """What to run next, when ``revise`` could help — with the command.

    Two cases, each only when it applies: major or moderate findings from the
    review, and citation problems an edit can fix (a Crossref "not found" is
    not one). The command repeats the choices that decide what the loop
    reviews — reviewer, brief, document type, decision model — and the
    choices that decide what it may do — --confirm-own-draft, --offline,
    --no-references — and writes to a new file, so running it does not
    overwrite this run's output.
    """
    from andamentum.references import LOOKUP_KINDS

    from .references_check import REFERENCE_CHECKER

    review_open = [
        f
        for f in result.findings
        if f.perspective != REFERENCE_CHECKER and f.severity in ("major", "moderate")
    ]
    citations_open = [
        f
        for f in result.findings
        if f.perspective == REFERENCE_CHECKER
        and f.category.removeprefix("references:") not in LOOKUP_KINDS
    ]
    if not review_open and not citations_open:
        return []

    parts = [
        "andamentum-whetstone",
        "revise",
        shlex.quote(args.input),
        "--model",
        shlex.quote(args.model),
    ]
    names = getattr(args, "reviewers", None) or [args.reviewer]
    if len(names) == 1 and names[0] != _default_reviewer_name():
        parts += ["--reviewer", names[0]]
    if args.brief:
        parts += ["--brief", shlex.quote(args.brief)]
    if args.document_type != "auto":
        parts += ["--document-type", args.document_type]
    # Only under auto: revise refuses --decision-model beside an explicit type.
    if getattr(args, "decision_model", None) and args.document_type == "auto":
        parts += ["--decision-model", shlex.quote(args.decision_model)]
    if args.confirm_own_draft:
        parts.append("--confirm-own-draft")
    for source in getattr(args, "source", []):
        parts += ["--source", shlex.quote(source)]
    if getattr(args, "depth", "standard") != "standard":
        parts += ["--depth", args.depth]
    if getattr(args, "thinking", None):
        parts += ["--thinking", args.thinking]
    if args.offline:
        parts.append("--offline")
    if not args.references:
        parts.append("--no-references")
    first = _outputs(args)[0]
    revised_out = shlex.quote(
        str(first.with_name(f"{first.stem}.revised{first.suffix}"))
    )
    base = " ".join(parts)

    steps: list[str] = []
    if review_open:
        n = len(review_open)
        steps.append(
            f"This review raised {n} major or moderate finding{'s' if n != 1 else ''}. "
            f"To let whetstone revise the draft and review it again until none "
            f"remain, run:\n\n"
            f"`{base} --until-clean structure -o {revised_out}`"
        )
    if citations_open:
        n = len(citations_open)
        steps.append(
            f"The reference check found {n} citation problem{'s' if n != 1 else ''} "
            f"that an edit can fix. To let whetstone correct {'them' if n != 1 else 'it'} and check "
            f"again until the citations and the list agree, run:\n\n"
            f"`{base} --until-clean citations -o {revised_out}`"
        )
    from .revise import RevisionSpec

    max_rounds = RevisionSpec.model_fields["max_rounds"].default
    steps.append(
        f"*Each round of the loop is a full review, a rewrite of the document "
        f"and a judge's comparison of the two texts, so it costs up to "
        f"{max_rounds + 1} times this run.*"
    )
    return steps


async def _edit_after_the_reviewers(
    combined: Any,
    *,
    document: Any,
    reconciliation: Any,
    model: str,
) -> tuple[list[Any], list[Any]]:
    """The single editor pass that ends a list of reviewers.

    *combined* is every round's result as one
    (:func:`~.pipeline.reconcile.combine_reviews`), so its findings carry the reviewer
    that raised each through ``perspective``, and a point several reviewers
    raised arrives as one finding — the editor answers it once. *document* is
    the document every round read — no round edits — so every finding's
    offsets address it, which is what lets one call rewrite against all of
    them.

    Criteria: the line editor profile's own list. Not the editor default of
    three — the final pass is the line editor's job, and ``claims,methods
    --editor`` should edit exactly as ``claims,methods,editor`` does.
    """
    from .pipeline.editor import edit_findings
    from .pipeline.reviewers import EDITOR_PROFILE
    from .schemas import DeclinedFinding

    criteria = list(EDITOR_PROFILE.editor_criteria or ())
    disagreements = (
        [d.about for d in reconciliation.disagreements]
        if reconciliation is not None
        else []
    )
    edits, declined = await edit_findings(
        document.sections,
        list(combined.findings),
        model=model,
        criteria=criteria,
        brief=EDITOR_PROFILE.brief,
        disagreements=disagreements,
    )
    declined_findings = [
        DeclinedFinding(
            criterion=d.criterion,
            issue=d.issue,
            why=d.why,
            section_id=d.section_id,
            finding_id=d.finding_id,
        )
        for d in declined
    ]
    return edits, declined_findings


def _parse_reviewers(value: str) -> list[str]:
    """``--reviewer`` into a list of profile names, in the order given.

    Order is significant and the list is a SEQUENCE, not a set: it is the
    order the reviews run and their findings are listed in, and when two
    reviewers raise the same point with the same severity, the merged finding
    keeps the earlier reviewer's wording. Duplicates are
    rejected rather than silently collapsed — asking for the same reviewer
    twice is a typo every time, and running it twice would cost a full review.

    Validated here rather than by argparse ``choices``, which cannot express a
    comma-separated list, and which reports an unknown value in a form that
    does not say what the alternatives mean.
    """
    from .pipeline.reviewers import PROFILES

    names = [chunk.strip() for chunk in value.split(",") if chunk.strip()]
    if not names:
        _die(_EXIT_USAGE, "--reviewer needs at least one name. Run `andamentum-whetstone reviewers`.")
    unknown = [n for n in names if n not in PROFILES]
    if unknown:
        _die(
            _EXIT_USAGE,
            f"unknown reviewer(s): {', '.join(unknown)}. "
            f"Available: {', '.join(PROFILES)}. "
            f"Run `andamentum-whetstone reviewers` for what each one asks.",
        )
    seen: set[str] = set()
    repeated = [n for n in names if n in seen or seen.add(n)]  # type: ignore[func-returns-value]
    if repeated:
        _die(
            _EXIT_USAGE,
            f"reviewer named more than once: {', '.join(sorted(set(repeated)))}. "
            f"Each reviewer runs a full review, so a repeat is a typo rather "
            f"than a request.",
        )
    return names


async def _run(args: argparse.Namespace, console: Console) -> int:
    """Resolve the input once, then review it and write every output.

    Returns the exit code: 0, or 1 when a ``revise`` run stopped before its
    condition held (``rounds_done`` under ``structure`` is a normal end) (its output is still written).
    """
    if args.verbose:
        _log_run_config(console, args)

    # ONE resolution of the input, before any mode runs and whatever the
    # requested outputs are. It yields the text to review together with the
    # .docx that text is the projection of, so the annotated file is provably
    # the file that was reviewed. The two harvests this replaces could
    # genuinely disagree: for an ambiguous HTML page harvest races two
    # extractors and keeps the better-scoring output.
    from .reviewed_document import open_source

    try:
        document = await open_source(args.input)
    except Exception as exc:
        _die(_EXIT_INPUT, f"could not load input {args.input!r}: {exc}")
    # One-line scope banner, shown once the arguments and the input have been
    # accepted (never before a usage or input error). It goes to stderr so it
    # doesn't pollute piped output.
    print(
        "Note: whetstone is for your own drafts. Not a peer-review tool. "
        "See RESPONSIBLE_USE.md.",
        file=sys.stderr,
    )
    for warning in document.warnings:
        console.print(f"[yellow]note:[/yellow] {warning}")

    # A non-.docx source left a generated baseline on disk, and it is this
    # function's to remove — including when the review crashes, which is when
    # the file is least likely to be noticed.
    sources = []
    if args.mode in ("review", "revise", "checklist"):
        try:
            sources = await _read_sources(args.source)
        except Exception as exc:
            document.cleanup()
            _die(_EXIT_INPUT, f"could not read source: {exc}")

    from andamentum.core.decisions import DecisionModel, DecisionModelUnavailable

    decision_model = None
    if getattr(args, "decision_model", None):
        try:
            decision_model = await DecisionModel.open(args.decision_model)
        except DecisionModelUnavailable as exc:
            document.cleanup()
            _die(_EXIT_USAGE, str(exc))
    try:
        return await _review_and_write(
            args, console, document, sources=sources, decision_model=decision_model
        )
    finally:
        document.cleanup()
        if decision_model is not None:
            await decision_model.aclose()


def _novelty_research(args: argparse.Namespace) -> NoveltyResearch | None:
    """The novelty-check setup for ``--check-novelty``, else None.

    Credentials for the scholarly sources come from the environment (loaded
    from .env in ``main``); they are never flags.
    """
    if not getattr(args, "check_novelty", False):
        return None
    from andamentum.deep_research import NoveltyResearch, SourceConfig

    return NoveltyResearch(
        sources=SourceConfig(
            mailto=os.environ.get("OPENALEX_EMAIL") or None,
            openalex_api_key=os.environ.get("OPENALEX_API_KEY") or None,
            semantic_scholar_api_key=os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or None,
        ),
    )


async def _read_sources(values: list[str]) -> list[Source]:
    """The ``--source`` files and web addresses, read through harvest.

    Each is named by the value as given. A failure names the source and stops
    the run before any model call.
    """
    from andamentum.harvest import extract

    from .sources import Source

    sources: list[Source] = []
    for value in values:
        try:
            text = await extract(value)
        except Exception as exc:
            raise ValueError(f"{value}: {exc}") from exc
        sources.append(Source(name=value, text=text))
    return sources


async def _review_and_write(
    args: argparse.Namespace,
    console: Console,
    document,
    *,
    sources: list[Source] | None = None,
    decision_model: DecisionModel | None = None,
) -> int:
    """Run the requested pipeline over *document* and write every output.

    *sources* are the ``--source`` texts of a review. *decision_model* is the
    opened ``--decision-model`` handle (the caller closes it), or None. Returns
    the exit code (see :func:`_run`).
    """
    novelty_research = _novelty_research(args)
    from .renderers import render_docx, render_html, render_markdown
    from .review import review_document
    from .pipeline.checklist import checklist_document
    from .pipeline.panel import run_panel
    from .pipeline.reviewers import PROFILES

    logger = logging.getLogger(_LOGGER_NAME)
    brief = getattr(args, "brief", "")
    brief_text = _resolve_brief(brief) if brief else ""

    # Set only by a multi-reviewer review run: who signs each reviewer's
    # comments in the .docx. None means every comment is signed by the one
    # author the render resolves, which is what every other path wants.
    comment_authors: dict[str, str] | None = None
    reconciliation: Any = None
    # Set only by a revise run; read after the write loop to decide the exit
    # code (1: the run wrote its output, but the condition was not met).
    revision: Any = None
    result: Any = None

    try:
        _t0 = time.perf_counter()
        if args.mode == "panel":
            # Panel mode runs its own graph (different shape — multi-
            # expert fan-out + synthesis); the review's criteria and
            # depth do not apply.
            panel_disciplines = tuple(
                d.strip() for d in args.panel_disciplines.split(",") if d.strip()
            )
            result = await run_panel(
                document.text,
                model=args.model,
                n_experts=args.n_experts,
                sections=document.sections,
                confidentiality_text=document.confidentiality_text,
                panel_disciplines=list(panel_disciplines) or None,
                # The panel subcommand already required --i-am-the-author
                # (gated above) — that affirmation is what disarms the
                # confidentiality tripwire, mirroring review's
                # --confirm-own-draft. Library callers of run_panel that
                # omit confirm_own_draft still get the marker scan.
                confirm_own_draft=True,
            )
        elif args.mode == "checklist":
            # Checklist mode runs one quota-driven probe per defect class and
            # builds a deterministic coverage table; the review's criteria
            # and depth do not apply. The confidentiality
            # tripwire does — --confirm-own-draft is threaded through exactly
            # as it is for review, and unlike panel there is no mandatory
            # authorship affirmation, because checklist output is a defect
            # table rather than a simulated peer-review report.
            result = await checklist_document(
                document,
                model=args.model,
                sources=sources or (),
                document_type=args.document_type,
                confirm_own_draft=args.confirm_own_draft,
                reviewer=PROFILES[
                    (getattr(args, "reviewers", None) or [args.reviewer])[0]
                ],
                patch_author=args.patch_author,
                decision_model=decision_model,
            )
        elif args.mode == "revise":
            # One reviewer (_validate_revise_args refuses a list). The loop
            # rewrites the whole document each round; what it returns is the
            # final text and the edits that turn the file into it.
            from .revise import FigureRef, RevisionSpec, revise_document

            revision = await revise_document(
                document,
                model=args.model,
                sources=sources or (),
                spec=RevisionSpec(
                    text=args.until or "",
                    check=args.until_clean or "judged",
                    figures=tuple(
                        FigureRef(label=label, path=path)
                        for label, path in getattr(args, "figures", [])
                    ),
                    figure_model=args.figure_model,
                ),
                depth=args.depth,
                thinking=getattr(args, "thinking", None),
                # _validate_args parses the name; derived again for a caller
                # that built the namespace itself (the tests do).
                reviewer=PROFILES[
                    (
                        getattr(args, "reviewers", None)
                        or _parse_reviewers(args.reviewer)
                    )[0]
                ],
                guidelines_text=brief_text or None,
                document_type=args.document_type,
                confirm_own_draft=args.confirm_own_draft,
                decision_model=decision_model,
                word_output=any(o.suffix.lower() == ".docx" for o in args.out),
                progress=(lambda line: console.print(f"[dim]{line}[/dim]"))
                if args.verbose
                else None,
            )
        else:
            # The review path. --brief is one model call that turns the
            # user's text into criteria (``guidelines_text``).
            guidelines_for_run = brief_text or None
            # One reviewer or several. Several run IN SEQUENCE over the
            # same, unchanged text: no round edits (the single editor pass
            # runs after the last one), so every round's offsets address
            # the one document all of them read. Nothing is written
            # between rounds. The findings are merged afterwards, so a
            # point several reviewers raised reaches the author once, and
            # one render writes the result. _validate parses the list and
            # stores it, so the unknown-name error costs nothing.
            # Derived again here for a caller that built the namespace
            # itself (the library tests do), rather than requiring every
            # such caller to know about a derived attribute.
            reviewer_names = getattr(args, "reviewers", None) or _parse_reviewers(
                args.reviewer
            )
            final_editor = bool(getattr(args, "final_editor", False))
            # The reference check runs FIRST, so its problems reach the
            # editor with the review's own: a single reviewer's in-graph
            # editor gets them as extra findings; a list gets them before
            # its one final editor pass, after the reconciliation (they
            # come from a deterministic check, not from a reviewer, and
            # have nothing to reconcile).
            references = (
                await _check_references(
                    args, console, document, decision_model=decision_model
                )
                if getattr(args, "references", False)
                else None
            )
            single = len(reviewer_names) == 1
            reviews: list[tuple[str, Any]] = []
            for index, reviewer_name in enumerate(reviewer_names):
                profile = PROFILES[reviewer_name]
                if len(reviewer_names) > 1:
                    console.print(
                        f"[dim]reviewer {index + 1} of {len(reviewer_names)}: "
                        f"{profile.identity}[/dim]"
                    )
                result = await review_document(
                    document,
                    model=args.model,
                    document_type=args.document_type,
                    confirm_own_draft=args.confirm_own_draft,
                    guidelines_text=guidelines_for_run,
                    # A list never edits round by round: the rounds raise
                    # findings on one unchanged text, and a single editor
                    # pass answers all of them afterwards (below).
                    # Editing per round put five reviewers' style passes
                    # over one abstract, each rewriting the last one's
                    # insertions.
                    editor=args.editor and not final_editor,
                    # Only the first reviewer lists the novelty claims and
                    # verifies them. The draft's assertions do not change
                    # because a second reviewer read it, so the later rounds
                    # neither pay the extraction call nor put another copy of
                    # the same list in the document.
                    check_novelty=args.check_novelty and index == 0,
                    novelty_research=novelty_research if index == 0 else None,
                    sources=sources or (),
                    depth=args.depth,
                    thinking=getattr(args, "thinking", None),
                    # The profile is resolved inside the pipeline, not
                    # here: the document type it resolves against is
                    # only known once the classifier has run, and
                    # classifying twice to learn it early would be an
                    # LLM call spent on a flag.
                    reviewer=profile,
                    patch_author=args.patch_author,
                    extra_findings=(
                        references.findings
                        if references is not None and single
                        else ()
                    ),
                    decision_model=decision_model,
                )
                reviews.append((profile.identity, result))
            result = reviews[-1][1]

            # Several reviewers means one place that reconciles them.
            # Not a flag: asking for several opinions and then being
            # handed the same point three times is the problem this
            # solves, not a preference. The reconciliation groups the
            # findings that make the same point, and combine_reviews
            # merges each group into one finding naming every reviewer
            # that raised it. A failed reconciliation merges nothing and
            # says so in the summary — every finding is still there.
            if len(reviews) > 1:
                from .pipeline.reconcile import combine_reviews, reconcile_reviewers
                from .pipeline.reviewers import author_for

                reconciliation = await reconcile_reviewers(
                    reviews, model=args.model
                )
                result, _groups = combine_reviews(
                    reviews, reconciliation=reconciliation
                )
                # Each reviewer signs its own comments, so Word's
                # reviewing pane still separates them; a merged comment
                # is signed by the reviewer whose finding it kept and
                # names the others in its text.
                comment_authors = {
                    PROFILES[name].identity: author_for(profile=PROFILES[name])
                    for name in reviewer_names
                }
            if references is not None:
                if single:
                    result = result.model_copy(
                        update={"reference_summary": references.summary}
                    )
                else:
                    result = _with_references(result, references)
                comment_authors = _sign_references(comment_authors)
            if final_editor:
                console.print(
                    "[dim]line editor: one pass over every reviewer's "
                    "findings[/dim]"
                )
                edits, declined = await _edit_after_the_reviewers(
                    result,
                    document=document,
                    reconciliation=reconciliation,
                    model=args.model,
                )
                update = {"edits": edits, "declined_findings": declined}
                result = result.model_copy(update=update)
                result.metrics.edits_count = len(edits)
            result.next_steps = _next_steps(args, result)
        if revision is None:
            result.metrics.wall_seconds = time.perf_counter() - _t0
    except Exception as exc:
        # Confidentiality tripwire — its own error class so we can give a
        # focused error code (1: configuration) instead of pipeline-crash (3).
        from ._confidentiality import ConfidentialityMarkerError

        if isinstance(exc, ConfidentialityMarkerError):
            _die(_EXIT_USAGE, str(exc))
        # Distinguish "couldn't load the input" from "review crashed"
        # so users know whether to fix their input or their config.
        msg = str(exc)
        if any(
            t in msg.lower() for t in ("fetch", "harvest", "no such file", "not found")
        ):
            _die(_EXIT_INPUT, f"could not load input {args.input!r}: {exc}")
        else:
            _die(_EXIT_FAILED, f"review pipeline failed: {exc}")

    if revision is not None:
        return await _write_revision(
            args, console, document, revision, decision_model=decision_model
        )

    _print_reviewer_configuration(console, result)

    written: list[Path] = []
    # Resolved once: it prints the override warning, and a run asking for two
    # .docx outputs should not warn twice.
    author = _resolve_author(args)
    # ── Write each requested output ──────────────────────────────
    for out in args.out:
        ext = out.suffix.lower()
        out.parent.mkdir(parents=True, exist_ok=True)
        model_id = args.model
        if ext == ".md":
            render_markdown(
                result,
                out,
                model=model_id,
                visible_watermark=args.visible_watermark,
            )
        elif ext == ".html":
            render_html(
                result,
                out,
                model=model_id,
                visible_watermark=args.visible_watermark,
            )
        elif ext == ".docx":
            report = render_docx(
                result,
                document=document,
                comment_authors=comment_authors,
                output_path=out,
                author=author,
                model=model_id,
                visible_watermark=args.visible_watermark,
            )
            _warn_on_dropped_annotations(console, report)
        written.append(out)
        logger.info("[output] wrote %s", out)

    _print_summary(console, result, written)

    # Disclosure reminder — always shown at end of run. AI assistance must
    # be disclosed in submitted artifacts per most journal / funder rules.
    from ._watermark import DISCLOSURE_REMINDER

    print(f"\nNote: {DISCLOSURE_REMINDER}", file=sys.stderr)

    return 0


def _log_run_config(console: Console, args: argparse.Namespace) -> None:
    """Render the input/options panel before the run starts."""
    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()
    table.add_row("input:", str(args.input))
    table.add_row("model:", args.model or "")
    if hasattr(args, "document_type"):
        table.add_row("document type:", args.document_type)
    # What the reviewer resolves TO is only known after the run (the document
    # type decides it), and is printed then — see _print_reviewer_configuration.
    # This is the name that was asked for.
    if hasattr(args, "reviewer"):
        table.add_row("reviewer:", args.reviewer)
    if args.mode == "panel":
        table.add_row("pipeline:", "panel (multi-expert simulated peer review)")
        table.add_row("n_experts:", str(args.n_experts))
        if args.panel_disciplines:
            table.add_row("disciplines:", args.panel_disciplines)
    elif args.mode == "checklist":
        table.add_row("pipeline:", "checklist (probe bank + coverage table)")
    else:
        if args.mode == "revise":
            table.add_row("pipeline:", "revise (review, rewrite, gate, repeat)")
            table.add_row(
                "until:",
                f'"{args.until}" (judged)'
                if args.until is not None
                else f"{args.until_clean} is clean",
            )
            from .revise import RevisionSpec

            table.add_row(
                "revision cap:", str(RevisionSpec.model_fields["max_rounds"].default)
            )
            table.add_row("depth:", args.depth)
        else:
            table.add_row("pipeline:", f"review ({args.depth})")
        if args.brief:
            brief_preview = (
                f"@{args.brief[1:]}"
                if args.brief.startswith("@")
                else f"<{len(args.brief)} chars inline>"
            )
            table.add_row("brief:", brief_preview)
        if args.mode == "review":
            table.add_row("editor:", "on" if args.editor else "off")
        table.add_row(
            "reference check:",
            ("on, offline" if args.offline else "on, with the Crossref lookup")
            if args.references
            else "off",
        )
        if args.mode == "review":
            table.add_row("novelty check:", "on" if args.check_novelty else "off")
    table.add_row("outputs:", ", ".join(str(o) for o in args.out))
    console.print(Panel(table, title="whetstone", border_style="cyan"))


def _print_reviewer_configuration(console: Console, result) -> None:
    """What the named reviewer was actually set to do, and where each value
    came from.

    Printed after the run because that is when it is known: the document type
    a profile resolves against is decided inside the pipeline. Nothing is
    printed for the default reviewer — it carries no header, and a run that
    named no reviewer has nothing to disclose that the report does not already
    say.
    """
    header = getattr(result, "reviewer_header", None)
    if header is None:
        return
    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()
    table.add_column(style="dim")
    table.add_row("reviewer:", header.identity, "")
    for line in header.configuration:
        table.add_row(f"{line.label}:", line.value, f"({line.source})")
    if header.fit_warning:
        table.add_row("fit:", f"warning: {header.fit_warning}", "")
    console.print(Panel(table, title="reviewer", border_style="cyan"))


def _print_summary(console: Console, result, written: list[Path]) -> None:
    """Render a Rich summary table after the run completes."""
    m = result.metrics
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()
    table.add_row("wall time:", f"{m.wall_seconds:.1f}s")
    table.add_row("LLM calls:", str(m.llm_calls))
    table.add_row("sections:", str(m.sections_processed))
    # Counted from the result, not from the metrics: the metrics are set
    # inside the review, before the reference check's problems join the
    # findings, and the count here must match the report.
    from .references_check import REFERENCE_CHECKER

    from_references = sum(
        1 for f in result.findings if f.perspective == REFERENCE_CHECKER
    )
    table.add_row(
        "findings:",
        str(len(result.findings))
        + (f" ({from_references} from the reference check)" if from_references else ""),
    )
    table.add_row("edits:", str(m.edits_count))
    table.add_row("author questions:", str(len(result.author_questions)))
    # Gap-loop rounds are stored on the metric field that counts
    # reflection rounds — the underlying mechanism is similar
    # ("re-examine until no new demands or cap hit").
    if m.reflection_rounds_used:
        table.add_row("gap-loop rounds:", str(m.reflection_rounds_used))
    table.add_row("outputs:", "\n".join(str(p) for p in written))
    console.print(Panel(table, title="review complete", border_style="green"))


async def _write_revision(
    args: argparse.Namespace,
    console: Console,
    document: Any,
    revision: Any,
    *,
    decision_model: DecisionModel | None,
) -> int:
    """Write the outputs of a revise run, say what happened, return the exit code.

    ``.md`` is the final text, ``.html`` the same typeset, ``.docx`` the input
    with the final text's changes as tracked changes. What the edits could not
    carry into a Word file is printed as not done.
    """
    import shutil

    from ._watermark import (
        DISCLOSURE_REMINDER,
        metadata_markdown_comment,
        stamp_docx_core_properties,
        write_provenance_customxml,
    )

    logger = logging.getLogger(_LOGGER_NAME)
    author = _resolve_author(args)
    written: list[Path] = []
    for out in args.out:
        ext = out.suffix.lower()
        out.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".md":
            out.write_text(
                f"{metadata_markdown_comment(model=args.model)}\n\n{revision.text}\n",
                encoding="utf-8",
            )
        elif ext == ".html":
            from andamentum.typeset import render as typeset_render

            out.write_text(typeset_render(revision.text), encoding="utf-8")
        elif ext == ".docx":
            if not revision.edits:
                shutil.copyfile(document.docx_path, out)
            else:
                from .revise.word_text import (
                    EditsNotApplied,
                    read_word_text,
                    write_tracked_changes,
                )

                try:
                    write_tracked_changes(
                        document.docx_path,
                        edits=revision.edits,
                        reviewed_text=read_word_text(document.docx_path).projection,
                        output_path=out,
                        author=author,
                    )
                except EditsNotApplied as exc:
                    _die(_EXIT_FAILED, f"the tracked changes could not be written: {exc}")
                stamp_docx_core_properties(out, model=args.model)
                write_provenance_customxml(out, model=args.model)
        written.append(out)
        logger.info("[output] wrote %s", out)

    references = None
    if args.references and args.until_clean != "citations":
        from .reviewed_document import ReviewedDocument

        final = ReviewedDocument.from_markdown(revision.text)
        try:
            references = await _check_references(
                args, console, final, decision_model=decision_model
            )
        finally:
            final.cleanup()
    _print_revision_outcome(console, revision, written, references=references)
    print(f"\nNote: {DISCLOSURE_REMINDER}", file=sys.stderr)
    return 0 if revision.finished else _EXIT_NEGATIVE


def _gate_line(record: Any) -> str:
    gate = record.gate
    if gate is None:
        return "no revision"
    counts = ", ".join(
        f"{name} {gate.counts_before[name]}->{gate.counts_after[name]}"
        for name in gate.counts_before
    )
    judged = (
        f"judge {gate.judge_winner}"
        + ("" if gate.order_consistent else " (orders disagree)")
        if gate.judge_winner
        else "judge not called"
    )
    return (
        f"{'kept' if gate.kept else 'not kept (' + gate.reason + ')'}: "
        f"{gate.words_before}->{gate.words_after} words, {counts}, {judged}"
    )


def _print_revision_outcome(
    console: Console,
    revision: Any,
    written: list[Path],
    *,
    references: Any = None,
) -> None:
    """What a revise run decided and why, what is still open, what was not done."""
    lines = [
        f"{revision.spec.text}",
        f"Stopped ({revision.stop}) after {len(revision.rounds)} review(s) and "
        f"{revision.revisions_kept} kept revision(s): {revision.reason}",
        "",
    ]
    for record in revision.rounds:
        lines.append(f"round {record.round}: {_gate_line(record)}")
    if revision.open_findings:
        lines += ["", f"Open findings ({len(revision.open_findings)}):"]
        lines += [f"  [{f.severity}] {f.title}" for f in revision.open_findings]
    if references is not None and references.findings:
        lines += ["", f"Reference problems ({len(references.findings)}):"]
        lines += [f"  {f.title}" for f in references.findings]
    if revision.left_for_authors:
        lines += ["", "Left for you (the sources do not support these):"]
        lines += [f"  {item}" for item in revision.left_for_authors]
    if revision.unhandled:
        lines += ["", "Not done (a Word file cannot carry these changes):"]
        lines += [f"  {item}" for item in revision.unhandled]
    if written:
        lines += ["", "Written: " + ", ".join(str(p) for p in written)]
    met = revision.finished
    from rich.text import Text

    console.print(
        Panel(
            Text("\n".join(lines)),  # Text, not markup: a finding's "[major]" is text
            title=(
                "rounds done"
                if revision.stop == "rounds_done"
                else "condition met" if met else "condition not met"
            ),
            border_style="green" if met else "yellow",
        )
    )


# ── Commands that are not a review ──────────────────────────────────────────


def _run_verify_provenance(args: argparse.Namespace) -> int:
    """Report which AI-provenance markers are present in a .docx file.

    Exit codes:
        0 — at least one provenance marker found
        1 — readable but no markers found
        3 — file unreadable / not a .docx zip
    """
    from ._watermark import read_provenance_markers

    markers = read_provenance_markers(args.input)
    customxml = markers.get("customxml_provenance")
    found_any = bool(
        markers.get("core_properties_marker")
        or markers.get("core_properties_author_marker")
        or customxml
    )

    if not markers.get("readable"):
        print(f"error: {args.input} is not a readable .docx file", file=sys.stderr)
        return _EXIT_INPUT

    if args.json:
        import json as _json

        print(_json.dumps(markers, indent=2, default=str))
    else:
        # Human-readable summary. Plain ASCII so it pipes cleanly.
        print(f"File: {args.input}")
        print("  Readable: yes")
        print(
            "  Core-properties keywords/comments marker: "
            f"{'present' if markers.get('core_properties_marker') else 'absent'}"
        )
        print(
            "  Core-properties author marker:           "
            f"{'present' if markers.get('core_properties_author_marker') else 'absent'}"
        )
        if isinstance(customxml, dict) and customxml:
            print("  customXml provenance part: present")
            for key in ("generator", "version", "model", "produced-at", "ai-generated"):
                if key in customxml:
                    print(f"    {key}: {customxml[key]}")
        else:
            print("  customXml provenance part: absent")
        print()
        print(
            "Verdict: "
            + (
                "whetstone provenance found"
                if found_any
                else "no whetstone provenance markers found"
            )
        )

    return 0 if found_any else _EXIT_NEGATIVE


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point — invoked by the ``andamentum-whetstone`` script.

    ``review`` is the default: when the first argument is not a command or a
    flag, it is taken to be the document to review.
    """
    # Secrets only (API keys), here in the CLI and never in the library.
    load_secrets()
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in _COMMANDS and not raw[0].startswith("-"):
        raw = ["review", *raw]

    try:
        args = build_parser().parse_args(raw)
        _validate_args(args)
        if args.command == "reviewers":
            _print_reviewer_listing(
                document_type=args.document_type, as_json=args.json
            )
            return 0
        if args.command == "verify-provenance":
            return _run_verify_provenance(args)

        console = Console(stderr=True)
        _configure_logging(console, args.verbose)
        return asyncio.run(_run(args, console))
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return _EXIT_FAILED
    except SystemExit as exc:
        # argparse (--help, --version, usage errors) and _die exit through
        # SystemExit; hand the code back so main() always returns an int.
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else _EXIT_USAGE


def _warn_on_dropped_annotations(console: Console, report) -> None:
    """Say what a .docx run did not write, and whether it was lost.

    The result used to be discarded, which made a partial write
    indistinguishable from a clean one: on a real manuscript, 7 findings
    produced 2 comments and the run reported success.

    Both remaining failures are decisions rather than misses — "the quote
    could not be found" is not a category any more. A comment is dropped when
    a rewrite is about to consume the text it anchors to; a rewrite is dropped
    when two of them want to change the same span. They are reported apart
    because only one of them loses anything: every finding is also listed in
    the prepended report, so an unplaced comment is a thinner margin and
    nothing more, while an edit exists only as its tracked change.
    """
    if report is None:
        return

    if report.moved_notes:
        console.print(
            f"[dim]note:[/dim] {len(report.moved_notes)} comment(s) cover "
            f"text a suggested rewrite revised, so they sit on the passage as "
            f"it now reads rather than as it was written."
        )

    if report.shadowed_notes:
        attempted = len(report.shadowed_notes) + report.applied_notes
        console.print(
            f"[yellow]note:[/yellow] {len(report.shadowed_notes)} of "
            f"{attempted} comment(s) were not placed — the rewrite covering "
            f"each one only removes text, so there is nothing left to point "
            f"at. Those findings are still listed in the review report at the "
            f"top of the document."
        )

    if report.conflicted_rewrites:
        console.print(
            f"[yellow]warning:[/yellow] {len(report.conflicted_rewrites)} "
            f"suggested edit(s) were NOT applied and appear nowhere in the "
            f".docx — each overlaps an edit already accepted over the same "
            f"span. A markdown or HTML output lists every proposed rewrite, "
            f"these included:"
        )
        for rewrite in report.conflicted_rewrites:
            console.print(f"  • {(rewrite.label or rewrite.new_text)[:70]}")


def _configure_logging(console: Console, verbose: bool) -> None:
    """Install a RichHandler on the whetstone logger.

    INFO when --verbose, WARNING otherwise so warnings/errors still surface
    even on quiet runs. We attach to our own namespace logger (not root)
    so we don't accidentally hijack pydantic-ai/httpx noise.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    # Avoid duplicate handlers if main() is called twice in one process.
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)
    handler = RichHandler(
        console=console,
        show_time=verbose,
        show_path=False,
        show_level=verbose,
        markup=False,
        rich_tracebacks=True,
    )
    handler.setLevel(logging.INFO if verbose else logging.WARNING)
    logger.addHandler(handler)
    logger.propagate = False


if __name__ == "__main__":  # pragma: no cover
    main()
