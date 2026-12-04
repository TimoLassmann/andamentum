"""``python -m andamentum.core.questions.bench {fetch,run,report}``."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from ...errors import CoreError
from .tasks import TASKS

EXIT_OK, EXIT_USAGE, EXIT_UNREADABLE, EXIT_FAILED = 0, 2, 3, 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m andamentum.core.questions.bench",
        description="Measure a closed question: is a lower step safe and better?",
        epilog=(
            "examples:\n"
            "  python -m andamentum.core.questions.bench fetch --task claim-supported -o data/questions/claim-supported/cases\n"
            "  python -m andamentum.core.questions.bench run --task claim-supported --cases data/questions/claim-supported/cases -o data/questions/claim-supported/run --model ollama:M --decision-model D\n"
            "  python -m andamentum.core.questions.bench report data/questions/claim-supported/run"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download the public source and sample cases")
    fetch.add_argument("--task", required=True, choices=sorted(TASKS))
    fetch.add_argument("-o", "--out", required=True, type=Path, metavar="DIR")
    fetch.add_argument("--cases", type=int, default=200, metavar="N")
    fetch.add_argument("--json", action="store_true")

    run = sub.add_parser("run", help="put every case to the decision model and the LLM")
    run.add_argument("--task", required=True, choices=sorted(TASKS))
    run.add_argument("--cases", required=True, type=Path, metavar="DIR")
    run.add_argument("-o", "--out", required=True, type=Path, metavar="DIR")
    run.add_argument("--model", required=True, help="the LLM, e.g. ollama:NAME")
    run.add_argument("--decision-model", default=None, metavar="D")
    run.add_argument("--limit", type=int, default=None, metavar="N")
    run.add_argument(
        "--repeat", action="store_true", help="ask the decision model twice"
    )
    run.add_argument("--json", action="store_true")

    report = sub.add_parser("report", help="the numbers, offline")
    report.add_argument("directory", type=Path, metavar="DIR")
    report.add_argument("--json", action="store_true")
    return parser


def _positive(parser_error, value: int | None, flag: str) -> None:
    if value is not None and value < 1:
        parser_error(f"{flag} must be at least 1")


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Run the CLI; ``transport`` exists for tests (the download or Ollama)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fetch":
        _positive(parser.error, args.cases, "--cases")
    if args.command == "run":
        _positive(parser.error, args.limit, "--limit")
        if args.repeat and not args.decision_model:
            parser.error("--repeat needs --decision-model")
    try:
        return _dispatch(args, transport)
    except CoreError as exc:
        from .run import CasesUnreadable

        print(f"error: {exc}", file=sys.stderr)
        return EXIT_UNREADABLE if isinstance(exc, CasesUnreadable) else EXIT_FAILED
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED


def _dispatch(
    args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None
) -> int:
    from .tasks import get_task

    if args.command == "fetch":
        from .fetch import fetch_task

        source = asyncio.run(
            fetch_task(
                get_task(args.task), out=args.out, cases=args.cases, transport=transport
            )
        )
        if args.json:
            print(json.dumps(source, indent=2))
        else:
            print(
                f"{source['sampled']} cases from {source['candidates']} candidates "
                f"written to {args.out}; labels {source['label_counts']}"
            )
        return EXIT_OK
    if args.command == "run":
        from .run import run_task

        summary = asyncio.run(
            run_task(
                get_task(args.task),
                cases_dir=args.cases,
                out=args.out,
                model=args.model,
                decision_model=args.decision_model,
                limit=args.limit,
                repeat=args.repeat,
                transport=transport,
            )
        )
        if args.json:
            print(json.dumps(dataclasses.asdict(summary), indent=2))
        else:
            print(
                f"{summary.answered} answered, {summary.skipped} already done, "
                f"of {summary.cases} cases: {summary.records}"
            )
        return EXIT_OK
    from .report import build_report, format_report

    report = build_report(args.directory)
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return EXIT_OK
