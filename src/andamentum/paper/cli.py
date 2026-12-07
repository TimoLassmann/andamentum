"""``andamentum-paper``: a project folder in, a paper in a folder out.

Exit codes: 0 the run finished, 2 usage error (also an ``--out`` that is not
empty), 3 the project, its brief or a file could not be read, 4 the run failed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

EXIT_OK, EXIT_USAGE, EXIT_INPUT, EXIT_FAILED = 0, 2, 3, 4

EXIT_EPILOG = (
    "exit codes: 0 finished; 2 usage error; 3 an input could not be read; "
    "4 the run failed"
)


def _version() -> str:
    from andamentum import __version__

    return f"andamentum-paper {__version__}"


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="andamentum-paper",
        description="Write a paper from a project folder: brief.md (a description "
        "of the work), an optional sources/ folder of notes and an optional "
        "results/ folder of tables. One model writes the whole paper, then "
        "reviews and revises it, and keeps a revision only when a comparison "
        "finds it better. Every version, review and comparison is kept in the "
        "folder. Nothing is searched or sent.",
        epilog="examples:\n"
        "  andamentum-paper apollo-study -o apollo-paper --model ollama:gemma4:31b\n"
        "  andamentum-paper apollo-study -o apollo-paper --model ollama:gemma4:31b --review whetstone\n"
        f"{EXIT_EPILOG}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=_version())
    parser.add_argument(
        "project", type=Path, help="the project folder; brief.md in it is required"
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help="the new folder to write into (must not exist or be empty)",
    )
    parser.add_argument(
        "--model", required=True, help="model id; it does every job of the run"
    )
    parser.add_argument(
        "--review",
        choices=("single", "whetstone"),
        default="single",
        help="the review of each round: single (one call that also reads the "
        "project data; default) or whetstone (the whetstone review of the paper "
        "alone, about 32 calls)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the result as JSON instead of text"
    )
    return parser


async def _run(args: argparse.Namespace) -> int:
    from .api import write_paper

    result = await write_paper(
        args.project,
        out=args.out,
        model=args.model,
        review=args.review,
        progress=_progress,
    )
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        for line in result.summary_lines():
            print(line)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    out: Path = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print(
            f"error: {out} already exists and is not an empty folder", file=sys.stderr
        )
        return EXIT_USAGE

    from andamentum.core.secrets import load_secrets

    from .project import ProjectError

    load_secrets()  # credentials only (API keys); configuration comes from flags
    try:
        return asyncio.run(_run(args))
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except Exception as exc:  # a crash is reported with its traceback, exit 4
        traceback.print_exc()
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
