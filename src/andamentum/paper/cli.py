"""``andamentum-paper``: a project folder in, a paper in a folder out.

Exit codes are compose's: 0 the goal is met, 1 finished but the goal is not met
(the output is still written), 2 usage error (also an ``--out`` that is not
empty), 3 the project, its brief or a source could not be read, 4 the run failed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

EXIT_OK, EXIT_NOT_MET, EXIT_USAGE, EXIT_INPUT, EXIT_FAILED = 0, 1, 2, 3, 4

EXIT_EPILOG = (
    "exit codes: 0 goal met; 1 finished but the goal is not met (output still "
    "written); 2 usage error; 3 an input could not be read; 4 the run failed"
)


def _version() -> str:
    from andamentum import __version__

    return f"andamentum-paper {__version__}"


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="andamentum-paper",
        description="Write a paper from a project folder: brief.md (the claims the "
        "paper must show), an optional sources/ folder and an optional results/ "
        "folder of tables. The paper is written as an article with a literature "
        "search; it is checked against the sources and results, and what the "
        "evidence does not give is marked [TO FILL]. Never sends anything.",
        epilog="examples:\n"
        "  andamentum-paper apollo-study -o apollo-paper --model ollama:gemma4:31b\n"
        "  andamentum-paper apollo-study -o apollo-paper --model ollama:gemma4:31b "
        "--reviewer-model ollama:gpt-oss:20b --offline\n"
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
        help="the new folder to write the paper into (must not exist or be empty)",
    )
    parser.add_argument("--model", required=True, help="model id; it writes the paper")
    parser.add_argument(
        "--reviewer-model",
        help="model id for the jobs that check the writer: review, evidence check "
        "and reading the result; default: the --model",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="no literature search: the brief is sent to scholarly search sites "
        "otherwise, so use this while the claims are unpublished",
    )
    parser.add_argument(
        "--mailto",
        metavar="EMAIL",
        help="your email; the scholarly sources answer faster with it",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the result as JSON instead of text"
    )
    return parser


async def _run(args: argparse.Namespace) -> int:
    from .api import write_paper

    if (args.project / "library.bib").is_file():
        print(
            "note: library.bib is not used yet; put the papers you want cited "
            "in sources/",
            file=sys.stderr,
        )
    result = await write_paper(
        args.project,
        out=args.out,
        model=args.model,
        reviewer_model=args.reviewer_model,
        offline=args.offline,
        mailto=args.mailto,
        progress=_progress,
    )
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        for line in result.summary_lines():
            print(line)
    return EXIT_OK if result.goal_met else EXIT_NOT_MET


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    if args.offline and args.mailto is not None:
        parser.error("--mailto only works without --offline")

    from andamentum.core.secrets import load_secrets

    from andamentum.compose import ComposeError, ComposeInputError

    load_secrets()  # credentials only (API keys); configuration comes from flags
    try:
        return asyncio.run(_run(args))
    except ComposeInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except ComposeError as exc:  # a bad argument or a refused folder
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:  # a crash is reported with its traceback, exit 4
        traceback.print_exc()
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
