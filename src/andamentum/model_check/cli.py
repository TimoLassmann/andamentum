"""``andamentum-model-check``: how a model behaves with andamentum, in a minute.

Exit codes: 0 no problems, 1 problems found, 2 usage error, 4 the check failed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

EXIT_OK, EXIT_PROBLEMS, EXIT_USAGE, EXIT_FAILED = 0, 1, 2, 4


def _version() -> str:
    from andamentum import __version__

    return f"andamentum-model-check {__version__}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="andamentum-model-check",
        description="Send one small job with a known answer to a model the way "
        "andamentum sends every call, at the default thinking and with thinking "
        "off, and report the time, the number of requests, the output tokens, "
        "the thinking text and whether the answer was right. Run it before a "
        "long run on a new model.",
        epilog="examples:\n"
        "  andamentum-model-check --model ollama:gemma4:26b\n"
        "  andamentum-model-check --model ollama:gpt-oss:20b --json\n"
        "exit codes: 0 no problems; 1 problems found; 2 usage error; 4 the check failed",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=_version())
    parser.add_argument("--model", required=True, help="model id to check")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument(
        "-o", "--out", type=Path, metavar="FILE", help="write the result to FILE"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else sys.argv[1:])
    from andamentum.core.secrets import load_secrets

    from .api import check_model

    load_secrets()
    try:
        result = asyncio.run(check_model(args.model))
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED
    text = (
        result.model_dump_json(indent=2)
        if args.json
        else "\n".join(result.summary_lines())
    )
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return EXIT_PROBLEMS if result.problems else EXIT_OK
