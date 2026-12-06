"""One record per answer, and a JSONL recorder."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from .errors import QuestionError

Record = Callable[[dict[str, object]], None]


def input_hash(state: object) -> str:
    """sha256 of the canonical JSON of ``state``."""
    try:
        canonical = json.dumps(
            state, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    except TypeError as exc:
        raise QuestionError(f"the state is not JSON-serialisable: {exc}") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def jsonl_recorder(path: Path) -> Record:
    """A ``record`` callable that appends one JSON line per answer to ``path``."""

    def write(entry: dict[str, object]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")

    return write
