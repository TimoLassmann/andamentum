"""paper: a project folder (description, notes, result tables) in, a paper out.

``await write_paper("apollo-study", out="apollo-paper", model=M)`` reads
``apollo-study/brief.md`` (the description of the work), the notes in
``sources/`` and the result tables in ``results/``. One call writes the whole
paper from all of them; then each round one call reviews the paper against
the project data, one call revises the whole paper, and a judge compares the
two versions: the revision is kept only when it is better. The command line is
``andamentum-paper``.

Public names resolve lazily so that importing the package stays cheap.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api import PaperResult, RoundRecord, write_paper
    from .project import PaperError, ProjectError

__all__ = ["PaperError", "PaperResult", "ProjectError", "RoundRecord", "write_paper"]

_HOME = {
    "write_paper": "api",
    "PaperResult": "api",
    "RoundRecord": "api",
    "PaperError": "project",
    "ProjectError": "project",
}


def __getattr__(name: str) -> Any:
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{home}"), name)
