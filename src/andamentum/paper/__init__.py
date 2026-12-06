"""paper: a project folder of your own claims and results in, a paper out.

``await write_paper("apollo-study", out="apollo-paper", model=M)`` reads
``apollo-study/brief.md`` (what the paper must show), the files in ``sources/``
and the result tables in ``results/``, and hands them to
``andamentum.compose.write_document`` as an ``article``. There is no pipeline,
prompt or model call here: the entry point maps a folder to one compose call and
nothing more. The command line is ``andamentum-paper``.

Public names resolve lazily so that importing the package stays cheap.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .api import write_paper

__all__ = ["write_paper"]

_HOME = {"write_paper": "api"}


def __getattr__(name: str) -> Any:
    home = _HOME.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{home}"), name)
