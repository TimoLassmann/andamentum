"""``write_paper``: map a project folder to one ``write_document`` call.

The folder holds ``brief.md`` (the claims the paper must show; it is the task,
never a source, because as a source the claims would support themselves) and
optionally ``sources/`` and ``results/``. Literature search is on unless
``offline``: the brief text is the research question and goes to the scholarly
sources, so ``offline=True`` keeps unpublished claims on this machine.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from andamentum.compose import (
    ComposeInputError,
    ComposeResult,
    Roles,
    research_setup,
    write_document,
)

BRIEF = "brief.md"
SOURCE_FOLDERS = ("sources", "results")
GENRE = "article"


def read_brief(project: Path) -> str:
    """The text of ``PROJECT/brief.md``; a missing or empty one is an input error."""
    if not project.is_dir():
        raise ComposeInputError(f"project folder {project} does not exist")
    path = project / BRIEF
    if not path.is_file():
        raise ComposeInputError(f"{path} does not exist; the brief is required")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ComposeInputError(f"{path} could not be read: {exc}") from exc
    if not text.strip():
        raise ComposeInputError(f"{path} is empty; say what the paper must show")
    return text


def project_files(project: Path) -> list[str]:
    """The files of ``sources/`` then ``results/``, each sorted, recursive,
    with dot-files and files inside dot-folders left out."""
    files: list[str] = []
    for name in SOURCE_FOLDERS:
        root = project / name
        if not root.is_dir():
            continue
        found = (
            path
            for path in root.rglob("*")
            if path.is_file()
            and not any(part.startswith(".") for part in path.relative_to(root).parts)
        )
        files += [str(path) for path in sorted(found)]
    return files


async def write_paper(
    project: str | Path,
    *,
    out: str | Path,
    model: str,
    reviewer_model: str | None = None,
    offline: bool = False,
    mailto: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> ComposeResult:
    """Write a paper from a project folder into the new folder *out*.

    *model* writes the paper. *reviewer_model* (default *model*) fills every
    role that checks the writer: critic, judge and reader. Literature search
    runs unless *offline*; *mailto* is the contact address of the scholarly
    sources and only has a use without *offline*.
    """
    root = Path(project)
    brief = read_brief(root)
    reviewer = reviewer_model or model
    return await write_document(
        brief,
        out=out,
        roles=Roles(drafter=model, critic=reviewer, judge=reviewer, reader=reviewer),
        genre=GENRE,
        sources=project_files(root),
        research=(
            None
            if offline
            else research_setup(
                mailto=mailto, searxng_url=None, browser=False, mode="scholarly"
            )
        ),
        progress=progress,
    )
