"""A project folder: the authors' description, their notes and their result tables.

``PROJECT/brief.md`` (required) describes the work: the question, what the
authors expect, the audience. ``sources/`` holds notes and other text,
``results/`` the result tables. Every file goes to the writer whole: the
baseline gives the model everything and lets it find the findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from andamentum.whetstone import Source

BRIEF = "brief.md"
FOLDERS = ("sources", "results")
#: Read as text; any other file goes through ``harvest``.
TEXT_SUFFIXES = frozenset({".md", ".txt", ".csv", ".tsv", ".json"})
TABLE_SUFFIXES = frozenset({".csv", ".tsv"})


class PaperError(Exception):
    """Base error of ``andamentum.paper``."""


class ProjectError(PaperError):
    """The project folder, its brief or one of its files could not be read."""


@dataclass(frozen=True)
class ProjectFile:
    name: str  # path inside the project, e.g. ``results/coverage.csv``
    text: str

    @property
    def is_table(self) -> bool:
        return Path(self.name).suffix.lower() in TABLE_SUFFIXES


@dataclass(frozen=True)
class Project:
    brief: str
    files: tuple[ProjectFile, ...]

    def as_prompt(self) -> str:
        """Every input, labelled, as the writer and the reviser read it."""
        parts = [f"# PROJECT DESCRIPTION (brief.md)\n\n{self.brief.strip()}"]
        for f in self.files:
            if f.is_table:
                parts.append(f"# TABLE {f.name}\n\n```\n{f.text.strip()}\n```")
            else:
                parts.append(f"# NOTES {f.name}\n\n{f.text.strip()}")
        return "\n\n".join(parts)

    def sources(self) -> list[Source]:
        """Every input as a named source: the brief first, then each file."""
        from andamentum.whetstone import Source

        return [
            Source(name=BRIEF, text=self.brief),
            *(Source(name=f.name, text=f.text) for f in self.files),
        ]


def _files(root: Path) -> list[Path]:
    found: list[Path] = []
    for name in FOLDERS:
        folder = root / name
        if folder.is_dir():
            found += sorted(
                p
                for p in folder.rglob("*")
                if p.is_file()
                and not any(
                    part.startswith(".") for part in p.relative_to(folder).parts
                )
            )
    return found


async def read_project(project: str | Path) -> Project:
    """Read *project*; a missing folder, brief or unreadable file is a ``ProjectError``."""
    root = Path(project)
    brief_path = root / BRIEF
    if not root.is_dir():
        raise ProjectError(f"project folder {root} does not exist")
    if not brief_path.is_file():
        raise ProjectError(f"{brief_path} does not exist; the brief is required")
    try:
        brief = brief_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProjectError(f"{brief_path} could not be read: {exc}") from exc
    if not brief.strip():
        raise ProjectError(f"{brief_path} is empty; describe the work")
    files: list[ProjectFile] = []
    for path in _files(root):
        try:
            if path.suffix.lower() in TEXT_SUFFIXES:
                text = path.read_text(encoding="utf-8")
            else:
                from andamentum.harvest import extract

                text = await extract(path)
        except Exception as exc:
            raise ProjectError(f"{path} could not be read: {exc}") from exc
        files.append(ProjectFile(name=path.relative_to(root).as_posix(), text=text))
    return Project(brief=brief, files=tuple(files))
