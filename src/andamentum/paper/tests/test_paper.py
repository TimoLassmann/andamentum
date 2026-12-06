"""The paper entry point maps a project folder to one compose call, and no more.

Test data is synthetic (Apollo Labs, Jane Doe). No test runs a model: the one
compose function is replaced, or the run is refused before any model call.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

import andamentum.paper as paper_package
from andamentum.compose import Roles
from andamentum.paper import api, cli

PACKAGE = Path(paper_package.__file__).parent
BRIEF = "Apollo Labs: the SaltLog assay detects salt at 2 mg/L (Jane Doe).\n"


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "apollo-study"
    (project / "sources" / "nested").mkdir(parents=True)
    (project / "results").mkdir()
    (project / "brief.md").write_text(BRIEF)
    (project / "sources" / "b_notes.md").write_text("# Notes\n\nSalt matters.\n")
    (project / "sources" / "a_paper.md").write_text("# Paper\n\nSalt, measured.\n")
    (project / "sources" / "nested" / "c.txt").write_text("deep source\n")
    (project / "sources" / ".hidden.md").write_text("hidden\n")
    (project / "sources" / ".git").mkdir()
    (project / "sources" / ".git" / "inside.md").write_text("inside a dot-folder\n")
    (project / "results" / "scores.csv").write_text("group,score\ncontrol,1\nsalt,2\n")
    return project


class _Result:
    """Stands in for ComposeResult, whose fields other work packages change;
    the entry point only reads what is used here."""

    def __init__(self, out: Path, *, goal_met: bool = True) -> None:
        self.folder, self.goal_met = out, goal_met

    def summary_lines(self) -> list[str]:
        return [
            f"folder: {self.folder}",
            f"goal met: {'yes' if self.goal_met else 'no'}",
        ]

    def model_dump_json(self, indent: int | None = None) -> str:
        return json.dumps({"goal_met": self.goal_met})


def _result(out: Path, *, goal_met: bool = True) -> _Result:
    return _Result(out, goal_met=goal_met)


@pytest.fixture
def calls(monkeypatch):
    """Replace the one compose function; record how it was called."""
    seen: list[dict] = []

    async def fake(task, **kwargs):
        seen.append({"task": task, **kwargs})
        return _result(Path(kwargs["out"]))

    monkeypatch.setattr(api, "write_document", fake)
    return seen


def test_paper_is_a_thin_entry_point():
    """Every andamentum import in the package is a name of compose's public
    surface (or the two small helpers named below); write_document is the only
    compose function called. Mutation: import a compose submodule, pydantic_ai
    or whetstone in any module here and this fails."""
    import andamentum.compose as compose

    allowed_modules = {"andamentum", "andamentum.core.secrets", "andamentum.compose"}
    allowed_names = {("andamentum.compose", name) for name in compose.__all__}
    called_compose: set[str] = set()
    for path in PACKAGE.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("andamentum.") or (
                        alias.name in allowed_modules
                    ), f"{path.name} imports {alias.name}"
                    assert alias.name.split(".")[0] not in {
                        "pydantic_ai",
                        "pydantic_graph",
                    }, f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = ("." * node.level) + (node.module or "")
                if node.level:  # a relative import must stay inside paper
                    assert module.startswith("."), module
                    assert not module.startswith(".."), f"{path.name}: {module}"
                    continue
                top = module.split(".")[0]
                assert top not in {"pydantic_ai", "pydantic_graph"}, module
                if not module.startswith("andamentum"):
                    continue
                if module in ("andamentum.core.secrets", "andamentum"):
                    continue
                for alias in node.names:
                    assert (module, alias.name) in allowed_names, (
                        f"{path.name} imports {alias.name} from {module}"
                    )
        # the compose names the module calls, by name
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in compose.__all__:
                    called_compose.add(node.func.id)
    # Roles and ResearchSetup are data classes and the errors are raised, not run;
    # the functions called are write_document and research_setup
    functions = {
        name
        for name in called_compose
        if name not in {"Roles", "ResearchSetup"} and not name.endswith("Error")
    }
    assert functions == {"write_document", "research_setup"}


async def test_the_folder_maps_to_write_document(tmp_path, calls):
    project = _project(tmp_path)
    out = tmp_path / "out"
    result = await api.write_paper(project, out=out, model="m:writer")
    assert result.goal_met
    (call,) = calls
    assert call["task"] == BRIEF
    assert call["genre"] == "article"
    assert call["out"] == out
    # sources/ then results/, each sorted and recursive; dot-files and dot-folders
    # left out; brief.md is the task and not a source
    assert call["sources"] == [
        str(project / "sources" / "a_paper.md"),
        str(project / "sources" / "b_notes.md"),
        str(project / "sources" / "nested" / "c.txt"),
        str(project / "results" / "scores.csv"),
    ]
    # nothing else compose offers is set here
    assert set(call) == {
        "task",
        "out",
        "roles",
        "genre",
        "sources",
        "research",
        "progress",
    }


async def test_a_project_with_only_a_brief_has_no_sources(tmp_path, calls):
    project = tmp_path / "bare"
    project.mkdir()
    (project / "brief.md").write_text(BRIEF)
    await api.write_paper(project, out=tmp_path / "out", model="m")
    assert calls[0]["sources"] == []


async def test_reviewer_model_fills_every_role_that_checks_the_writer(tmp_path, calls):
    await api.write_paper(
        _project(tmp_path), out=tmp_path / "o", model="m:writer", reviewer_model="m:rev"
    )
    assert calls[0]["roles"] == Roles(
        drafter="m:writer", critic="m:rev", judge="m:rev", reader="m:rev"
    )


async def test_reviewer_model_defaults_to_model(tmp_path, calls):
    await api.write_paper(_project(tmp_path), out=tmp_path / "o", model="m:one")
    assert calls[0]["roles"] == Roles.all("m:one")


async def test_literature_search_is_on_unless_offline(tmp_path, calls, monkeypatch):
    monkeypatch.delenv("OPENALEX_EMAIL", raising=False)
    project = _project(tmp_path)
    await api.write_paper(
        project, out=tmp_path / "a", model="m", mailto="jane@example.org"
    )
    on = calls[0]["research"]
    assert on is not None and on.mode == "scholarly"
    assert on.sources.mailto == "jane@example.org"
    await api.write_paper(project, out=tmp_path / "b", model="m", offline=True)
    assert calls[1]["research"] is None


def test_missing_project_or_brief_exits_3(tmp_path, capsys):
    argv = ["-o", str(tmp_path / "out"), "--model", "m"]
    assert cli.main([str(tmp_path / "nowhere"), *argv]) == 3
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main([str(empty), *argv]) == 3
    assert "brief.md" in capsys.readouterr().err
    (empty / "brief.md").write_text("  \n")
    assert cli.main([str(empty), *argv]) == 3
    assert "is empty" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_non_empty_out_exits_2_before_any_model_call(tmp_path, capsys):
    """The real write_document refuses the folder first; no model is reached."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    code = cli.main(
        [str(_project(tmp_path)), "-o", str(out), "--model", "m", "--offline"]
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err
    assert (out / "keep.txt").read_text() == "x"


@pytest.mark.parametrize("goal_met, code", [(True, 0), (False, 1)])
def test_the_exit_code_is_compose_s(
    tmp_path, calls, monkeypatch, capsys, goal_met, code
):
    async def fake(task, **kwargs):
        return _result(Path(kwargs["out"]), goal_met=goal_met)

    monkeypatch.setattr(api, "write_document", fake)
    argv = [
        str(_project(tmp_path)),
        "-o",
        str(tmp_path / "o"),
        "--model",
        "m",
        "--offline",
    ]
    assert cli.main(argv) == code
    assert f"goal met: {'yes' if goal_met else 'no'}" in capsys.readouterr().out


def test_a_crash_is_exit_4(tmp_path, monkeypatch, capsys):
    async def boom(task, **kwargs):
        raise RuntimeError("model unreachable")

    monkeypatch.setattr(api, "write_document", boom)
    argv = [
        str(_project(tmp_path)),
        "-o",
        str(tmp_path / "o"),
        "--model",
        "m",
        "--offline",
    ]
    assert cli.main(argv) == 4
    assert "model unreachable" in capsys.readouterr().err


def test_library_bib_prints_one_note_and_is_not_a_source(tmp_path, calls, capsys):
    project = _project(tmp_path)
    (project / "library.bib").write_text("@article{doe2020, title={Salt}}\n")
    argv = [str(project), "-o", str(tmp_path / "o"), "--model", "m", "--offline"]
    assert cli.main(argv) == 0
    err = capsys.readouterr().err
    assert err.count("note: library.bib") == 1
    assert all("library.bib" not in s for s in calls[0]["sources"])
    # without the file there is no note
    (project / "library.bib").unlink()
    assert cli.main([*argv[:2], str(tmp_path / "o2"), *argv[3:]]) == 0
    assert "library.bib" not in capsys.readouterr().err


def test_mailto_with_offline_is_a_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                str(_project(tmp_path)),
                "-o",
                str(tmp_path / "o"),
                "--model",
                "m",
                "--offline",
                "--mailto",
                "jane@example.org",
            ]
        )
    assert exc.value.code == 2


def test_json_prints_the_result(tmp_path, calls, capsys):
    argv = [
        str(_project(tmp_path)),
        "-o",
        str(tmp_path / "o"),
        "--model",
        "m",
        "--offline",
        "--json",
    ]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["goal_met"] is True
