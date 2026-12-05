"""core.questions.bench: fetch, run, report and the command line. All offline."""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import httpx
import pytest

from andamentum.core.decisions.testing import StubDecisions, noul_answer
from andamentum.core.questions.bench import report as report_mod
from andamentum.core.questions.bench.cli import build_parser, main
from andamentum.core.questions.bench.fetch import (
    adapt_csabstruct,
    adapt_invented,
    adapt_pubmed_rct,
    adapt_scifact,
    fetch_task,
    sample,
)
from andamentum.core.questions.bench.run import read_records, run_task
from andamentum.core.questions.bench.tasks import TASKS, get_task

DATA = Path(__file__).parent / "questions_bench_data"


def jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def scifact_archive() -> bytes:
    claims = [
        {
            "id": 1,
            "claim": "Apollo is fast",
            "evidence": {"10": [{"label": "SUPPORT", "sentences": [0]}]},
        },
        {
            "id": 2,
            "claim": "Apollo is slow",
            "evidence": {"10": [{"label": "CONTRADICT", "sentences": [1]}]},
        },
        {"id": 3, "claim": "Apollo is red", "evidence": {}},
        {
            "id": 4,
            "claim": "Apollo is mixed",
            "evidence": {
                "10": [
                    {"label": "SUPPORT", "sentences": [0]},
                    {"label": "CONTRADICT", "sentences": [1]},
                ]
            },
        },
        {
            "id": 5,
            "claim": "Apollo is lost",
            "evidence": {"99": [{"label": "SUPPORT", "sentences": [0]}]},
        },
    ]
    corpus = [
        {
            "doc_id": 10,
            "title": "t",
            "abstract": ["Apollo ran fast.", "Apollo was not slow."],
        }
    ]
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, rows in (
            ("data/claims_dev.jsonl", claims),
            ("data/corpus.jsonl", corpus),
        ):
            raw = jsonl(rows)
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return out.getvalue()


CSABSTRUCT = jsonl(
    [
        {
            "abstract_id": 0,
            "sentences": [
                "Apollo is a scheduler.",
                "We aim to speed it up.",
                "We ran 12 nodes.",
                "It was faster.",
            ],
            "labels": ["background", "objective", "method", "result"],
        },
        {
            "abstract_id": 1,
            "sentences": ["Apollo is old.", "We ran 4 nodes.", "It was slower."],
            "labels": ["background", "method", "result"],
        },
    ]
)


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    monkeypatch.setattr("socket.gethostbyname", lambda host: "93.184.216.34")


def serving(payloads: dict[str, bytes]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        for suffix, body in payloads.items():
            if str(request.url).endswith(suffix):
                return httpx.Response(200, content=body)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


# ── fetch ────────────────────────────────────────────────────────────────────


def test_scifact_adapter_maps_labels_and_counts_drops():
    adapted = adapt_scifact({"scifact": scifact_archive()})
    labels = {cid: label for cid, _, label in adapted.cases}
    assert labels == {"claim-1": True, "claim-2": False}
    assert dict(adapted.dropped) == {
        "no evidence entry": 1,
        "mixed labels": 1,
        "abstract missing": 1,
    }
    _, kwargs, _ = adapted.cases[0]
    assert kwargs["quote"] == "Apollo ran fast."
    assert kwargs["document_text"] == "Apollo ran fast. Apollo was not slow."


def test_csabstruct_adapter_drops_objective():
    adapted = adapt_csabstruct({"csabstruct-dev": CSABSTRUCT})
    assert [label for _, _, label in adapted.cases] == [
        "background",
        "method",
        "result",
        "background",
        "method",
        "result",
    ]
    assert dict(adapted.dropped) == {"label objective": 1}
    assert adapted.cases[0][1]["section_text"].startswith("Apollo is a scheduler.")


def test_sample_is_balanced_and_fixed():
    candidates = [(f"a{i}", {}, True) for i in range(30)] + [
        (f"b{i}", {}, False) for i in range(5)
    ]
    first = sample(candidates, 8, seed=7)
    assert first == sample(candidates, 8, seed=7)
    assert sum(1 for c in first if c[2] is False) == 4
    assert len(sample(candidates, 100, seed=7)) == 35


async def test_fetch_writes_cases_and_source(tmp_path):
    task = get_task("claim-supported")
    transport = serving({"data.tar.gz": scifact_archive()})
    source = await fetch_task(task, out=tmp_path / "a", cases=10, transport=transport)
    again = await fetch_task(task, out=tmp_path / "b", cases=10, transport=transport)
    assert (tmp_path / "a/cases.jsonl").read_text() == (
        tmp_path / "b/cases.jsonl"
    ).read_text()
    rows = [
        json.loads(line)
        for line in (tmp_path / "a/cases.jsonl").read_text().splitlines()
    ]
    assert {r["id"] for r in rows} == {"claim-1", "claim-2"}
    assert all(r["state"].startswith("FINDING: ") for r in rows)
    on_disk = json.loads((tmp_path / "a/source.json").read_text())
    assert on_disk == json.loads(json.dumps(source))
    assert on_disk["dropped"]["mixed labels"] == 1
    assert on_disk["files"][0]["url"] == task.urls["scifact"]
    assert len(on_disk["files"][0]["sha256"]) == 64
    assert "cc-by-nc" in on_disk["licence"] and on_disk["fetched"]
    assert again["files"] == source["files"]


async def test_fetch_fails_loudly_on_http_error(tmp_path):
    from andamentum.core.questions.bench.fetch import FetchError

    with pytest.raises(FetchError, match="404"):
        await fetch_task(get_task("sentence-role"), out=tmp_path, transport=serving({}))


# ── run ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def llm(monkeypatch):
    calls: list[str] = []

    async def fake(model, *, instructions, output_type, user_message, **kw):
        calls.append(user_message)
        answer = True if output_type.__name__ == "YesNoAnswer" else "method"
        return output_type(answer=answer)

    monkeypatch.setattr("andamentum.core.agents.run_agent_with_fallback", fake)
    return calls


def cases_dir(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / "cases"
    folder.mkdir()
    shutil.copy(DATA / name, folder / "cases.jsonl")
    return folder


def yes_stub() -> StubDecisions:
    return StubDecisions(lambda state, qs: {k: noul_answer(0.8) for k in qs})


async def test_run_writes_one_record_per_case_and_resumes(tmp_path, llm):
    folder = cases_dir(tmp_path, "claim_supported.jsonl")
    out = tmp_path / "run"
    server = yes_stub()

    def go(**extra):
        return run_task(
            get_task("claim-supported"),
            cases_dir=folder,
            out=out,
            model="m",
            decision_model=server.name,
            transport=server.transport(),
            **extra,
        )

    first = await go(limit=4)
    assert (first.answered, first.skipped) == (4, 0)
    second = await go()
    assert (second.answered, second.skipped) == (6, 4)
    records = read_records(out / "records.jsonl")
    assert len(records) == 10 and len({r["case_id"] for r in records}) == 10
    one = records[0]
    assert (
        one["step"] == "llm" and one["shadow"] is True and one["decision_value"] is True
    )
    assert one["p_true"] == 0.8 and one["label"] in (True, False)
    assert one["task"] == "claim-supported" and one["decision_seconds"] >= 0
    assert len(llm) == 10 and len(server.calls) == 10


async def test_run_without_decision_model_goes_to_the_llm(tmp_path, llm):
    folder = cases_dir(tmp_path, "sentence_role.jsonl")
    summary = await run_task(
        get_task("sentence-role"),
        cases_dir=folder,
        out=tmp_path / "run",
        model="m",
        limit=3,
    )
    assert summary.answered == 3
    records = read_records(tmp_path / "run/records.jsonl")
    assert {r["escalation"] for r in records} == {"no_decision_model"}
    assert all("decision_seconds" not in r for r in records)


async def test_run_repeat_asks_the_decision_model_twice(tmp_path, llm):
    folder = cases_dir(tmp_path, "claim_supported.jsonl")
    server = yes_stub()
    await run_task(
        get_task("claim-supported"),
        cases_dir=folder,
        out=tmp_path / "run",
        model="m",
        decision_model=server.name,
        limit=2,
        repeat=True,
        transport=server.transport(),
    )
    assert len(server.calls) == 4
    assert all(
        r["repeat_p_true"] == 0.8 for r in read_records(tmp_path / "run/records.jsonl")
    )


# ── report ───────────────────────────────────────────────────────────────────


def record(case_id, label, p, decision_value, llm_value, **extra):
    return {
        "task": "claim-supported",
        "case_id": case_id,
        "label": label,
        "step": "llm",
        "value": llm_value,
        "p_true": p,
        "probabilities": None,
        "decision_value": decision_value,
        "escalation": "band",
        "shadow": True,
        "decision_seconds": 0.1,
        "llm_seconds": 2.0,
    } | extra


def write_records(folder: Path, records: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )


def test_report_numbers(tmp_path):
    write_records(
        tmp_path,
        [
            record("1", True, 0.95, True, True, repeat_p_true=0.95),
            record("2", True, 0.55, True, True, repeat_p_true=0.56),
            record("3", True, 0.15, False, True),
            record("4", False, 0.05, False, False),
        ],
    )
    report = report_mod.build_report(tmp_path)
    assert report["cases"] == 4
    assert report["llm_accuracy"] == 1.0
    assert report["decision_accuracy"] == 0.75
    assert report["agreement"] == 0.75
    assert [b["count"] for b in report["bands"]] == [1, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert report["bands"][9]["fraction_positive"] == 1.0
    assert report["seconds_per_answer"]["llm"]["mean"] == 2.0
    gates = {(g["accept_yes"], g["accept_no"]): g for g in report["gates"]}
    yes_only = gates[(0.9, None)]
    assert (yes_only["accepted_share"], yes_only["accepted_accuracy"]) == (0.25, 1.0)
    assert (yes_only["costly_errors"], yes_only["costly_items"]) == (0, 3)
    no_only = gates[(None, 0.2)]
    assert no_only["accepted_share"] == 0.5 and no_only["accepted_accuracy"] == 0.5
    assert no_only["escalated_share"] == 0.5 and no_only["pipeline_accuracy"] == 0.75
    assert (no_only["costly_errors"], no_only["costly_items"]) == (1, 3)
    assert no_only["costly_error_rate"] == pytest.approx(1 / 3)
    assert report["repeatability"]["cases"] == 2
    assert report["repeatability"]["identical_probabilities"] == 0.5
    assert report["repeatability"]["identical_answer"] == 1.0
    assert report["thresholds"][0] == {
        "threshold": 0.5,
        "predicted": 2,
        "precision": 1.0,
        "recall": 2 / 3,
    }
    assert "candidate gates" in report_mod.format_report(report)


def test_report_for_choice_task(tmp_path):
    def row(case_id, label, probs, dv, llm_value):
        return record(case_id, label, None, dv, llm_value, probabilities=probs) | {
            "task": "sentence-role"
        }

    write_records(
        tmp_path,
        [
            row("1", "method", {"method": 0.9, "result": 0.1}, "method", "method"),
            row(
                "2",
                "interpretation",
                {"method": 0.8, "interpretation": 0.2},
                "method",
                "interpretation",
            ),
        ],
    )
    report = report_mod.build_report(tmp_path)
    assert report["kind"] == "choice"
    gate = {(g["accept_at"], g["margin"]): g for g in report["gates"]}[(0.5, 0.0)]
    assert gate["accepted_share"] == 0.5
    assert (gate["costly_errors"], gate["costly_items"]) == (
        0,
        1,
    )  # never_accept holds it back
    assert gate["pipeline_accuracy"] == 1.0


# ── command line ─────────────────────────────────────────────────────────────


def test_tasks_resolve_their_questions():
    for task in TASKS.values():
        assert task.question().name
        assert task.state_builder()


def test_parser_rules(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["fetch", "--task", "nope", "-o", "x"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["fetch", "--task", "claim-supported"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["fetch", "--task", "claim-supported", "-o", "x", "--cases", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(
            ["run", "--task", "claim-supported", "--cases", "c", "-o", "o"]
        )  # no --model
    assert exc.value.code == 2
    assert "examples:" in build_parser().format_help()


def test_exit_codes_and_error_messages(tmp_path, capsys):
    assert main(["report", str(tmp_path)]) == 3
    assert capsys.readouterr().err.startswith("error: ")
    assert (
        main(
            [
                "run",
                "--task",
                "claim-supported",
                "--cases",
                str(tmp_path / "none"),
                "-o",
                str(tmp_path / "o"),
                "--model",
                "m",
            ]
        )
        == 3
    )
    assert (
        main(
            ["fetch", "--task", "sentence-role", "-o", str(tmp_path / "f")],
            transport=serving({}),
        )
        == 4
    )
    assert capsys.readouterr().err.startswith("error: ")


def test_cli_round_trip(tmp_path, llm, capsys):
    folder = cases_dir(tmp_path, "claim_supported.jsonl")
    server = yes_stub()
    out = tmp_path / "run"
    code = main(
        [
            "run",
            "--task",
            "claim-supported",
            "--cases",
            str(folder),
            "-o",
            str(out),
            "--model",
            "m",
            "--decision-model",
            server.name,
            "--limit",
            "3",
            "--json",
        ],
        transport=server.transport(),
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["answered"] == 3
    assert main(["report", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cases"] == 3
    assert main(["report", str(out)]) == 0
    assert "candidate gates" in capsys.readouterr().out


def test_unavailable_decision_model_stops_the_run(tmp_path, llm, capsys):
    folder = cases_dir(tmp_path, "claim_supported.jsonl")
    code = main(
        [
            "run",
            "--task",
            "claim-supported",
            "--cases",
            str(folder),
            "-o",
            str(tmp_path / "o"),
            "--model",
            "m",
            "--decision-model",
            "nimble:9b",
        ],
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    assert code == 4 and capsys.readouterr().err.startswith("error: ")
    assert llm == []


def test_csabstruct_case_ids_are_unique_when_abstract_ids_repeat():
    rows = [
        {"abstract_id": 0, "sentences": ["A.", "B."], "labels": ["method", "result"]},
        {"abstract_id": 0, "sentences": ["C.", "D."], "labels": ["method", "result"]},
    ]
    adapted = adapt_csabstruct({"csabstruct-dev": jsonl(rows)})
    ids = [cid for cid, _, _ in adapted.cases]
    assert len(set(ids)) == len(ids) == 4


async def test_fetch_refuses_repeated_case_ids(tmp_path, monkeypatch):
    from andamentum.core.questions.bench import fetch as fetch_mod

    task = get_task("sentence-role")

    async def fake_download(urls, *, transport=None):
        return {}, []

    def fake_adapter(files):
        out = fetch_mod.Adapted()
        out.cases.extend([("x", {"sentence": "a", "section_text": "a"}, "method")] * 2)
        return out

    monkeypatch.setattr(fetch_mod, "download", fake_download)
    monkeypatch.setitem(fetch_mod.ADAPTERS, task.adapter, fake_adapter)
    with pytest.raises(fetch_mod.FetchError, match="more than once"):
        await fetch_mod.fetch_task(task, out=tmp_path / "o", cases=2)


def test_repeat_without_decision_model_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(
            ["run", "--task", "claim-supported", "--cases", "c", "-o", "o"]
            + ["--model", "m", "--repeat"]
        )
    assert exc.value.code == 2


def test_malformed_records_exit_as_unreadable(tmp_path, capsys):
    (tmp_path / "records.jsonl").write_text("{not json\n", encoding="utf-8")
    assert main(["report", str(tmp_path)]) == 3
    assert capsys.readouterr().err.startswith("error: ")


async def test_llm_step_failure_is_a_question_error(monkeypatch):
    from andamentum.core import agents
    from andamentum.core.questions import Gate, QuestionError, ask

    async def boom(*args, **kwargs):
        raise ValueError("model said no")

    monkeypatch.setattr(agents, "run_agent_with_fallback", boom)
    question = get_task("claim-supported").question()
    with pytest.raises(QuestionError, match=question.name):
        await ask(question, "state", gate=Gate.shadow(), model="stub")


PUBMED_RCT = (
    "###1001\n"
    "BACKGROUND\tApollo is a scheduler .\n"
    "OBJECTIVE\tWe wanted to test Apollo .\n"
    "METHODS\tWe ran it on 12 nodes .\n"
    "RESULTS\tIt finished 30 percent faster .\n"
    "CONCLUSIONS\tThe queue was probably the bottleneck .\n"
    "\n"
    "###1002\n"
    "RESULTS\tSaltLog files shrank by half .\n"
).encode()


def test_pubmed_rct_adapter_maps_conclusions_to_interpretation():
    adapted = adapt_pubmed_rct({"pubmed-rct-dev": PUBMED_RCT})
    assert [(case_id, label) for case_id, _, label in adapted.cases] == [
        ("1001:0", "background"),
        ("1001:2", "method"),
        ("1001:3", "result"),
        ("1001:4", "interpretation"),
        ("1002:0", "result"),
    ]
    assert dict(adapted.dropped) == {"label OBJECTIVE": 1}
    assert adapted.cases[0][1]["section_text"].endswith("the bottleneck .")
    assert adapted.cases[4][1]["section_text"] == "SaltLog files shrank by half ."


def test_pubmed_rct_adapter_refuses_a_line_without_a_label():
    with pytest.raises(Exception, match="line 2"):
        adapt_pubmed_rct({"pubmed-rct-dev": b"###1\nno tab here\n"})


def test_invented_sentences_use_the_four_production_labels():
    adapted = adapt_invented({})
    labels = [label for _, _, label in adapted.cases]
    question = get_task("sentence-role-invented").question()
    assert set(labels) == set(question.options or {})
    assert len(labels) == 100
    assert min(labels.count(name) for name in set(labels)) >= 20
    assert len({case_id for case_id, _, _ in adapted.cases}) == len(adapted.cases)


async def test_fetch_of_the_invented_task_downloads_nothing(tmp_path):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request to {request.url}")

    source = await fetch_task(
        get_task("sentence-role-invented"),
        out=tmp_path,
        cases=40,
        transport=httpx.MockTransport(refuse),
    )
    assert source["files"] == [] and source["sampled"] == 40
    assert source["label_counts"] == {
        "background": 10,
        "interpretation": 10,
        "method": 10,
        "result": 10,
    }
