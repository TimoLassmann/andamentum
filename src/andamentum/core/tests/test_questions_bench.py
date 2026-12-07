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
from andamentum.core.questions import Question
from andamentum.core.questions.bench.tasks import TASKS, Task, get_task

DATA = Path(__file__).parent / "questions_bench_data"


YES_NO_QUESTION = Question(
    name="finding_borne_out",
    kind="yes_no",
    text="The document text bears out the finding shown.",
    instructions=(
        "Decide whether a review finding is supported by the document text "
        "shown. Answer true only if the text bears out the finding."
    ),
)


def yes_no_state(issue: str, quote: str, document_text: str) -> str:
    return f"FINDING: {issue}\nQUOTE: {quote!r}\n\nDOCUMENT TEXT:\n{document_text}"


@pytest.fixture(autouse=True)
def yes_no_task(monkeypatch):
    """A yes/no task over the SciFact adapter, registered for these tests only.

    The shipped tasks are all choice tasks; the gate, report and repeatability
    rules for a yes/no question still need a task to run against.
    """
    monkeypatch.setitem(
        TASKS,
        "yes-no-test",
        Task(
            name="yes-no-test",
            question_ref=f"{__name__}.YES_NO_QUESTION",
            state_ref=f"{__name__}.yes_no_state",
            adapter="scifact",
            urls={
                "scifact": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
            },
            licence="SciFact: cc-by-nc-2.0 (non-commercial)",
            label_mapping={
                "SUPPORT": "yes (the text bears out the claim)",
                "CONTRADICT": "no (the text refutes the claim)",
            },
            costly_label=True,
            costly_note="a real finding judged not borne out (it would be dropped)",
        ),
    )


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
    task = get_task("yes-no-test")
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
            get_task("yes-no-test"),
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
    assert one["task"] == "yes-no-test" and one["decision_seconds"] >= 0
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
        get_task("yes-no-test"),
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
        "task": "yes-no-test",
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
        main(["fetch", "--task", "yes-no-test"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["fetch", "--task", "yes-no-test", "-o", "x", "--cases", "0"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(
            ["run", "--task", "yes-no-test", "--cases", "c", "-o", "o"]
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
                "yes-no-test",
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
            "yes-no-test",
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
            "yes-no-test",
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
            ["run", "--task", "yes-no-test", "--cases", "c", "-o", "o"]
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
    question = get_task("yes-no-test").question()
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


# ── holdout ──────────────────────────────────────────────────────────────────


def holdout_records(n_each: int = 20) -> list[dict]:
    """Confident, correct decision answers for both labels, so a gate qualifies."""
    rows = []
    for i in range(n_each):
        rows.append(record(f"t{i:02d}", True, 0.95, True, True))
        rows.append(record(f"f{i:02d}", False, 0.05, False, False))
    return rows


def test_halves_are_stratified_disjoint_and_fixed():
    from andamentum.core.questions.bench.stats import split_halves

    rows = holdout_records()
    a, b = split_halves(rows, seed=7)
    assert {r["case_id"] for r in a}.isdisjoint({r["case_id"] for r in b})
    assert len(a) + len(b) == len(rows)
    for half in (a, b):
        assert sum(r["label"] is True for r in half) == 10
    assert a == split_halves(list(reversed(rows)), seed=7)[0]
    assert a != split_halves(rows, seed=8)[0]


def test_holdout_picks_on_one_half_and_scores_on_the_other(tmp_path):
    write_records(tmp_path, holdout_records())
    report = report_mod.build_report(tmp_path)
    folds = report["holdout"]["folds"]
    assert [(f["picked_on"], f["tested_on"]) for f in folds] == [
        ("A", "B"),
        ("B", "A"),
    ]
    for fold in folds:
        assert fold["gate"] is not None
        assert fold["held_out"]["accepted_share"] == 1.0
        assert fold["held_out"]["accepted_accuracy"] == 1.0
        assert fold["held_out"]["costly_errors"] == 0
        assert fold["held_out"]["pipeline_accuracy"] == 1.0
    text = report_mod.format_report(report)
    assert "holdout" in text and "scored on half B" in text


def test_holdout_says_plainly_when_no_gate_qualifies(tmp_path):
    rows = holdout_records()
    for row in rows:  # the decision model is confidently wrong on every real finding
        if row["label"] is True:
            row.update(p_true=0.05, decision_value=False)
    write_records(tmp_path, rows)
    report = report_mod.build_report(tmp_path)
    assert all(f["gate"] is None for f in report["holdout"]["folds"])
    assert "no gate meets the conditions" in report_mod.format_report(report)


def test_holdout_is_in_the_json(tmp_path, capsys):
    write_records(tmp_path, holdout_records())
    assert main(["report", str(tmp_path), "--json"]) == 0
    assert "holdout" in json.loads(capsys.readouterr().out)


def test_holdout_without_decision_answers_has_no_folds(tmp_path):
    write_records(
        tmp_path,
        [
            record("1", True, None, None, True),
            record("2", False, None, None, False),
        ],
    )
    report = report_mod.build_report(tmp_path)
    assert report["holdout"]["folds"] == []
    assert "nothing to split" in report_mod.format_report(report)


# ── thinking level ───────────────────────────────────────────────────────────


@pytest.fixture
def settings_seen(monkeypatch):
    seen: list[object] = []

    async def fake(model, *, instructions, output_type, user_message, **kw):
        seen.append(kw.get("model_settings"))
        return output_type(answer="method")

    monkeypatch.setattr("andamentum.core.agents.run_agent_with_fallback", fake)
    return seen


async def test_thinking_level_goes_to_the_llm_and_into_every_record(
    tmp_path, settings_seen
):
    folder = cases_dir(tmp_path, "sentence_role.jsonl")
    await run_task(
        get_task("sentence-role"),
        cases_dir=folder,
        out=tmp_path / "run",
        model="ollama:m",
        limit=2,
        thinking="low",
    )
    assert settings_seen == [{"openai_reasoning_effort": "low"}] * 2
    records = read_records(tmp_path / "run/records.jsonl")
    assert {r["thinking"] for r in records} == {"low"}
    assert {json.dumps(r["model_settings"]) for r in records} == {
        '{"openai_reasoning_effort": "low"}'
    }


async def test_no_thinking_flag_is_the_provider_default_and_recorded_so(
    tmp_path, settings_seen
):
    folder = cases_dir(tmp_path, "sentence_role.jsonl")
    await run_task(
        get_task("sentence-role"),
        cases_dir=folder,
        out=tmp_path / "run",
        model="ollama:m",
        limit=2,
    )
    assert settings_seen == [None, None]
    records = read_records(tmp_path / "run/records.jsonl")
    assert all(r["thinking"] is None and r["model_settings"] is None for r in records)
    assert "provider default" in report_mod.format_report(
        report_mod.build_report(tmp_path / "run")
    )


async def test_a_run_folder_keeps_one_thinking_level(tmp_path, settings_seen):
    from andamentum.core.questions import QuestionError

    folder = cases_dir(tmp_path, "sentence_role.jsonl")
    out = tmp_path / "run"
    task = get_task("sentence-role")
    await run_task(task, cases_dir=folder, out=out, model="ollama:m", limit=2, thinking="low")
    with pytest.raises(QuestionError, match="new folder"):
        await run_task(
            task, cases_dir=folder, out=out, model="ollama:m", limit=2, thinking="high"
        )


def test_unknown_thinking_level_is_a_usage_error():
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "run",
                "--task",
                "sentence-role",
                "--cases",
                "c",
                "-o",
                "o",
                "--model",
                "m",
                "--thinking",
                "extreme",
            ]
        )
    assert exc.value.code == 2


def test_comparison_of_two_runs(tmp_path, capsys):
    def row(case_id, label, value, seconds, thinking):
        return record(
            case_id, label, None, None, value, thinking=thinking, llm_seconds=seconds
        ) | {"task": "sentence-role", "probabilities": None}

    first = [
        row("1", "method", "method", 10.0, None),
        row("2", "result", "method", 12.0, None),
        row("3", "result", "result", 8.0, None),
    ]
    second = [
        row("1", "method", "method", 2.0, "none"),
        row("2", "result", "result", 3.0, "none"),
        row("3", "result", "result", 1.0, "none"),
        row("4", "result", "result", 1.0, "none"),
    ]
    write_records(tmp_path / "a", first)
    write_records(tmp_path / "b", second)
    comparison = report_mod.build_comparison(tmp_path / "a", tmp_path / "b")
    assert comparison["shared_cases"] == 3 and comparison["only_in_second"] == 1
    assert comparison["first"]["llm_accuracy"] == pytest.approx(2 / 3)
    assert comparison["second"]["llm_accuracy"] == 1.0
    assert comparison["first"]["per_label_accuracy"] == {
        "method": 1.0,
        "result": 0.5,
    }
    assert comparison["first"]["seconds_per_answer"]["mean"] == 10.0
    assert comparison["second"]["seconds_per_answer"]["mean"] == 2.0
    assert comparison["answers_changed"] == 1
    assert comparison["changed_case_ids"] == ["2"]
    assert main(["report", str(tmp_path / "a"), "--against", str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "answers changed: 1 of 3" in out and "provider default" in out


def test_comparison_refuses_runs_of_different_tasks(tmp_path, capsys):
    write_records(tmp_path / "a", [record("1", True, 0.9, True, True)])
    write_records(
        tmp_path / "b", [record("1", True, 0.9, True, True) | {"task": "sentence-role"}]
    )
    assert main(["report", str(tmp_path / "a"), "--against", str(tmp_path / "b")]) == 3
    assert "different tasks" in capsys.readouterr().err


# ── local cases ──────────────────────────────────────────────────────────────

DRAFT = """Preamble about Apollo.

# Introduction

Apollo is a scheduler. It was built by Jane Doe. See the table.

| a | b |
| - | - |
| 1 | 2 |

## Methods

We ran it on 12 nodes. [TO FILL: add the node type]
"""


def prepare(tmp_path: Path, *extra: str, name: str = "draft.md") -> tuple[int, Path]:
    source = tmp_path / name
    if not source.exists():
        source.write_text(DRAFT, encoding="utf-8")
    out = tmp_path / "local"
    code = main(
        ["prepare", str(source), "--task", "sentence-role", "-o", str(out), *extra]
    )
    return code, out


def test_prepare_writes_unlabelled_cases_and_a_labels_file(tmp_path, capsys):
    code, out = prepare(tmp_path, "--cases", "100")
    assert code == 0
    cases = [
        json.loads(line) for line in (out / "cases.jsonl").read_text().splitlines()
    ]
    sentences = {c["state"].split("SENTENCE:\n")[1] for c in cases}
    assert sentences == {
        "Preamble about Apollo.",
        "Apollo is a scheduler.",
        "It was built by Jane Doe.",
        "See the table.",
        "We ran it on 12 nodes.",
    }  # table rows and the placeholder are not sentences the site asks about
    assert all(c["label"] is None for c in cases)
    assert any(c["state"].startswith("SECTION:\nApollo is a scheduler.") for c in cases)
    lines = (out / "labels.tsv").read_text().splitlines()
    assert lines[0].startswith("#")
    for label in ("background", "method", "result", "interpretation"):
        assert label in lines[0]
    assert all(line.split("\t")[2:] == [""] for line in lines[1:])
    assert {line.split("\t")[0] for line in lines[1:]} == {c["id"] for c in cases}
    assert sorted(p.name for p in out.iterdir()) == ["cases.jsonl", "labels.tsv"]


def test_prepare_refuses_a_folder_that_holds_labelling_work(tmp_path, capsys):
    _, out = prepare(tmp_path)
    (out / "labels.tsv").write_text("filled by hand\n")
    code, _ = prepare(tmp_path)
    assert code == 3
    assert (out / "labels.tsv").read_text() == "filled by hand\n"


def test_prepare_uses_the_production_sentence_function():
    from andamentum.core.questions.bench.tasks import resolve

    task = get_task("sentence-role")
    assert task.sentences_ref and task.sentence_splitter() is resolve(
        task.sentences_ref
    )
    body = "One. Two [[f1]] three. Four?"
    assert task.sentence_splitter()(body) == ["One.", "Two three.", "Four?"]


def test_prepare_sample_is_fixed_and_limited(tmp_path):
    _, out = prepare(tmp_path, "--cases", "2")
    first = (out / "cases.jsonl").read_text()
    assert len(first.splitlines()) == 2
    shutil.rmtree(out)
    prepare(tmp_path, "--cases", "2")
    assert (out / "cases.jsonl").read_text() == first


def test_prepare_refuses_a_task_with_no_draft_sentences(tmp_path):
    source = tmp_path / "d.md"
    source.write_text(DRAFT)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "prepare",
                str(source),
                "--task",
                "yes-no-test",
                "-o",
                str(tmp_path / "o"),
            ]
        )
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_prepare_unreadable_source_is_exit_3(tmp_path, capsys):
    assert (
        main(
            [
                "prepare",
                str(tmp_path / "gone.md"),
                "--task",
                "sentence-role",
                "-o",
                str(tmp_path / "o"),
            ]
        )
        == 3
    )
    assert capsys.readouterr().err.startswith("error: ")


def test_other_formats_go_through_harvest(tmp_path, monkeypatch):
    from andamentum.core.questions.bench import prepare as prepare_mod

    async def fake_extract(path):
        return "# T\n\nWe ran a trial."

    monkeypatch.setattr("andamentum.harvest.extract", fake_extract)
    assert prepare_mod.read_source(tmp_path / "x.docx") == "# T\n\nWe ran a trial."


def test_run_refuses_unlabelled_cases(tmp_path, settings_seen, capsys):
    _, folder = prepare(tmp_path, "--cases", "3")
    code = main(
        [
            "run",
            "--task",
            "sentence-role",
            "--cases",
            str(folder),
            "-o",
            str(tmp_path / "r"),
            "--model",
            "m",
        ]
    )
    assert code == 3
    assert "no label" in capsys.readouterr().err and settings_seen == []


def fill(folder: Path, label: str, *, only: int | None = None) -> None:
    lines = (folder / "labels.tsv").read_text().splitlines()
    out = [lines[0]]
    for n, line in enumerate(lines[1:]):
        cells = line.split("\t")
        cells[2] = label if only is None or n < only else ""
        out.append("\t".join(cells))
    (folder / "labels.tsv").write_text("\n".join(out) + "\n")


async def test_run_reads_labels_from_a_filled_labels_file(tmp_path, settings_seen):
    _, folder = prepare(tmp_path, "--cases", "3")
    fill(folder, "method")
    await run_task(
        get_task("sentence-role"), cases_dir=folder, out=tmp_path / "r", model="m"
    )
    records = read_records(tmp_path / "r/records.jsonl")
    assert len(records) == 3 and {r["label"] for r in records} == {"method"}


async def test_run_refuses_a_partly_filled_labels_file(tmp_path, settings_seen):
    from andamentum.core.questions.bench.run import CasesUnreadable

    _, folder = prepare(tmp_path, "--cases", "3")
    fill(folder, "method", only=2)
    with pytest.raises(CasesUnreadable, match="1 of 3 cases have no label"):
        await run_task(
            get_task("sentence-role"), cases_dir=folder, out=tmp_path / "r", model="m"
        )


def test_run_names_the_line_of_an_unknown_label(tmp_path, capsys, settings_seen):
    _, folder = prepare(tmp_path, "--cases", "3")
    fill(folder, "methd")
    code = main(
        [
            "run",
            "--task",
            "sentence-role",
            "--cases",
            str(folder),
            "-o",
            str(tmp_path / "r"),
            "--model",
            "m",
        ]
    )
    err = capsys.readouterr().err
    assert code == 3 and "labels.tsv line 2" in err and "unknown label 'methd'" in err
    assert settings_seen == []


def test_help_lists_prepare_and_thinking():
    parser = build_parser()
    assert "prepare my-draft.md" in parser.format_help()
    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])
    assert exc.value.code == 0


def test_thinking_level_is_refused_for_a_model_that_would_ignore_it():
    from andamentum.core.questions.bench.run import thinking_settings
    from andamentum.core.questions.errors import QuestionError

    assert thinking_settings("low", model="ollama:apollo") == {
        "openai_reasoning_effort": "low"
    }
    assert thinking_settings(None, model="anthropic:apollo") is None
    with pytest.raises(QuestionError, match="would ignore it"):
        thinking_settings("low", model="anthropic:apollo")


def _shadow_line(p_true, value, *, paired=True):
    return json.dumps(
        {
            "question": "finding_borne_out",
            "shadow": True,
            "p_true": p_true,
            "value": value,
            "paired": paired,
            "escalation": "too_large" if p_true is None else "band",
        }
    )


def test_shadow_report_counts_agreement_with_the_llm(tmp_path, capsys):
    path = tmp_path / "shadow.jsonl"
    path.write_text(
        "\n".join(
            [
                _shadow_line(0.95, True),
                _shadow_line(0.85, False),
                _shadow_line(0.30, False),
                _shadow_line(0.70, None, paired=False),
                _shadow_line(None, True),
            ]
        )
        + "\n"
    )
    assert main(["shadow", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["records"], report["paired"], report["unpaired"]) == (5, 3, 1)
    assert report["too_large"] == 1
    assert report["agreement"] == pytest.approx(2 / 3)
    at_08 = next(b for b in report["bounds"] if b["accept_yes"] == 0.8)
    assert (at_08["accepted"], at_08["paired"], at_08["llm_no"]) == (2, 2, 1)
    assert main(["shadow", str(path)]) == 0
    assert "not accuracy" in capsys.readouterr().out


def test_shadow_report_refuses_a_missing_or_foreign_file(tmp_path, capsys):
    assert main(["shadow", str(tmp_path / "none.jsonl")]) == 3
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"task": "yes-no-test"}) + "\n")
    assert main(["shadow", str(other)]) == 3
    assert "error:" in capsys.readouterr().err
