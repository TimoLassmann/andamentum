"""``--decision-model`` on the whetstone CLI."""

from __future__ import annotations

from unittest import mock

import pytest

from andamentum.core.decisions import DecisionModel, DecisionModelUnavailable
from andamentum.whetstone import cli as cli_mod

BASE = ["draft.md", "--model", "stub:none", "--out", "review.md"]


def _args(argv: list[str]):
    return cli_mod.build_parser().parse_args(
        argv if argv[0] in cli_mod._COMMANDS else ["review", *argv]
    )


def _validate(argv: list[str]) -> None:
    cli_mod._validate_args(_args(argv))


def test_the_flag_defaults_to_off() -> None:
    assert _args(BASE).decision_model is None


def test_review_and_checklist_accept_a_decision_model() -> None:
    _validate([*BASE, "--decision-model", "nimble:9b"])
    _validate(["checklist", *BASE, "--decision-model", "nimble:9b"])


def test_panel_refuses_a_decision_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _validate(
            [
                "panel",
                *BASE,
                "--i-am-the-author",
                "--decision-model",
                "nimble:9b",
            ]
        )
    assert exc.value.code == 2
    assert "unrecognized arguments: --decision-model" in capsys.readouterr().err


def test_an_explicit_document_type_leaves_nothing_to_decide(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _validate([*BASE, "--document-type", "essay", "--decision-model", "nimble:9b"])
    assert exc.value.code == 2
    assert "already settles" in capsys.readouterr().err


async def test_an_unavailable_decision_model_stops_the_run_before_any_review(
    capsys: pytest.CaptureFixture[str],
) -> None:
    document = mock.Mock(warnings=[])
    review = mock.AsyncMock()
    unavailable = DecisionModelUnavailable("run: ollama pull nimble:9b")
    with (
        mock.patch(
            "andamentum.whetstone.reviewed_document.open_source",
            mock.AsyncMock(return_value=document),
        ),
        mock.patch.object(
            DecisionModel, "open", mock.AsyncMock(side_effect=unavailable)
        ),
        mock.patch.object(cli_mod, "_review_and_write", review),
    ):
        with pytest.raises(SystemExit) as exc:
            await cli_mod._run(
                _args([*BASE, "--decision-model", "nimble:9b"]), mock.Mock()
            )
    assert exc.value.code == 2
    assert "ollama pull nimble:9b" in capsys.readouterr().err
    review.assert_not_called()
    document.cleanup.assert_called_once()


async def test_the_opened_handle_reaches_the_review_and_is_closed() -> None:
    document = mock.Mock(warnings=[])
    handle = mock.Mock(aclose=mock.AsyncMock())
    review = mock.AsyncMock()
    with (
        mock.patch(
            "andamentum.whetstone.reviewed_document.open_source",
            mock.AsyncMock(return_value=document),
        ),
        mock.patch.object(DecisionModel, "open", mock.AsyncMock(return_value=handle)),
        mock.patch.object(cli_mod, "_review_and_write", review),
    ):
        await cli_mod._run(_args([*BASE, "--decision-model", "nimble:9b"]), mock.Mock())
    assert review.call_args.kwargs["decision_model"] is handle
    handle.aclose.assert_awaited_once()
    document.cleanup.assert_called_once()


async def test_without_the_flag_no_handle_is_opened() -> None:
    document = mock.Mock(warnings=[])
    review = mock.AsyncMock()
    opener = mock.AsyncMock()
    with (
        mock.patch(
            "andamentum.whetstone.reviewed_document.open_source",
            mock.AsyncMock(return_value=document),
        ),
        mock.patch.object(DecisionModel, "open", opener),
        mock.patch.object(cli_mod, "_review_and_write", review),
    ):
        await cli_mod._run(_args(BASE), mock.Mock())
    opener.assert_not_called()
    assert review.call_args.kwargs["decision_model"] is None


async def test_the_reference_check_of_a_review_gets_the_decision_model() -> None:
    handle = mock.Mock()
    check = mock.AsyncMock(return_value="report")
    with mock.patch("andamentum.whetstone.references_check.check_open_document", check):
        got = await cli_mod._check_references(
            _args(BASE), mock.Mock(), mock.Mock(), decision_model=handle
        )
    assert got == "report"
    assert check.call_args.kwargs["decision_model"] is handle


async def test_the_citations_check_of_revise_gets_the_decision_model() -> None:
    from andamentum.whetstone.revise.references import check_references_clean

    handle = mock.Mock()
    report = mock.Mock(found_list=False, style=None)
    check = mock.AsyncMock(return_value=report)
    document = mock.Mock(text="t", sections=[], docx_path=None)
    with (
        mock.patch("andamentum.references.check_references", check),
        mock.patch(
            "andamentum.whetstone.docx.citation_hints.citation_hints", return_value=[]
        ),
    ):
        got = await check_references_clean(
            document, model="stub:none", decision_model=handle
        )
    assert got.unresolvable is not None
    assert check.call_args.kwargs["decision_model"] is handle


async def test_the_revise_loop_hands_the_decision_model_to_the_citations_check() -> (
    None
):
    from andamentum.whetstone.revise import RevisionSpec, loop
    from andamentum.whetstone.revise.references import ReferenceCheckReport

    handle = mock.Mock()
    check = mock.AsyncMock(
        return_value=ReferenceCheckReport(
            satisfied=False, reason="", unresolvable="no list"
        )
    )
    document = mock.Mock(text="t")
    with mock.patch.object(loop, "check_references_clean", check):
        result = await loop.revise_document(
            document,
            spec=RevisionSpec(check="citations"),
            model="stub:none",
            confirm_own_draft=True,
            decision_model=handle,
        )
    assert result.stopped_reason == "unresolvable"
    assert check.call_args.kwargs["decision_model"] is handle


async def test_a_measured_decision_model_is_not_given_to_the_reference_check() -> None:
    args = _args([*BASE, "--document-type", "essay", "--decision-model", "n:9b",
                  "--decision-record", "rec.jsonl"])
    check = mock.AsyncMock(return_value="report")
    with mock.patch("andamentum.whetstone.references_check.check_open_document", check):
        await cli_mod._check_references(
            args, mock.Mock(), mock.Mock(), decision_model=mock.Mock()
        )
    assert check.call_args.kwargs["decision_model"] is None


def test_the_refusal_names_decision_record_only_for_review(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        _validate(["revise", "draft.md", "--model", "m", "--out", "r.md",
                   "--until-clean", "structure", "--document-type", "essay",
                   "--decision-model", "n:9b"])
    assert "--decision-record" not in capsys.readouterr().err
