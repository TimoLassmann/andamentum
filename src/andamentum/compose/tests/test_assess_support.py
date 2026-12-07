"""The grounding step of a check pass: when it runs, and whether it asks for support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from andamentum.compose import assess as assess_module
from andamentum.compose.assess import assess
from andamentum.compose.bundle import Bundle
from andamentum.compose.checks.critic import CriticResult
from andamentum.compose.checks.reader import ReaderResult
from andamentum.compose.genres import genre_for
from andamentum.compose.log import ActionLog
from andamentum.compose.schemas import CheckResult, Roles
from andamentum.compose.tests._stub import make_brief


def _stub_checks(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace grounding, reader and critic; return what grounding was called with."""
    seen: list[dict[str, Any]] = []

    async def grounding(sections: Any, **kw: Any) -> list[CheckResult]:
        seen.append(kw)
        return []

    async def reader(text: str, **kw: Any) -> ReaderResult:
        return ReaderResult(
            check=CheckResult(name="reader", passed=True, details=[]),
            misses=[],
            correct=0,
            total=0,
        )

    async def critic(bundle: Any, **kw: Any) -> CriticResult:
        return CriticResult(
            check=CheckResult(name="critic", passed=True, details=[]),
            items=[],
            major=0,
            moderate=0,
            review_path=Path("review.json"),
        )

    monkeypatch.setattr(assess_module, "check_grounding", grounding)
    monkeypatch.setattr(assess_module, "reader_test", reader)
    monkeypatch.setattr(assess_module, "run_critic", critic)
    return seen


async def _assess(tmp_path: Path, *, genre: str, facts: list[Any]) -> None:
    bundle = Bundle.create(tmp_path / "doc.compose", title="Apollo pilot")
    bundle.add_section(title="Body", body="Sales doubled in Perth.", status="drafted")
    await assess(
        bundle,
        brief=make_brief(genre=genre),
        genre=genre_for(genre),
        outline=None,
        facts=facts,
        sources=[],
        roles=Roles.all("test:model"),
        log=ActionLog(bundle.path),
        round_no=1,
        grounding_cache={},
        review=True,
    )


@pytest.mark.parametrize(
    ("genre", "support"),
    [("article", True), ("report", True), ("grant", True), ("email", False)],
)
async def test_a_genre_that_cites_is_checked_for_support_even_without_facts(
    tmp_path, monkeypatch, genre, support
):
    seen = _stub_checks(monkeypatch)
    await _assess(tmp_path, genre=genre, facts=[])
    if support:
        assert [kw["require_support"] for kw in seen] == [True]
    else:
        assert seen == []  # no facts and the genre does not cite: nothing to ground


async def test_a_genre_that_does_not_cite_still_grounds_what_it_cites(
    tmp_path, monkeypatch
):
    from andamentum.compose.schemas import Fact

    seen = _stub_checks(monkeypatch)
    fact = Fact(id="f1", source_id="src1", statement="s", quote="q", start=0, end=1)
    await _assess(tmp_path, genre="email", facts=[fact])
    assert [kw["require_support"] for kw in seen] == [False]
