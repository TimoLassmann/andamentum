"""Operating a page: the model's actions, the rules of a visit, and the step of
the loop that uses it. The tab and the model are stand-ins: no browser, no Ollama
and no network. (The real Chrome is in ``test_browser_container_live.py``.)"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest

from andamentum.core import fetch_gate, url_safety

from ..engine import research
from ..read import CONTROLS_INSTRUCTION
from ..sources import SourceConfig, browser_fetch, page_agent
from ..sources.base import SourceError
from ..sources.page_agent import OperatedPage, PageModel, PageModelError, operate
from ..store import ResearchStore
from ..types import Budget, Mode, ResearchResult
from .engine_world import SUBQ_APOLLO, World, respond
from .llm_stub import ScriptedLLM

FORM = "https://tides.example/find"
SHOWN = "https://tides.example/find?harbour=northport"


class Tab:
    """A tab whose page changes when Enter is pressed."""

    def __init__(
        self, *, lands_on: str = SHOWN, text: str = "Northport: 4.2 m"
    ) -> None:
        self.href = "about:blank"
        self.text = "Choose a harbour."
        self.lands_on = lands_on
        self.after = text
        self.sent: list[tuple[str, dict[str, object]]] = []

    async def navigate(self, url: str) -> None:
        self.href = url

    async def call(self, method: str, **params: object) -> dict[str, object]:
        self.sent.append((method, params))
        if params.get("key") == "Enter" and params.get("type") == "keyDown":
            self.href, self.text = self.lands_on, self.after
        return {"data": "c2hvdA=="} if method == "Page.captureScreenshot" else {}

    async def evaluate(self, script: str) -> object:
        if script == "document.readyState":
            return "complete"
        if script == "location.href":
            return self.href
        if script == browser_fetch._READ_SCRIPT:
            return json.dumps(
                {"href": self.href, "title": "Tide finder", "text": self.text}
            )
        return None


def say(**arguments: object) -> dict[str, object]:
    call = json.dumps({"name": "computer_use", "arguments": arguments})
    return {"content": f"I act.\n<tool_call>\n{call}\n</tool_call>"}


FILL_IN = [
    say(action="left_click", coordinate=[500, 250]),
    say(action="type", text="Northport\n"),
    say(action="terminate", answer="4.2 m"),
]


class Molmo:
    """An Ollama server whose page model says *messages* in turn, the last one
    again and again."""

    def __init__(
        self,
        messages: list[dict[str, object]],
        *,
        status: int = 200,
        capabilities: tuple[str, ...] = ("completion", "vision"),
    ) -> None:
        self.messages = messages
        self.status = status
        self.capabilities = capabilities
        self.requests: list[dict[str, object]] = []
        self.model = PageModel(
            "ollama:molmoweb2", transport=httpx.MockTransport(self._answer)
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(
                self.status, json={"capabilities": list(self.capabilities)}
            )
        self.requests.append(json.loads(request.content))
        place = min(len(self.requests), len(self.messages)) - 1
        return httpx.Response(200, json={"message": self.messages[place]})


@pytest.fixture
def tab(monkeypatch: pytest.MonkeyPatch) -> Tab:
    fake = Tab()

    @asynccontextmanager
    async def isolated(_cdp_url: str) -> AsyncIterator[Tab]:
        yield fake

    monkeypatch.setattr(page_agent, "isolated_page", isolated)
    monkeypatch.setattr(page_agent, "SETTLE_INTERVAL_S", 0.0)
    monkeypatch.setattr(url_safety, "is_safe_url", lambda url, **_kw: (True, ""))
    monkeypatch.setattr(
        "andamentum.references.http.is_safe_url", lambda url, **_kw: (True, "")
    )
    fetch_gate._robots_cache_clear()
    return fake


async def visit(
    molmo: Molmo,
    *,
    refused: str = "",
    stop: Callable[[], bool] = lambda: False,
) -> OperatedPage:
    async def allowed(url: str) -> None:
        if refused and refused in url:
            raise SourceError("web", "robots.txt disallows it", kind="refused")

    gate = asyncio.Semaphore(1)
    return await operate(
        "http://chrome.test",
        FORM,
        goal="How high is the tide at Northport?",
        model=molmo.model,
        allowed=allowed,
        slot=lambda: gate,
        stop=stop,
    )


async def test_the_model_fills_in_the_form_and_the_page_it_ends_on_is_returned(
    tab: Tab,
) -> None:
    molmo = Molmo(FILL_IN)
    ended = await visit(molmo)
    assert (ended.page.href, ended.page.text) == (SHOWN, "Northport: 4.2 m")
    assert ended.stop == "done" and ended.answer == "4.2 m" and len(ended.steps) == 3
    pressed = [p for m, p in tab.sent if p.get("type") == "mousePressed"]
    assert [(p["x"], p["y"]) for p in pressed] == [(640, 180)]  # of 1280 x 720
    assert ("Input.insertText", {"text": "Northport"}) in tab.sent


async def test_only_the_newest_turn_carries_a_screenshot(tab: Tab) -> None:
    molmo = Molmo(FILL_IN)
    await visit(molmo)
    last = molmo.requests[-1]["messages"]
    assert isinstance(last, list)
    assert last[0] == {"role": "system", "content": "molmoweb"}
    assert last[1]["content"] == "How high is the tide at Northport?"
    assert [("images" in m) for m in last] == [False] * (len(last) - 1) + [True]
    assert last[-1]["content"].startswith(f"Current URL: {SHOWN}\nI typed")


async def test_a_call_the_server_read_itself_is_the_same_action(tab: Tab) -> None:
    arguments = {"action": "terminate", "answer": "none"}
    molmo = Molmo(
        [{"content": "", "tool_calls": [{"function": {"arguments": arguments}}]}]
    )
    ended = await visit(molmo)
    assert ended.stop == "done" and ended.answer == "none"


async def test_a_visit_ends_at_the_step_cap(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(page_agent, "MAX_STEPS", 4)
    molmo = Molmo([say(action="scroll", pixels=-500)])
    ended = await visit(molmo)
    assert ended.stop == "steps" and len(molmo.requests) == 4
    assert ended.page.href == FORM


async def test_a_spent_bound_ends_the_visit_before_the_next_model_call(
    tab: Tab,
) -> None:
    molmo = Molmo(FILL_IN)
    ended = await visit(molmo, stop=lambda: len(molmo.requests) >= 1)
    assert ended.stop == "stopped" and len(molmo.requests) == 1


async def test_landing_on_a_refused_address_ends_the_visit(tab: Tab) -> None:
    with pytest.raises(SourceError) as caught:
        await visit(Molmo(FILL_IN), refused="harbour=")
    assert caught.value.kind == "refused"


@pytest.mark.parametrize(
    ("action", "told"),
    [
        ({"action": "visit_url", "url": "https://private.example/x"}, "is refused"),
        (
            {"action": "visit_url", "url": "https://www.bing.com/search?q=a"},
            "searching",
        ),
        ({"action": "visit_url", "url": "tide northport"}, "searching"),
        ({"action": "left_click", "coordinate": "here"}, "not a coordinate"),
        ({"action": "type"}, "failed"),
        ({"action": "key", "keys": "Hyper"}, "unknown key"),
        ({"action": "juggle"}, "unknown action"),
        ({}, "did not contain a valid tool call"),
    ],
)
async def test_an_action_that_cannot_be_done_is_told_to_the_model(
    tab: Tab, action: dict[str, object], told: str
) -> None:
    molmo = Molmo([say(**action), say(action="terminate", answer="")])
    ended = await visit(molmo, refused="private.example")
    messages = molmo.requests[1]["messages"]
    assert isinstance(messages, list) and told in messages[-1]["content"]
    assert ended.page.href == FORM  # the tab did not move


async def test_a_page_that_hangs_is_a_transport_error(
    tab: Tab, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(page_agent, "ACTION_TIMEOUT_S", 0.02)
    monkeypatch.setattr(page_agent, "WAIT_ACTION_S", 5.0)
    with pytest.raises(SourceError) as caught:
        await visit(Molmo([say(action="wait")]))
    assert caught.value.kind == "transport"


@pytest.mark.parametrize("name", ["openai:gpt", "molmoweb2", "ollama:"])
def test_a_page_model_is_an_ollama_model(name: str) -> None:
    with pytest.raises(ValueError, match="ollama:NAME"):
        PageModel(name)


async def test_the_check_names_the_fix() -> None:
    with pytest.raises(PageModelError, match="ollama pull molmoweb2"):
        await Molmo([], status=404).model.check()
    with pytest.raises(PageModelError, match="cannot read a screenshot"):
        await Molmo([], capabilities=("completion",)).model.check()
    await Molmo([]).model.check()


# -- in the loop ------------------------------------------------------------------

APOLLO_ANSWER = "The Apollo cache cut median latency to 48 ms at Northport."


def reader(*, marks: bool, settled_by: str = "48 ms") -> ScriptedLLM:
    """The world's model, except: with *marks* it calls each web page a page to
    operate, and the Apollo question is answered only by *settled_by*."""

    def answer(instructions: str, prompt: str) -> dict[str, object]:
        fields = respond(instructions, prompt)
        if instructions.endswith(CONTROLS_INSTRUCTION):
            fields = {**fields, "behind_control": marks and "apollo" in prompt.lower()}
        if instructions.startswith("You judge") and SUBQ_APOLLO in prompt:
            done = settled_by in prompt
            fields = {
                **fields,
                "answered": done,
                "confidence": "high" if done else "low",
            }
        return fields

    return ScriptedLLM(answer)


async def run(
    llm: ScriptedLLM,
    *,
    page_model: PageModel | None,
    world: World | None = None,
    mode: Mode = "web",
    rounds: int = 1,
) -> ResearchResult:
    store = ResearchStore.in_memory()
    return await research(
        "How do the Apollo cache and SaltLog logging affect request latency?",
        mode=mode,
        model=llm.model,
        page_model=page_model,
        store=store,
        budget=Budget(max_rounds=rounds),
        sources=SourceConfig(browser=True, scholarly=("openalex",)),
        source_client=(world or World()).client(store),
    )


def visits(result: ResearchResult) -> list[dict[str, object]]:
    return [dict(e.data) for e in result.log.events if e.event == "page_operated"]


async def test_an_open_question_is_answered_from_the_operated_page(
    tab: Tab, world_chrome: None
) -> None:
    tab.after = APOLLO_ANSWER
    result = await run(reader(marks=True), page_model=Molmo(FILL_IN).model)

    (visit_,) = visits(result)  # one page a round, then the question was answered
    assert visit_["final_url"] == SHOWN and visit_["stop"] == "done"
    assert result.stats.pages_operated == 1 and result.stop_reason == "answered"
    (found,) = [f for f in result.findings if "48 ms" in f.claim]
    assert found.quote_verified and found.quote in APOLLO_ANSWER
    assert {w.work_id: w.url for w in result.works}[found.work_id] == SHOWN


async def test_the_page_models_own_answer_is_never_evidence(
    tab: Tab, world_chrome: None
) -> None:
    tab.after = "Northport has a harbour."
    lie = say(action="terminate", answer="The Apollo cache takes 999 ms")
    result = await run(reader(marks=True), page_model=Molmo([*FILL_IN[:2], lie]).model)
    assert visits(result)[0]["model_answer"] == "The Apollo cache takes 999 ms"
    assert "999" not in result.report_markdown
    assert not any("999" in f.claim for f in result.findings)
    assert result.stop_reason == "rounds"


async def test_an_answered_question_and_an_unmarked_page_need_no_visit(
    tab: Tab, world_chrome: None
) -> None:
    answered = reader(marks=True, settled_by="120 ms")  # on a page read in round 1
    assert visits(await run(answered, page_model=Molmo(FILL_IN).model)) == []
    unmarked = await run(reader(marks=False), page_model=Molmo(FILL_IN).model)
    assert visits(unmarked) == [] and unmarked.stop_reason == "rounds"


async def test_each_page_is_operated_once(tab: Tab, world_chrome: None) -> None:
    tab.after = "Northport has a harbour."
    result = await run(reader(marks=True), page_model=Molmo(FILL_IN).model, rounds=5)
    pages = [v["url"] for v in visits(result)]
    assert len(pages) == len(set(pages)) == 4  # all the world's web pages, once each


async def test_without_a_page_model_the_notes_call_is_unchanged(
    tab: Tab, world_chrome: None
) -> None:
    llm = reader(marks=True)
    result = await run(llm, page_model=None)
    assert visits(result) == [] and tab.sent == []
    assert not any(CONTROLS_INSTRUCTION in i for i, _ in llm.calls)


async def test_a_page_model_that_fails_degrades_the_run(
    tab: Tab, world_chrome: None
) -> None:
    broken = Molmo([{"content": ""}])
    broken.messages = [None]  # type: ignore[list-item]
    result = await run(reader(marks=True), page_model=broken.model)
    assert visits(result)[0]["stop"] == "failed"
    assert any("operating https://apollo-docs.example" in d for d in result.degraded)
    assert result.report_markdown


async def test_a_page_robots_txt_forbids_is_not_read_after_a_click(
    tab: Tab, world_chrome: None
) -> None:
    class Closed(World):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if str(request.url) == "https://tides.example/robots.txt":
                return httpx.Response(200, text="User-agent: *\nDisallow: /find")
            return super().handler(request)

    tab.after = APOLLO_ANSWER
    result = await run(
        reader(marks=True), page_model=Molmo(FILL_IN).model, world=Closed()
    )
    assert visits(result)[0]["stop"] == "failed"
    assert "robots" in str(visits(result)[0]["error"])
    assert not any("48 ms" in f.claim for f in result.findings)
    assert result.degraded == []  # the gate working is not a broken source


async def test_a_missing_page_model_stops_the_run_before_any_call(
    world_chrome: None,
) -> None:
    llm = reader(marks=True)
    with pytest.raises(PageModelError, match="ollama pull"):
        await run(llm, page_model=Molmo([], status=404).model)
    assert llm.calls == []


async def test_a_page_model_needs_a_web_mode() -> None:
    with pytest.raises(ValueError, match="'web' or 'both'"):
        await run(reader(marks=True), page_model=Molmo([]).model, mode="scholarly")
