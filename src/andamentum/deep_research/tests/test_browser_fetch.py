"""Reading a page through Chrome over CDP: the tab session, the settle wait, the
bot-check and SSRF guards. The Chrome is a stub: no browser, no socket, no
network."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import websockets

from andamentum.core import url_safety

from ..browser import cdp
from ..sources import browser_fetch
from ..sources.base import SourceError
from ..sources.browser_fetch import BrowserPage, browser_page_text, looks_like_bot_check

CDP = "http://127.0.0.1:9222"
URL = "https://docs.example.net/apollo"
BODY = "Apollo lattices are sampled sparsely in practice. " * 12
LONG = BODY * 5  # over BOT_CHECK_MAX_CHARS: not a short page
BANNER = "We have updated our privacy policy. Please read the post. " * 8


class FakeChrome:
    """What the stub Chrome does: tabs, a socket per tab, a page to show."""

    def __init__(
        self,
        *,
        text: str = BODY,
        title: str = "Apollo",
        href: str = URL,
        frames: list[tuple[str, str]] | None = None,
        reading: object = None,
        socket_error: Exception | None = None,
        never_loads: bool = False,
        fail_on: str | None = None,
    ) -> None:
        self.never_loads = never_loads
        ready = "interactive" if never_loads else "complete"
        # What each look at the page sees, (text, readyState); the last one stays.
        self.readings: list[object] = [
            json.dumps({"href": href, "title": title, "text": shown, "ready": state})
            for shown, state in frames or [(text, ready)]
        ]
        if reading is not None:
            self.readings = [reading]
        self.socket_error = socket_error
        self.fail_on = fail_on
        self.methods: list[str] = []  # the tab's own commands (they carry a session)
        self.browser_calls: list[tuple[str, dict[str, object]]] = []
        self.contexts: list[str] = []
        self.disposed: list[str] = []
        self.opened: list[str] = []
        self.closed: list[str] = []
        self.navigated: list[str] = []

    # -- the HTTP side (/json/version) --

    def http(self, **_kwargs: object) -> FakeHttp:
        return FakeHttp(self)

    # -- the websocket side --

    def connect(self, ws_url: str, **_kwargs: object) -> FakeSocket:
        if self.socket_error is not None:
            raise self.socket_error
        return FakeSocket(self)


class FakeResponse:
    def __init__(self, data: object) -> None:
        self._data = data

    def json(self) -> object:
        return self._data


class FakeHttp:
    def __init__(self, chrome: FakeChrome) -> None:
        self.chrome = chrome

    async def __aenter__(self) -> FakeHttp:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def get(self, url: str) -> FakeResponse:
        assert url.endswith("/json/version")
        return FakeResponse({"webSocketDebuggerUrl": "ws://stub/browser"})


class FakeSocket:
    def __init__(self, chrome: FakeChrome) -> None:
        self.chrome = chrome
        self.inbox: list[str] = []

    async def __aenter__(self) -> FakeSocket:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def send(self, raw: str) -> None:
        message = json.loads(raw)
        method, params = message["method"], message["params"]
        chrome = self.chrome
        if "sessionId" not in message:
            chrome.browser_calls.append((method, params))
            result: dict[str, object] = {}
            if method == "Target.createBrowserContext":
                chrome.contexts.append(f"ctx{len(chrome.contexts) + 1}")
                result = {"browserContextId": chrome.contexts[-1]}
            elif method == "Target.createTarget":
                chrome.opened.append(f"tab{len(chrome.opened) + 1}")
                result = {"targetId": chrome.opened[-1]}
            elif method == "Target.attachToTarget":
                result = {"sessionId": "s1"}
            elif method == "Target.closeTarget":
                chrome.closed.append(params["targetId"])
            elif method == "Target.disposeBrowserContext":
                chrome.disposed.append(params["browserContextId"])
            self.inbox.append(json.dumps({"id": message["id"], "result": result}))
            return
        assert message["sessionId"] == "s1"
        self.chrome.methods.append(method)
        if method == self.chrome.fail_on:
            self.inbox.append(
                json.dumps({"id": message["id"], "error": {"message": "boom"}})
            )
            return
        value: object = None
        if method == "Page.navigate":
            self.chrome.navigated.append(params["url"])
        if method == "Runtime.evaluate":
            readings = self.chrome.readings
            value = readings.pop(0) if len(readings) > 1 else readings[0]
        result = {"result": {"value": value}} if method == "Runtime.evaluate" else {}
        self.inbox.append(json.dumps({"id": message["id"], "result": result}))
        if method == "Page.navigate" and not self.chrome.never_loads:
            self.inbox.append(
                json.dumps({"method": "Page.loadEventFired", "sessionId": "s1"})
            )

    async def recv(self) -> str:
        while not self.inbox:
            await asyncio.sleep(0.001)  # a page still loading sends nothing
        return self.inbox.pop(0)


def install(monkeypatch: pytest.MonkeyPatch, fake: FakeChrome) -> FakeChrome:
    monkeypatch.setattr(cdp.httpx, "AsyncClient", fake.http)
    monkeypatch.setattr(websockets, "connect", fake.connect)
    monkeypatch.setattr(browser_fetch, "POLL_INTERVAL_S", 0.0)
    monkeypatch.setattr(browser_fetch, "SHORT_QUIET_S", 0.0)
    monkeypatch.setattr(browser_fetch, "TEXT_WAIT_S", 0.2)
    monkeypatch.setattr(
        url_safety,
        "is_safe_url",
        lambda url, **_kw: (
            (False, "private address") if "internal.example" in url else (True, "")
        ),
    )
    return fake


async def test_the_page_text_is_read_when_it_stops_growing_and_the_tab_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    growing = [(LONG[:n], "complete") for n in (2100, 2500, len(LONG))]
    fake = install(monkeypatch, FakeChrome(frames=growing))
    page = await browser_page_text(CDP, URL)
    assert page == BrowserPage(href=URL, title="Apollo", text=LONG)
    assert fake.navigated == [URL]
    # enable, navigate, then looks until two agree
    assert fake.methods[:2] == ["Page.enable", "Page.navigate"]
    assert fake.methods[2:] == ["Runtime.evaluate"] * 4
    assert fake.opened == ["tab1"] and fake.closed == ["tab1"]


async def test_the_wait_for_the_text_to_stop_growing_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    growing = [("x" * n, "complete") for n in range(3000, 6000)]
    fake = install(monkeypatch, FakeChrome(frames=growing))
    monkeypatch.setattr(browser_fetch, "LOAD_WAIT_S", 0.0)
    monkeypatch.setattr(browser_fetch, "SETTLE_MAX_S", 0.0)
    page = await browser_page_text(CDP, URL)
    assert len(page.text) == 3000
    assert fake.methods.count("Runtime.evaluate") == 1


@pytest.mark.parametrize("first", ["", "Loading", BANNER])
async def test_a_page_whose_scripts_write_the_text_late_is_waited_for(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """Two equal looks at an empty page, or at its cookie banner, are not the page."""
    frames = [(first, "interactive")] * 5 + [(LONG, "complete")]
    install(monkeypatch, FakeChrome(frames=frames))
    monkeypatch.setattr(browser_fetch, "LOAD_WAIT_S", 0.0)
    assert (await browser_page_text(CDP, URL)).text == LONG


async def test_a_loaded_page_without_text_is_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(
        monkeypatch, FakeChrome(frames=[("", "complete")] * 5 + [(BODY, "complete")])
    )
    assert (await browser_page_text(CDP, URL)).text == BODY


async def test_a_short_text_must_stay_unchanged_for_the_quiet_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(
        monkeypatch,
        FakeChrome(frames=[(BANNER, "complete")] * 5 + [(LONG, "complete")]),
    )
    monkeypatch.setattr(browser_fetch, "SHORT_QUIET_S", 0.1)
    assert (await browser_page_text(CDP, URL)).text == LONG


async def test_a_page_that_stays_empty_ends_the_wait_with_no_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome(text=""))
    assert (await browser_page_text(CDP, URL)).text == ""
    assert fake.closed == ["tab1"]


async def test_a_bot_check_that_clears_its_own_wording_is_still_a_bot_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wording = "Please enable JS and disable any ad blocker"
    fake = install(
        monkeypatch, FakeChrome(frames=[(wording, "loading"), ("", "interactive")])
    )
    monkeypatch.setattr(browser_fetch, "LOAD_WAIT_S", 0.02)
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.reason == "bot check" and fake.closed == ["tab1"]


async def test_a_check_that_lets_the_browser_through_gives_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [("Just a moment...", "loading")] * 3 + [(LONG, "complete")]
    install(monkeypatch, FakeChrome(frames=frames))
    assert (await browser_page_text(CDP, URL)).text == LONG


async def test_a_short_bot_check_page_is_a_403_not_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(
        monkeypatch,
        FakeChrome(
            text="Checking your browser before accessing.", title="Just a moment..."
        ),
    )
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.kind == "http" and caught.value.status == 403
    assert caught.value.reason == "bot check"
    assert fake.closed == ["tab1"]


def test_bot_check_wording_in_a_long_page_is_just_a_page() -> None:
    long_page = BrowserPage(href=URL, title="Notes", text="We solved a captcha. " * 200)
    assert not looks_like_bot_check(long_page)
    for marker in browser_fetch.BOT_CHECK_MARKERS:
        short = BrowserPage(href=URL, title="", text=f"Please {marker.upper()} now.")
        assert looks_like_bot_check(short), marker
    assert not looks_like_bot_check(
        BrowserPage(href=URL, title="Apollo", text="Short.")
    )


async def test_a_final_address_that_fails_the_ssrf_check_discards_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome(href="http://internal.example/admin"))
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.kind == "refused" and "private address" in caught.value.reason
    assert fake.closed == ["tab1"]


async def test_no_chrome_is_a_transport_error_that_names_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(**_kwargs: object) -> object:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(cdp.httpx, "AsyncClient", refuse)
    with pytest.raises(SourceError, match="no Chrome answers") as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.kind == "transport"


async def test_a_socket_failure_is_a_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome(socket_error=OSError("connection reset")))
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert (
        caught.value.kind == "transport" and "connection reset" in caught.value.reason
    )
    assert caught.value.source == "web"
    assert fake.contexts == []


async def test_a_protocol_failure_is_a_transport_error_and_the_context_is_disposed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome(fail_on="Page.navigate"))
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.kind == "transport" and "boom" in caught.value.reason
    assert fake.closed == ["tab1"] and fake.disposed == ["ctx1"]


async def test_every_read_gets_a_new_context_with_downloads_denied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome())
    await browser_page_text(CDP, URL)
    await browser_page_text(CDP, URL)
    assert fake.contexts == ["ctx1", "ctx2"] and fake.disposed == ["ctx1", "ctx2"]
    denials = [
        params
        for method, params in fake.browser_calls
        if method == "Browser.setDownloadBehavior"
    ]
    assert denials == [
        {"behavior": "deny", "browserContextId": ctx, "eventsEnabled": False}
        for ctx in ("ctx1", "ctx2")
    ]
    created = [p for m, p in fake.browser_calls if m == "Target.createTarget"]
    assert [p["browserContextId"] for p in created] == ["ctx1", "ctx2"]


async def test_a_reading_that_is_not_the_scripts_json_is_a_parse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome(reading="not json"))
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.kind == "parse" and fake.closed == ["tab1"]


async def test_a_page_that_never_finishes_loading_is_read_as_it_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(monkeypatch, FakeChrome(never_loads=True))
    monkeypatch.setattr(browser_fetch, "LOAD_WAIT_S", 0.02)
    page = await browser_page_text(CDP, URL)
    assert page.text == BODY and fake.closed == ["tab1"]


async def test_a_bot_check_that_never_finishes_loading_is_told_apart_quickly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install(
        monkeypatch,
        FakeChrome(
            text="Checking your browser.", title="Just a moment...", never_loads=True
        ),
    )
    monkeypatch.setattr(browser_fetch, "LOAD_WAIT_S", 0.02)
    with pytest.raises(SourceError) as caught:
        await browser_page_text(CDP, URL)
    assert caught.value.reason == "bot check" and fake.closed == ["tab1"]
