"""Operate one page of the isolated Chrome with a web-agent model.

Some answers are on no page that can be fetched: they appear after a search box
is filled in, a filter is set or a tab is opened. ``operate`` gives such a page
and a question to MolmoWeb 2 (a vision model that sees a screenshot and answers
with one mouse or keyboard action), carries out each action in the Chrome, and
returns the page as it stands when the model stops.

The model only finds the page. Its own answer is kept for the log and is never
evidence: the engine takes notes from the returned text and checks every quote.

The messages follow the model's training format (github.com/allenai/molmoweb,
Apache-2.0): the system prompt ``molmoweb``, the goal as the first user turn, a
1280x720 screenshot with the newest user turn only, coordinates from 0 to 1000.

Rules of a visit:

- every new address the tab reaches is given to ``allowed``, which raises when
  the page must not be read; that ends the visit;
- it does not search the web: finding pages is the engine's job;
- at most ``MAX_STEPS`` actions.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

from andamentum.core.decisions import server_lock
from andamentum.core.embeddings import DEFAULT_OLLAMA_URL

from ..browser.cdp import CdpError, IsolatedPage, isolated_page
from ..errors import ResearchError
from .base import SourceError
from .browser_fetch import SOURCE, BrowserPage, read_tab

WIDTH, HEIGHT = 1280, 720
COORDINATE_SCALE = 1000
MAX_STEPS = 20
# The browser's part of one step (the action and the wait after it). The model's
# part has no limit: a local model that is busy is waited for.
ACTION_TIMEOUT_S = 30.0
SETTLE_INTERVAL_S = 0.4
SETTLE_TRIES = 12
WAIT_ACTION_S = 5.0
CONTEXT_TOKENS = 16_384
ANSWER_TOKENS = 1024

_SYSTEM = "molmoweb"
_NEXT = "Here is the next screenshot. Think about what to do next."
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_SEARCH_ENGINES = ("google.com", "bing.com", "duckduckgo.com")
# One tab is watched, so a link must not open another; an open dialog would stop
# every command to the tab.
_PAGE_SCRIPT = """(() => {
  window.open = (url) => { if (url) location.href = url; return window; };
  window.alert = () => undefined;
  window.confirm = () => false;
  window.prompt = () => null;
  document.addEventListener('click', (event) => {
    const link = event.target.closest && event.target.closest('a[target]');
    if (link) link.target = '_self';
  }, true);
})()"""
# Key name -> (CDP key, virtual key code, text it types).
_KEYS: Mapping[str, tuple[str, int, str]] = {
    "enter": ("Enter", 13, "\r"),
    "return": ("Enter", 13, "\r"),
    "tab": ("Tab", 9, ""),
    "escape": ("Escape", 27, ""),
    "esc": ("Escape", 27, ""),
    "backspace": ("Backspace", 8, ""),
    "delete": ("Delete", 46, ""),
    "space": (" ", 32, " "),
    "pageup": ("PageUp", 33, ""),
    "pagedown": ("PageDown", 34, ""),
    "end": ("End", 35, ""),
    "home": ("Home", 36, ""),
    "arrowleft": ("ArrowLeft", 37, ""),
    "arrowup": ("ArrowUp", 38, ""),
    "arrowright": ("ArrowRight", 39, ""),
    "arrowdown": ("ArrowDown", 40, ""),
}
_MODIFIERS = {"alt": 1, "control": 2, "ctrl": 2, "meta": 4, "cmd": 4, "shift": 8}
_CLICKS = {
    "left_click": ("left", 1, "clicked"),
    "right_click": ("right", 1, "right-clicked"),
    "double_click": ("left", 2, "double-clicked"),
    "triple_click": ("left", 3, "triple-clicked"),
}

Allowed = Callable[[str], Awaitable[None]]


class PageModelError(ResearchError):
    """The page model is missing or its server did not answer."""


class PageModel:
    """A web-agent model of the local Ollama server (``ollama:<name>``)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not model.startswith("ollama:") or model == "ollama:":
            raise ValueError(
                f"the page model must be an Ollama model (ollama:NAME), not {model!r}"
            )
        self.id = model
        self._name = model.removeprefix("ollama:")
        self._base_url = base_url
        self._transport = transport

    async def _post(self, path: str, body: dict[str, object]) -> dict[str, object]:
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                transport=self._transport,
                timeout=httpx.Timeout(None, connect=10.0),
            ) as http:
                response = await http.post(path, json=body)
            if response.status_code == 404:
                raise PageModelError(
                    f"the page model {self._name!r} is not installed on "
                    f"{self._base_url}; run: ollama pull {self._name}"
                )
            response.raise_for_status()
            answer = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise PageModelError(
                f"the page model {self._name!r} on {self._base_url} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(answer, dict):
            raise PageModelError(f"{self._base_url}{path} gave no JSON object")
        return answer

    async def check(self) -> None:
        """Raise ``PageModelError`` when the model is not installed or cannot see."""
        shown = await self._post("/api/show", {"model": self._name})
        capabilities = shown.get("capabilities")
        if isinstance(capabilities, list) and "vision" not in capabilities:
            raise PageModelError(
                f"the page model {self._name!r} cannot read a screenshot "
                f"(it declares {capabilities})"
            )

    async def next(self, messages: list[dict[str, object]]) -> dict[str, object]:
        """The model's next message. Holds the server's lock, so no other local
        call that takes the lock runs at the same time."""
        async with server_lock(self._base_url):
            answer = await self._post(
                "/api/chat",
                {
                    "model": self._name,
                    "messages": messages,
                    "think": False,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": ANSWER_TOKENS,
                        "num_ctx": CONTEXT_TOKENS,
                    },
                },
            )
        message = answer.get("message")
        if not isinstance(message, dict):
            raise PageModelError(f"the page model {self._name!r} gave no message")
        return message


@dataclass(frozen=True)
class OperatedPage:
    """How a visit ended: the page then shown, why it stopped (``done``: the
    model said so, ``steps``: the cap, ``stopped``: the caller's bound), the
    actions as ``address: action`` lines, and the model's own answer (for the
    log, never evidence)."""

    page: BrowserPage
    stop: str
    steps: list[str] = field(default_factory=list)
    answer: str = ""


def _action_of(message: Mapping[str, object]) -> tuple[dict[str, object], str]:
    """The action in *message* (``{}`` when there is none that can be read) and
    the message's text for the history."""
    text = str(message.get("content") or "")
    calls = message.get("tool_calls")
    found: object = None
    if isinstance(calls, list) and calls:  # the server read the call itself
        try:
            found = calls[0]["function"]["arguments"]
            if isinstance(found, str):
                found = json.loads(found)
        except (KeyError, TypeError, ValueError):
            found = None
        if isinstance(found, dict):
            call = json.dumps({"name": "computer_use", "arguments": found})
            text = f"{text}\n<tool_call>\n{call}\n</tool_call>".lstrip()
    elif match := _TOOL_CALL.search(text):
        try:
            call = json.loads(match.group(1))
        except ValueError:
            call = None
        found = call.get("arguments") if isinstance(call, dict) else None
    return (found if isinstance(found, dict) else {}), text


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"not a number: {value!r}")
    return float(value)


async def _press(page: IsolatedPage, chord: str) -> None:
    *held, last = [part.strip() for part in chord.split("+")]
    modifiers = 0
    for name in held:
        modifiers |= _MODIFIERS.get(name.lower(), 0)
    if last.lower() in _KEYS:
        key, code, text = _KEYS[last.lower()]
    elif len(last) == 1:
        key, code, text = last, ord(last.upper()), "" if modifiers & ~8 else last
    else:
        raise ValueError(f"unknown key {last!r}")
    # A synthetic ctrl+a selects nothing without the editing command.
    commands = ["selectAll"] if modifiers & 6 and key.lower() == "a" else []
    await page.call(
        "Input.dispatchKeyEvent",
        type="keyDown",
        key=key,
        windowsVirtualKeyCode=code,
        modifiers=modifiers,
        text=text,
        commands=commands,
    )
    await page.call(
        "Input.dispatchKeyEvent",
        type="keyUp",
        key=key,
        windowsVirtualKeyCode=code,
        modifiers=modifiers,
    )


def _address(url: str) -> str:
    """*url* as an address to open; ``ValueError`` for a web search."""
    url = url.strip()
    if " " in url or "." not in url:
        raise ValueError("searching the web is not possible here; use this page")
    full = url if "://" in url else f"https://{url}"
    host = urlparse(full).hostname or ""
    if any(host == e or host.endswith(f".{e}") for e in _SEARCH_ENGINES):
        raise ValueError("searching the web is not possible here; use this page")
    return full


async def _act(
    page: IsolatedPage, action: Mapping[str, object], *, allowed: Allowed
) -> str:
    """Carry out *action*; the line that tells the model what happened."""
    name = str(action.get("action", ""))
    if name in _CLICKS:
        button, count, verb = _CLICKS[name]
        point = action["coordinate"]
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"not a coordinate: {point!r}")
        x = round(_number(point[0]) / COORDINATE_SCALE * WIDTH)
        y = round(_number(point[1]) / COORDINATE_SCALE * HEIGHT)
        await page.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        for click in range(1, count + 1):
            for kind in ("mousePressed", "mouseReleased"):
                await page.call(
                    "Input.dispatchMouseEvent",
                    type=kind,
                    x=x,
                    y=y,
                    button=button,
                    clickCount=click,
                )
        return f"I {verb} at coordinates ({float(x)}, {float(y)})."
    if name == "key":
        keys = action["keys"]
        chord = keys if isinstance(keys, str) else "+".join(map(str, keys))  # type: ignore[call-overload]
        await _press(page, chord)
        return f"I pressed the following keys: {chord}"
    if name == "type":
        text = str(action["text"])
        await page.call("Input.insertText", text=text.rstrip("\n"))
        if text.endswith("\n"):
            await _press(page, "Enter")
        return f"I typed '{text}'."
    if name == "scroll":
        pixels = _number(action["pixels"])
        await page.call(
            "Input.dispatchMouseEvent",
            type="mouseWheel",
            x=WIDTH / 2,
            y=HEIGHT / 2,
            deltaX=0,
            deltaY=-int(pixels / COORDINATE_SCALE * HEIGHT),
        )
        return f"I scrolled {'up' if pixels > 0 else 'down'}."
    if name == "visit_url":
        address = _address(str(action["url"]))
        await allowed(address)
        await page.navigate(address)
        return f"I navigated to {address}."
    if name == "history_back":
        await page.evaluate("history.back()")
        return "I clicked the browser back button."
    if name == "wait":
        await asyncio.sleep(WAIT_ACTION_S)
        return "I waited for the page to change."
    raise ValueError(f"unknown action {name!r}")


async def _settle(page: IsolatedPage) -> None:
    """Wait until the document is complete, for at most ``SETTLE_TRIES`` looks."""
    for _ in range(SETTLE_TRIES):
        await asyncio.sleep(SETTLE_INTERVAL_S)
        try:
            if await page.evaluate("document.readyState") == "complete":
                break
        except CdpError:  # the tab is between two pages; look again
            continue
    await asyncio.sleep(SETTLE_INTERVAL_S)


async def operate(
    cdp_url: str,
    url: str,
    *,
    goal: str,
    model: PageModel,
    allowed: Allowed,
    slot: Callable[[], AbstractAsyncContextManager[object]],
    stop: Callable[[], bool],
) -> OperatedPage:
    """Let *model* work on the page at *url* until it has reached *goal*.

    ``allowed`` raises ``SourceError`` for an address that must not be read;
    ``slot`` is held during each model call (the run's own call limit); ``stop``
    is asked before each one. Raises ``SourceError`` when the browser fails or an
    address is refused, ``PageModelError`` when the model does.
    """
    import websockets

    try:
        async with isolated_page(cdp_url) as page:
            return await _visit(
                page, url, goal=goal, model=model, allowed=allowed, slot=slot, stop=stop
            )
    except (CdpError, OSError, TimeoutError, websockets.WebSocketException) as exc:
        raise SourceError(
            SOURCE,
            f"the browser could not operate {url}: {type(exc).__name__}: {exc}",
            kind="transport",
            url=url,
        ) from exc


async def _visit(
    page: IsolatedPage,
    url: str,
    *,
    goal: str,
    model: PageModel,
    allowed: Allowed,
    slot: Callable[[], AbstractAsyncContextManager[object]],
    stop: Callable[[], bool],
) -> OperatedPage:
    history: list[dict[str, object]] = []
    steps: list[str] = []
    seen = {url}
    happened = ""
    async with asyncio.timeout(ACTION_TIMEOUT_S):
        await page.call(
            "Emulation.setDeviceMetricsOverride",
            width=WIDTH,
            height=HEIGHT,
            deviceScaleFactor=1,
            mobile=False,
        )
        await page.call("Page.enable")
        await page.call("Page.addScriptToEvaluateOnNewDocument", source=_PAGE_SCRIPT)
        await page.navigate(url)
        await _settle(page)
    while True:
        async with asyncio.timeout(ACTION_TIMEOUT_S):
            here = str(await page.evaluate("location.href") or "")
            if here not in seen:
                await allowed(here)
                seen.add(here)
            if len(steps) >= MAX_STEPS or stop():
                ended = "steps" if len(steps) >= MAX_STEPS else "stopped"
                return OperatedPage(
                    page=await read_tab(page, url), stop=ended, steps=steps
                )
            shot = await page.call("Page.captureScreenshot", format="png")
        turn = goal if not steps else f"Current URL: {here}\n{happened}\n{_NEXT}"
        history.append({"role": "user", "content": turn})
        async with slot():
            message = await model.next(
                [
                    {"role": "system", "content": _SYSTEM},
                    *history[:-1],
                    {**history[-1], "images": [shot["data"]]},
                ]
            )
        action, said = _action_of(message)
        history.append({"role": "assistant", "content": said})
        steps.append(f"{here}: {json.dumps(action, ensure_ascii=False)}")
        async with asyncio.timeout(ACTION_TIMEOUT_S):
            if action.get("action") == "terminate":
                return OperatedPage(
                    page=await read_tab(page, url),
                    stop="done",
                    steps=steps,
                    answer=str(action.get("answer") or ""),
                )
            if not action:
                happened = "My last response did not contain a valid tool call."
                continue
            try:
                happened = await _act(page, action, allowed=allowed)
            except (CdpError, KeyError, TypeError, ValueError) as problem:
                # Told to the model, which can choose another action.
                happened = f"The action failed: {problem}"
            except SourceError as refused:
                happened = f"The address is refused: {refused.reason}"
            await _settle(page)
