"""Read a page through the isolated Chrome (Chrome DevTools Protocol).

The fallback of ``WebSource.fetch_text``: when the plain fetch fails (HTTP 403
from a site that blocks scripts, a page that needs JavaScript to show its
text), the Chrome opens the page in a new tab of a new browser context
(``browser.cdp.isolated_page``: no cookie or storage outlives the read,
downloads are denied), looks at the visible text until the page has finished
showing it (``_wait_for_text``), and returns it.

Two guards are part of the contract:

- the FINAL address the tab ended on (after redirects and scripts) must pass the
  SSRF check, else the text is discarded (``kind='refused'``);
- a short page that is a bot-check interstitial is not text
  (``kind='http'``, status 403, reason ``bot check``).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

from andamentum.core import url_safety

from ..browser.cdp import CdpError, IsolatedPage, isolated_page
from .base import MIN_FULL_TEXT_CHARS, SourceError

SOURCE = "web"
# The content type of a text read through the Chrome: how the reader tells it
# from a plainly fetched one (a cache hit on replay reports the default).
CONTENT_TYPE = "text/markdown; via=chrome-cdp"
# The whole read of one page, tab open to text; more than TEXT_WAIT_S, which ends
# the wait with the text that shows then.
PAGE_LOAD_TIMEOUT_S = 35.0
# A page that is not completely loaded after LOAD_WAIT_S (a script that never ends)
# is judged by its text all the same.
LOAD_WAIT_S = 5.0
# The page is looked at every POLL_INTERVAL_S. A long text is taken when two looks
# agree, or when it still grows SETTLE_MAX_S after LOAD_WAIT_S.
POLL_INTERVAL_S = 0.25
SETTLE_MAX_S = 3.0
# A short text (under BOT_CHECK_MAX_CHARS) can be a cookie banner before the page's
# own scripts have run: it is taken only from a completely loaded page, unchanged for
# SHORT_QUIET_S. One under MIN_FULL_TEXT_CHARS would be refused, so it is waited on for
# TEXT_WAIT_S from the navigation. Measured 2026-12-27: an ORCID record shows its text
# after 6 to 13 s (503 characters of banner before that), a SciSpace author page
# after 22 s, or its human check after 12 s.
SHORT_QUIET_S = 3.0
TEXT_WAIT_S = 25.0
# A page whose text is shorter than this and says one of BOT_CHECK_MARKERS is
# an interstitial, not the page.
BOT_CHECK_MAX_CHARS = 2000
BOT_CHECK_MARKERS = (
    "just a moment",
    "verify you are human",
    "confirm you are human",
    "attention required",
    "access denied",
    "enable javascript and cookies",
    "captcha",
    "enable js and disable any ad blocker",
)

_READ_SCRIPT = (
    "JSON.stringify({href: location.href, title: document.title, "
    "ready: document.readyState, "
    "text: document.body ? document.body.innerText : ''})"
)


@dataclass(frozen=True)
class BrowserPage:
    """What the tab showed: where it ended, its title and its visible text."""

    href: str
    title: str
    text: str


def looks_like_bot_check(page: BrowserPage) -> bool:
    """A short page whose title or text carries bot-check wording."""
    if len(page.text.strip()) >= BOT_CHECK_MAX_CHARS:
        return False
    shown = f"{page.title}\n{page.text}".casefold()
    return any(marker in shown for marker in BOT_CHECK_MARKERS)


async def browser_page_text(cdp_url: str, url: str) -> BrowserPage:
    """The visible text of *url* as the Chrome at *cdp_url* shows it, read in a
    browser context of its own.

    Raises ``SourceError``: ``transport`` when Chrome does not answer or the
    page does not load, ``parse`` when the tab gave no reading, ``refused``
    when the tab ended on an address the SSRF check refuses, ``http`` (403,
    reason ``bot check``) for an interstitial.
    """
    page = await _read_in_new_tab(cdp_url, url)
    await require_usable(page, url=url)
    return page


async def require_usable(page: BrowserPage, *, url: str) -> None:
    """Raise ``SourceError`` when the text of *page* (opened from *url*) must not
    be used: ``refused`` for an address the SSRF check refuses, ``http`` (403,
    reason ``bot check``) for an interstitial."""
    safe, why = await asyncio.to_thread(url_safety.is_safe_url, page.href)
    if not safe:
        raise SourceError(
            SOURCE,
            f"the page ended on a refused address {page.href}: {why}",
            kind="refused",
            url=url,
        )
    if looks_like_bot_check(page):
        raise SourceError(SOURCE, "bot check", kind="http", status=403, url=url)


async def read_tab(tab: IsolatedPage, url: str) -> BrowserPage:
    """What *tab* (opened from *url*) shows now."""
    page, _complete = _reading_of(await tab.evaluate(_READ_SCRIPT), url)
    return page


async def _read_in_new_tab(cdp_url: str, url: str) -> BrowserPage:
    import websockets

    try:
        async with isolated_page(cdp_url) as page:
            async with asyncio.timeout(PAGE_LOAD_TIMEOUT_S):
                await page.navigate(url)
                return await _wait_for_text(page, url)
    except CdpError as exc:
        raise SourceError(
            SOURCE,
            f"the browser could not read {url}: {exc}",
            kind="transport",
            url=url,
        ) from exc
    except (OSError, TimeoutError, websockets.WebSocketException) as exc:
        raise SourceError(
            SOURCE,
            f"the browser could not read {url}: {type(exc).__name__}: {exc}",
            kind="transport",
            url=url,
        ) from exc


async def _wait_for_text(tab: IsolatedPage, url: str) -> BrowserPage:
    """What *tab* shows once its text is there (the limits above), at the latest
    ``TEXT_WAIT_S`` after the call.

    A bot check may show its wording for a moment and then nothing: that reading
    is remembered, and returned when the page stays without text.
    """
    start = changed = time.monotonic()
    length = -1
    wall: BrowserPage | None = None
    while True:
        try:
            shown, complete = _reading_of(await tab.evaluate(_READ_SCRIPT), url)
        except CdpError:  # the tab is between two pages; look again
            if time.monotonic() - start >= TEXT_WAIT_S:
                raise
            await asyncio.sleep(POLL_INTERVAL_S)
            continue
        now = time.monotonic()
        waited = now - start
        previous, length = length, len(shown.text.strip())
        steady = length == previous
        if not steady:
            changed = now
        blocked = looks_like_bot_check(shown)
        if blocked:
            wall = shown
        if length < MIN_FULL_TEXT_CHARS and wall is not None:
            shown, blocked = wall, True
        if waited >= TEXT_WAIT_S:
            return shown
        if complete or waited >= LOAD_WAIT_S:
            if blocked:
                done = steady
            elif length >= BOT_CHECK_MAX_CHARS:
                done = steady or waited >= LOAD_WAIT_S + SETTLE_MAX_S
            else:
                done = (
                    complete
                    and length >= MIN_FULL_TEXT_CHARS
                    and now - changed >= SHORT_QUIET_S
                )
            if done:
                return shown
        await asyncio.sleep(POLL_INTERVAL_S)


def _reading_of(raw: object, url: str) -> tuple[BrowserPage, bool]:
    """The page a ``_READ_SCRIPT`` answer describes, and whether it is completely loaded."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("text"), str):
        raise SourceError(
            SOURCE, f"the page {url} gave no reading", kind="parse", url=url
        )
    page = BrowserPage(
        href=str(data.get("href") or url),
        title=str(data.get("title") or ""),
        text=data["text"],
    )
    return page, data.get("ready") == "complete"
