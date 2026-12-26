"""The open web: search and a safe fetch.

Search is ``deep_research.browser_search`` (DuckDuckGo, then Bing, in the
isolated Chrome) through the store's cache. Engines that gave no usable answer
are an error, not an empty result: that says nothing about the web.

Fetching a page goes through ``SourceClient.fetch_document``: the SSRF check
on every hop, robots.txt and the paywalled-publisher list
(``tdm_allowed_hosts`` is the caller's attestation of a licence), a size cap,
and harvest's extractor (trafilatura or docling for HTML, docling for PDF),
cached as text. The engine reads whole pages and passages, and a search that
must raise and be cached, so every call goes through the shared client.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from urllib.parse import urlparse

from pydantic import JsonValue

from andamentum.core import url_safety
from andamentum.core.fetch_gate import FetchGateError, check_fetch_allowed
from andamentum.deep_research.browser import BrowserSession
from andamentum.deep_research.browser_search import SearchEnginesBlocked, browser_query
from andamentum.references import Work
from andamentum.references.works import canonical_url

from ..store import ResearchStore
from ..types import Candidate
from . import browser_fetch, page_agent
from ._util import as_mapping, squash, year_of_date
from .base import (
    DEFAULT_RESULTS_PER_QUERY,
    FetchedText,
    SearchFilters,
    SourceClient,
    SourceError,
    resolve_client,
)

NAME = "web"
SNIPPET_CHARS = 1000
# Tabs of the Chrome the page fallback may have open at once.
BROWSER_TABS = 3
# A plain fetch that failed this way may be tried again through the Chrome.
BROWSER_FALLBACK_KINDS = frozenset({"http", "parse", "transport"})
CHROME_EXTRACTION = "chrome-cdp"
# The plain fetch of one page; a slower server is treated as a failed fetch.
PLAIN_FETCH_TIMEOUT_S = 15.0


class WebSource:
    """Web search through a running Chrome (``browser``; one page of results,
    ``deep_research.browser_search``) and page fetch."""

    name = NAME

    def __init__(
        self,
        *,
        browser: BrowserSession | None,
        store: ResearchStore | None = None,
        client: SourceClient | None = None,
        tdm_allowed_hosts: frozenset[str] = frozenset(),
    ) -> None:
        if browser is None:
            raise SourceError(
                NAME,
                "web search needs the isolated browser (SourceConfig.browser)",
                kind="config",
            )
        self._client = resolve_client(NAME, store=store, client=client)
        self._browser = browser.cdp_url
        self._tdm = tdm_allowed_hosts
        self._warnings: list[str] = []
        self._tabs = asyncio.Semaphore(BROWSER_TABS)
        # Hosts whose bot check the Chrome has met in this run: asking again
        # costs seconds and gets the same wall.
        self._bot_checked: set[str] = set()

    def take_warnings(self) -> list[str]:
        """The partial-search warnings since the last call (and forget them)."""
        taken, self._warnings = self._warnings, []
        return taken

    async def search(
        self,
        query: str,
        *,
        limit: int = DEFAULT_RESULTS_PER_QUERY,
        filters: SearchFilters | None = None,
    ) -> list[Candidate]:
        """Pages the search engine returns for *query*, in its rank order, at most
        *limit*.

        ``filters`` do not apply to the open web and are ignored.
        """
        try:
            answer = await browser_query(
                self._client,
                self._browser,
                query,
            )
        except SearchEnginesBlocked as blocked:
            raise SourceError(NAME, str(blocked), kind="rate_limited") from blocked
        if answer.warning:
            note = f"web search for {query!r}: {answer.warning}"
            if note not in self._warnings:
                self._warnings.append(note)
        found: list[Candidate] = []
        seen: set[str] = set()
        for item in answer.results:
            candidate = _candidate(as_mapping(item), query, rank=len(found))
            if candidate is None:
                continue
            key = canonical_url(candidate.work.url) or candidate.work.url or ""
            if key not in seen:
                seen.add(key)
                found.append(candidate)
        return found[:limit]

    async def fetch_text(self, work: Work) -> FetchedText | None:
        """The text of the page at the work's URL, or None when it has no URL.

        The plain fetch comes first (SSRF check, robots and paywall gate, size
        cap, extractor, cache). When it fails with ``http``, ``parse`` or
        ``transport`` and the URL is not a PDF, the page is read through the
        Chrome (``browser_fetch``) and the text is cached like any fetched text,
        so a replay reads it from the cache.
        """
        if not work.url:
            return None
        host = (urlparse(work.url).hostname or "").removeprefix("www.")
        try:
            try:
                async with asyncio.timeout(PLAIN_FETCH_TIMEOUT_S):
                    return await self._client.fetch_document(
                        NAME, work.url, tdm_allowed_hosts=self._tdm
                    )
            except TimeoutError as slow:
                raise SourceError(
                    NAME,
                    f"no answer within {PLAIN_FETCH_TIMEOUT_S:.0f} s",
                    kind="transport",
                    url=work.url,
                ) from slow
        except SourceError as plain:
            if not _browser_may_retry(plain, work.url) or host in self._bot_checked:
                raise
            try:
                return await self._fetch_in_browser(self._browser, work.url)
            except SourceError as browser:
                if browser.reason == "bot check":
                    self._bot_checked.add(host)
                if browser.kind == "refused" or browser.status == 403:
                    raise browser from plain
                if browser.kind == "parse":
                    raise SourceError(
                        NAME,
                        f"{plain.reason}; in the browser: {browser.reason}",
                        kind="no_text",
                        status=plain.status,
                        url=work.url,
                    ) from browser
                raise plain from browser

    async def operate_page(
        self,
        url: str,
        *,
        goal: str,
        model: page_agent.PageModel,
        slot: Callable[[], AbstractAsyncContextManager[object]],
        stop: Callable[[], bool],
    ) -> page_agent.OperatedPage:
        """Let *model* click and type on the page at *url* until it shows what
        *goal* asks (``page_agent.operate``). Every address it reaches must pass
        the SSRF check, robots.txt and the paywalled-publisher list, as for a plain
        fetch, and a bot check is an error. The text is not cached: what the page
        shows after the clicks is not the text of its address."""

        async def allowed(address: str) -> None:
            safe, why = await asyncio.to_thread(url_safety.is_safe_url, address)
            if not safe:
                raise SourceError(
                    NAME, f"{address}: {why}", kind="refused", url=address
                )
            try:
                await check_fetch_allowed(
                    address,
                    user_agent=self._client.user_agent,
                    tdm_allowed_hosts=self._tdm,
                    client=self._client.http,
                )
            except FetchGateError as exc:
                raise SourceError(NAME, str(exc), kind="refused", url=address) from exc

        async with self._tabs:
            shown = await page_agent.operate(
                self._browser,
                url,
                goal=goal,
                model=model,
                allowed=allowed,
                slot=slot,
                stop=stop,
            )
        await browser_fetch.require_usable(shown.page, url=url)
        self._client.fetched_bytes += len(shown.page.text.encode("utf-8"))
        return shown

    async def _fetch_in_browser(self, cdp_url: str, url: str) -> FetchedText:
        async with self._tabs:
            page = await browser_fetch.browser_page_text(cdp_url, url)
        fetched = self._client.keep_text(
            NAME, url, page.text, content_type=browser_fetch.CONTENT_TYPE
        )
        self._client.fetched_bytes += len(page.text.encode("utf-8"))
        self._client.extractions[url] = CHROME_EXTRACTION
        return fetched


def _browser_may_retry(error: SourceError, url: str) -> bool:
    return error.kind in BROWSER_FALLBACK_KINDS and not urlparse(
        url
    ).path.lower().endswith(".pdf")


def _candidate(
    item: Mapping[str, JsonValue], query: str, *, rank: int
) -> Candidate | None:
    url = squash(item.get("url"))
    title = squash(item.get("title"))
    if not url or not title:
        return None
    host = (urlparse(url).hostname or "").removeprefix("www.")
    snippet = squash(item.get("content") or item.get("snippet"))[:SNIPPET_CHARS]
    try:
        work = Work(
            url=url,
            title=title,
            year=year_of_date(item.get("publishedDate")),
            venue=host,
            access="metadata",
        )
    except ValueError:
        return None  # a URL the identity layer cannot read is not a source we can cite
    return Candidate(
        work=work, sources=[NAME], snippet=snippet, queries=[query], rank=rank
    )
