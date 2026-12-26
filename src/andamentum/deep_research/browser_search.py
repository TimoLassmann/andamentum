"""Web search: DuckDuckGo, then Bing, in the Chrome.

:func:`browser_query` is the one place that asks a search engine. No language
model is involved and nothing is clicked: a search page has a fixed structure, so
one JavaScript expression reads its result list over the Chrome DevTools Protocol.

- DuckDuckGo's HTML page is asked first, in the Chrome of the run
  (``deep_research.browser``);
- without a usable answer, Bing is asked the same way;
- a page with neither a result list nor the engine's own "no results" note is
  a bot check, never an empty result, and a page whose results do not match the
  query is refused the same way (:func:`matches_query`): Bing answers a Chrome it
  takes for a robot with a normal-looking page about something else;
- the engines that gave no usable answer are named in the page's ``warning``; when
  none did, :class:`SearchEnginesBlocked` is raised, never ``[]``;
- queries are spaced by the shared client's limiter (``DEFAULT_INTERVAL_S``), and an
  answer is cached for ``SEARCH_CACHE_TTL_S`` in the client's store; an offline
  client answers from the cache only;
- one page of results (about ten) per query: the engines' further pages need
  a form or a session, and one page is what a person reads.

Each page is opened in a new browser context and disposed after reading. ``websockets`` is
the only library used (already installed with the package).
"""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qs, quote_plus, urlparse

from pydantic import JsonValue

from .browser.cdp import CdpError, isolated_page
from .lexical import lexical_terms

if TYPE_CHECKING:
    from .sources.base import SourceClient

WEB_SOURCE = "web"  # the spacing key and cache source name of a search in the Chrome
SEARCH_CACHE_TTL_S = 7 * 86_400  # a search answer is kept a week
PAGE_LOAD_TIMEOUT_S = 30.0  # a search page that has not loaded by then is a failure
BOT_CHECK = "captcha or bot check: no result list on the page"
MISMATCH = "captcha or bot check: the results do not match the query"
# A result page matches its query when its results show, on average, at least this
# many of the query's distinct words (title, snippet, address). Measured on 59 pages of
# 30 queries (2026-12-26): 31 pages about the query had 1.8 or more, 28 pages about
# something else 1.1 or less. A query of fewer words than MATCH_MIN_TERMS is not judged.
MATCH_MIN_MEAN = 1.5
MATCH_MIN_TERMS = 3

PageState = Literal["results", "empty", "blocked"]


@dataclass(frozen=True)
class UnresponsiveEngine:
    """An engine that gave no usable answer, and why."""

    engine: str
    reason: str

    def __str__(self) -> str:
        return f"{self.engine} ({self.reason})"


class SearchEnginesBlocked(RuntimeError):
    """No engine gave a usable answer; ``engines`` lists each one and why.

    This says nothing about the web, so it is an error and never an empty result."""

    def __init__(self, engines: tuple[UnresponsiveEngine, ...]) -> None:
        self.engines = engines
        super().__init__(
            "no search engine gave a usable answer: " + ", ".join(map(str, engines))
        )


@dataclass
class SearchPage:
    """One answer: its results, and the engines asked before without success."""

    results: list[dict[str, JsonValue]] = field(default_factory=list)
    unresponsive: tuple[UnresponsiveEngine, ...] = ()
    from_cache: bool = False

    @property
    def warning(self) -> str:
        """Set when an engine asked earlier gave no usable answer."""
        if not self.unresponsive:
            return ""
        return "no usable answer from " + ", ".join(map(str, self.unresponsive))


@dataclass(frozen=True)
class Engine:
    """A search engine's HTML page and the script that reads it."""

    name: str
    url_prefix: str
    script: str

    def url(self, query: str) -> str:
        return self.url_prefix + quote_plus(query)


def _reader(*, rows: str, link: str, snippet: str, empty: str, skip: str = "") -> str:
    """A script that returns ``{state, rows: [{title, href, snippet}]}`` as JSON.
    ``innerText`` is empty for a result a headless Chrome has not laid out (Bing's
    lower rows), so ``textContent`` stands in."""
    keep = f"!r.matches({json.dumps(skip)})" if skip else "true"
    return f"""JSON.stringify((() => {{
  const rows = [...document.querySelectorAll({json.dumps(rows)})].filter(r => {keep})
    .map(r => {{
      const a = r.querySelector({json.dumps(link)});
      const s = r.querySelector({json.dumps(snippet)});
      return a ? {{title: a.innerText || a.textContent, href: a.href,
        snippet: s ? (s.innerText || s.textContent) : ''}} : null;
    }}).filter(Boolean);
  const state = rows.length ? 'results'
    : (document.querySelector({json.dumps(empty)}) ? 'empty' : 'blocked');
  return {{state, rows}};
}})())"""


DUCKDUCKGO = Engine(
    name="duckduckgo",
    url_prefix="https://html.duckduckgo.com/html/?q=",
    script=_reader(
        rows=".result",
        link="a.result__a",
        snippet=".result__snippet",
        empty=".no-results",
        skip=".result--ad",
    ),
)
BING = Engine(
    name="bing",
    url_prefix="https://www.bing.com/search?q=",
    script=_reader(
        rows="li.b_algo", link="h2 a", snippet=".b_caption p, p", empty=".b_no"
    ),
)


def unwrap(href: str) -> str:
    """The target of an engine's redirect link (DuckDuckGo ``/l/?uddg=``, Bing
    ``/ck/a?...&u=a1<base64url>``); any other link as it is."""
    parsed = urlparse(href)
    query = parse_qs(parsed.query)
    host = parsed.hostname or ""
    if host.endswith("duckduckgo.com") and query.get("uddg"):
        return query["uddg"][0]
    if host.endswith("bing.com") and parsed.path.startswith("/ck/"):
        encoded = (query.get("u") or [""])[0]
        if encoded.startswith("a1"):
            data = encoded[2:]
            try:
                target = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
                return target.decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                return href
    return href


def read_page(raw: str) -> tuple[PageState, list[dict[str, JsonValue]]]:
    """The state and the results (``url``, ``title``, ``content``) of a script's
    answer. Rows without a usable link are left out; an answer that is not the
    script's JSON raises ``ValueError``."""
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("state") not in (
        "results",
        "empty",
        "blocked",
    ):
        raise ValueError("not a search page reading")
    results: list[dict[str, JsonValue]] = []
    for row in data.get("rows") or []:
        if not isinstance(row, dict):
            continue
        url = unwrap(str(row.get("href") or ""))
        if not url.startswith(("http://", "https://")):
            continue
        results.append(
            {
                "url": url,
                "title": str(row.get("title") or "").strip(),
                "content": str(row.get("snippet") or "").strip(),
            }
        )
    state: PageState = data["state"]
    if state == "results" and not results:
        state = "blocked"
    return state, results


def matches_query(query: str, results: list[dict[str, JsonValue]]) -> bool:
    """Whether a page of results is about *query*, by its words."""
    terms = set(lexical_terms(query))
    if len(terms) < MATCH_MIN_TERMS or not results:
        return True
    shown = [f"{r['title']} {r['content']} {r['url']}".casefold() for r in results]
    hits = sum(term in text for text in shown for term in terms)
    return hits / len(results) >= MATCH_MIN_MEAN


async def _evaluate_in_new_tab(
    cdp_url: str, *, url: str, script: str, source: str = WEB_SOURCE
) -> str:
    """Open *url* in a new tab of a new browser context of the Chrome at
    *cdp_url* (cookies and storage die with it, downloads are denied), run
    *script* once the page has loaded, close the tab and return the script's
    string value. A failure is a ``SourceError`` named *source*."""
    import websockets

    from .sources.base import SourceError

    try:
        async with isolated_page(cdp_url) as page:
            async with asyncio.timeout(PAGE_LOAD_TIMEOUT_S):
                await page.navigate(url)
                await page.wait_loaded()
                value = await page.evaluate(script)
    except CdpError as exc:
        raise SourceError(
            source,
            f"the browser search page {url} failed: {exc}",
            kind="transport",
            url=url,
        ) from exc
    except (OSError, TimeoutError, websockets.WebSocketException) as exc:
        raise SourceError(
            source,
            f"the browser search page {url} failed: {type(exc).__name__}: {exc}",
            kind="transport",
            url=url,
        ) from exc
    if not isinstance(value, str):
        raise SourceError(
            source,
            f"the search page {url} gave no reading",
            kind="parse",
            url=url,
        )
    return value


async def browser_query(
    client: SourceClient,
    cdp_url: str,
    query: str,
    *,
    cache: bool = True,
) -> SearchPage:
    """Search *query* and return the first usable answer: DuckDuckGo in the Chrome at
    *cdp_url*, then Bing.

    Raises :class:`SearchEnginesBlocked` when no engine gave a usable answer, and
    ``SourceError`` when Chrome does not answer, a page fails to load or its
    reading is not usable (``kind='offline'`` for an offline client's miss).
    """
    use_cache = cache or client.offline
    unresponsive: list[UnresponsiveEngine] = []
    for engine in (DUCKDUCKGO, BING):
        answer = await _ask_in_chrome(
            client, cdp_url, engine, query, use_cache=use_cache
        )
        if isinstance(answer, SearchPage):
            answer.unresponsive = tuple(unresponsive)
            return answer
        unresponsive.append(answer)
    raise SearchEnginesBlocked(tuple(unresponsive))


async def _ask_in_chrome(
    client: SourceClient, cdp_url: str, engine: Engine, query: str, *, use_cache: bool
) -> SearchPage | UnresponsiveEngine:
    from .sources.base import SourceError
    from .store import cache_key

    url = engine.url(query)
    key = cache_key(WEB_SOURCE, url, {})
    cached = client.store.cache_get(key, any_age=client.offline) if use_cache else None
    if cached is not None:
        _state, results = read_page(cached.body.decode("utf-8"))
        return SearchPage(results=results, from_cache=True)
    if client.offline:
        raise SourceError(
            WEB_SOURCE, "not in the cache (offline)", kind="offline", url=url
        )
    async with client.paced(WEB_SOURCE):
        raw = await _evaluate_in_new_tab(cdp_url, url=url, script=engine.script)
    try:
        state, results = read_page(raw)
    except ValueError as exc:
        raise SourceError(
            WEB_SOURCE,
            f"the {engine.name} page for {query!r} gave no reading ({exc})",
            kind="parse",
            url=url,
        ) from exc
    if state == "blocked":
        return UnresponsiveEngine(engine.name, BOT_CHECK)
    if not matches_query(query, results):
        return UnresponsiveEngine(engine.name, MISMATCH)
    if use_cache:
        client.store.cache_put(
            key,
            source=WEB_SOURCE,
            url=url,
            status=200,
            body=raw.encode("utf-8"),
            ttl_s=SEARCH_CACHE_TTL_S,
        )
    return SearchPage(results=results)
