"""``isolated_page`` against a stand-in Chrome on a Unix socket: the address form,
and a page Chrome could not load."""

from __future__ import annotations

import json
import tempfile
from collections.abc import AsyncIterator
from http import HTTPStatus
from pathlib import Path

import pytest
from websockets.asyncio.server import ServerConnection, unix_serve
from websockets.http11 import Request, Response

from ..browser import CdpError, isolated_page

REPLIES: dict[str, dict[str, object]] = {
    "Target.createBrowserContext": {"browserContextId": "c1"},
    "Target.createTarget": {"targetId": "t1"},
    "Target.attachToTarget": {"sessionId": "s1"},
}


@pytest.fixture
async def chrome() -> AsyncIterator[str]:
    """A Chrome that loads every address but those of ``down.example``."""

    def version(connection: ServerConnection, request: Request) -> Response | None:
        if request.path != "/json/version":
            return None
        body = json.dumps({"webSocketDebuggerUrl": "ws://localhost/devtools/browser/x"})
        return connection.respond(HTTPStatus.OK, body)

    async def answer(connection: ServerConnection) -> None:
        async for raw in connection:
            message = json.loads(raw)
            result = REPLIES.get(message["method"], {})
            if "down.example" in str(message["params"].get("url")):
                result = {"errorText": "net::ERR_NETWORK_CHANGED"}
            await connection.send(json.dumps({"id": message["id"], "result": result}))

    with tempfile.TemporaryDirectory() as folder:  # short: a socket path has a limit
        path = Path(folder) / "s"
        server = await unix_serve(answer, str(path), process_request=version)
        yield f"unix://{path}"
        server.close()
        await server.wait_closed()


async def test_a_chrome_behind_a_unix_socket_is_driven_like_any_other(
    chrome: str,
) -> None:
    async with isolated_page(chrome) as page:
        assert page.context_id == "c1"
        await page.navigate("https://example.org/")


async def test_a_page_chrome_could_not_load_is_an_error_not_a_reading(
    chrome: str,
) -> None:
    async with isolated_page(chrome) as page:
        with pytest.raises(CdpError, match="ERR_NETWORK_CHANGED"):
            await page.navigate("https://down.example/")


async def test_no_socket_is_no_chrome() -> None:
    with pytest.raises(CdpError, match="no Chrome answers"):
        async with isolated_page("unix:///nowhere/cdp.sock"):
            pytest.fail("no page can open")
