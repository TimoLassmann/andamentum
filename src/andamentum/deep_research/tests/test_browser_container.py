"""The isolated Chrome's container: image, run arguments, lifecycle. The container tool
is a stub here; the live proof (a real container, the isolation) is
``test_browser_container_live.py`` under the ``browser_container`` marker."""

from __future__ import annotations

import asyncio
import socket
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from .. import engine
from ..browser import container
from ..browser.container import (
    BrowserSession,
    BrowserUnavailable,
    browser_session,
    connect_arguments,
    ensure_image,
    image_tag,
    require_container_tool,
    run_arguments,
)
from ..engine import research
from ..sources import SourceConfig, SourceError, build_sources
from ..store import ResearchStore


def test_the_containerfile_ships_with_its_scripts() -> None:
    for name in ("Containerfile", "entrypoint.sh", "browser.sh"):
        assert (container.CONTAINER_DIR / name).is_file(), name
    text = (container.CONTAINER_DIR / "Containerfile").read_text()
    assert "@sha256:" in text and "chromium" in text


def test_the_image_tag_follows_the_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = image_tag()
    assert first == image_tag() and first.startswith("andamentum-chrome:")
    for name in ("Containerfile", "entrypoint.sh", "browser.sh"):
        (tmp_path / name).write_bytes((container.CONTAINER_DIR / name).read_bytes())
    monkeypatch.setattr(container, "CONTAINER_DIR", tmp_path)
    assert image_tag() == first
    (tmp_path / "entrypoint.sh").write_text("# changed\n")
    assert image_tag() != first


def test_the_run_arguments_isolate_the_container() -> None:
    args = run_arguments(name="n", tag="t:1")
    joined = " ".join(args)
    assert args[-1] == "t:1" and "--rm" in args and "--read-only" in args
    assert f"--label {container.LABEL}" in joined
    assert "--cap-drop ALL" in joined
    # no port, no socket and nothing of the host's is given to the container
    for given in ("--publish", "-p", "--publish-socket", "--volume", "--mount"):
        assert given not in args
    assert not any(a.startswith("--network") for a in args)
    assert args.count("--tmpfs") == 3


def test_nothing_in_the_container_listens_on_the_network() -> None:
    script = (container.CONTAINER_DIR / "browser.sh").read_text()
    assert "TCP-LISTEN" not in script
    assert f"--remote-debugging-port={container.DEBUG_PORT}" in script
    arguments = connect_arguments(name="n")
    assert arguments[-1] == f"TCP:127.0.0.1:{container.DEBUG_PORT}"
    assert arguments[arguments.index("--user") + 1] == "10001"


def test_a_missing_container_tool_is_an_error_that_names_it_and_the_other_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(container.shutil, "which", lambda _name: None)
    with pytest.raises(BrowserUnavailable, match="container system start.*--cdp-url"):
        require_container_tool()


async def test_a_stopped_container_service_is_an_error_that_names_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def stopped(*args: str, timeout: float = 120.0) -> tuple[int, str, str]:
        assert args[1:] == ("system", "status")  # nothing is built or started
        return 1, "", "not running"

    monkeypatch.setattr(container, "require_container_tool", lambda: "container")
    monkeypatch.setattr(container, "_run", stopped)
    with pytest.raises(BrowserUnavailable, match="container system start"):
        await ensure_image()


# -- the bridge: a socket whose connections are a command's input and output ------


async def test_the_bridge_carries_bytes_both_ways_and_ends_with_the_command() -> None:
    with tempfile.TemporaryDirectory() as folder:  # short: a socket path has a limit
        path = Path(folder) / "s"
        bridge = container._Bridge(["head", "-c", "6"], path=path)
        await bridge.start()
        try:
            for word in (b"apollo", b"saturn"):  # one command per connection
                reader, writer = await asyncio.open_unix_connection(path)
                writer.write(word)
                assert await asyncio.wait_for(reader.read(), 5) == word
                writer.close()
        finally:
            bridge.stop()


async def test_the_bridge_works_while_the_callers_event_loop_stands_still() -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "s"
        bridge = container._Bridge(["head", "-c", "6"], path=path)
        await bridge.start()
        try:
            # a blocking client on the loop's own thread: the loop runs nothing
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(5)
                client.connect(str(path))
                client.sendall(b"apollo")
                assert client.recv(6) == b"apollo"
        finally:
            bridge.stop()


async def test_a_socket_that_cannot_be_opened_is_an_error() -> None:
    bridge = container._Bridge(["cat"], path=Path("/nowhere/s"))
    with pytest.raises(OSError):
        await bridge.start()
    bridge.stop()


async def test_stopping_the_bridge_ends_a_connection_that_is_still_open() -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "s"
        bridge = container._Bridge(["cat"], path=path)
        await bridge.start()
        reader, writer = await asyncio.open_unix_connection(path)
        writer.write(b"x")
        assert await asyncio.wait_for(reader.read(1), 5) == b"x"
        bridge.stop()
        assert await asyncio.wait_for(reader.read(), 5) == b""
        writer.close()
        with pytest.raises(OSError):
            await asyncio.open_unix_connection(path)


class FakeTool:
    """Stands in for the subprocess calls of ``container``."""

    def __init__(self, *, start_code: int = 0, ready: bool = True) -> None:
        self.start_code = start_code
        self.ready = ready
        self.removed: list[str] = []
        self.started: list[str] = []

    async def run(self, *args: str, timeout: float = 120.0) -> tuple[int, str, str]:
        verb = args[1]
        if verb == "image":
            return 0, "", ""
        if verb == "run":
            self.started.append(args[args.index("--name") + 1])
            return self.start_code, "id", "no such image" if self.start_code else ""
        return 0, "", ""

    def remove(self, _tool: str, name: str) -> None:
        self.removed.append(name)


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch) -> FakeTool:
    fake = FakeTool()
    monkeypatch.setattr(container, "require_container_tool", lambda: "container")
    monkeypatch.setattr(container, "_run", fake.run)
    monkeypatch.setattr(container, "_remove", fake.remove)

    async def ready(url: str, *, tool: str, name: str) -> None:
        if not fake.ready:
            raise BrowserUnavailable("Chrome did not answer")

    monkeypatch.setattr(container, "_wait_ready", ready)
    return fake


async def test_the_session_names_a_private_socket_and_removes_the_container(
    tool: FakeTool,
) -> None:
    async with browser_session() as session:
        path = Path(session.cdp_url.removeprefix("unix://"))
        assert path.is_socket()
        assert path.parent.stat().st_mode & 0o077 == 0  # this user only
        assert session.container == tool.started[0]
        assert tool.removed == []
    assert tool.removed == tool.started and not path.parent.exists()


async def test_the_container_is_removed_when_the_block_raises(
    tool: FakeTool,
) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        async with browser_session():
            raise RuntimeError("boom")
    assert tool.removed == tool.started


async def test_the_container_is_removed_when_the_task_is_cancelled(
    tool: FakeTool,
) -> None:
    inside = asyncio.Event()

    async def work() -> None:
        async with browser_session():
            inside.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(work())
    await inside.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tool.removed == tool.started and len(tool.removed) == 1


async def test_a_chrome_that_never_answers_leaves_no_container(
    tool: FakeTool,
) -> None:
    tool.ready = False
    with pytest.raises(BrowserUnavailable, match="did not answer"):
        async with browser_session():
            pytest.fail("the session must not open")
    assert tool.removed == tool.started


async def test_a_failed_start_says_why_and_removes_the_name(tool: FakeTool) -> None:
    tool.start_code = 125
    with pytest.raises(BrowserUnavailable, match="no such image"):
        async with browser_session():
            pytest.fail("the session must not open")
    assert tool.removed == tool.started


# -- the engine and the source set ------------------------------------------------


def test_the_browser_option_without_a_running_browser_is_a_config_error() -> None:
    with pytest.raises(SourceError) as caught:
        build_sources(
            SourceConfig(browser=True, searxng_url="http://searx.test"),
            store=ResearchStore.in_memory(),
            mode="web",
        )
    assert caught.value.kind == "config" and "browser" in caught.value.reason


class EngineProbe:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.browsers: list[BrowserSession | None] = []

    @asynccontextmanager
    async def session(self, **_kw: object) -> AsyncIterator[BrowserSession]:
        self.events.append("started")
        try:
            yield BrowserSession(cdp_url="http://127.0.0.1:1", container="c")
        finally:
            self.events.append("stopped")

    def build(self, config, *, store, mode, client, browser):  # noqa: ANN001
        self.browsers.append(browser)
        self.events.append("built")
        raise RuntimeError("stop here")


@pytest.mark.parametrize(
    ("mode", "browser", "starts"),
    [
        ("web", True, True),
        ("both", True, True),
        ("scholarly", True, False),
        ("web", False, False),
    ],
)
async def test_research_starts_and_stops_the_browser_only_for_web_work(
    monkeypatch: pytest.MonkeyPatch, mode: str, browser: bool, starts: bool
) -> None:
    probe = EngineProbe()
    monkeypatch.setattr(engine, "browser_session", probe.session)
    monkeypatch.setattr(engine, "build_sources", probe.build)
    with pytest.raises(RuntimeError, match="stop here"):
        await research(
            "q",
            mode=mode,  # type: ignore[arg-type]
            model="test",
            sources=SourceConfig(browser=browser, searxng_url="http://s.test"),
        )
    if starts:
        assert probe.events == ["started", "built", "stopped"]
        assert probe.browsers[0] is not None
    else:
        assert probe.events == ["built"] and probe.browsers == [None]


async def test_a_session_passed_in_is_used_and_left_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = EngineProbe()
    monkeypatch.setattr(engine, "browser_session", probe.session)
    monkeypatch.setattr(engine, "build_sources", probe.build)
    mine = BrowserSession(cdp_url="http://127.0.0.1:2", container="mine")
    with pytest.raises(RuntimeError, match="stop here"):
        await research(
            "q",
            mode="web",
            model="test",
            sources=SourceConfig(browser=True),
            browser=mine,
        )
    assert probe.events == ["built"] and probe.browsers == [mine]
