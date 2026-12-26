"""The isolated Chrome: an Apple container started for a research session.

``browser_session()`` builds the image when it is missing (the Containerfile
ships in ``container/``; the image is tagged by a hash of its files, so a changed
file builds a new image), starts one container, waits until Chrome answers on its
debugging port, yields a :class:`BrowserSession` and removes the container in
``finally`` (also on cancellation and ``KeyboardInterrupt``: the removal is a
blocking ``container rm --force`` that does not depend on the event loop).

The container is the isolation (see ``container/Containerfile`` and
``container/entrypoint.sh``): a virtual machine of its own (Apple's ``container``
starts one per container), a read-only root filesystem, tmpfs for the profile
(a fresh profile per container, gone with it), every capability dropped but the
three the entrypoint needs to install its egress firewall and then drops, an
unprivileged user, and a firewall that rejects every private, loopback and
link-local range, so a page cannot reach the host's services or the local network.

No network port is opened, on the host or in the container: Chrome listens on the
container's own loopback, and each connection to it is one ``container exec`` whose
standard input and output are joined to a Unix socket in a folder only this user can
open (:class:`_Bridge`; the session's address is ``unix://<that socket>``).

One container per ``research()`` run: a start takes about a second with the image
built, small against a run's minutes. A caller that runs many researches and wants
one container opens ``browser_session()`` itself and passes it to
``research(browser=...)``.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import CancelledError, Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from .cdp import CdpError, websocket_address

CONTAINER_DIR = Path(__file__).parent / "container"
IMAGE_REPOSITORY = "andamentum-chrome"
# Every container we start carries this label, so a test (or a person) can find
# containers of ours in ``container ls --all --format json``.
LABEL_KEY = "andamentum.browser"
LABEL_VALUE = "deep_research"
LABEL = f"{LABEL_KEY}={LABEL_VALUE}"
DEBUG_PORT = 9223  # on the container's loopback (browser.sh)
BROWSER_UID = "10001"  # the Containerfile's user
MEMORY = "2G"
READY_TIMEOUT_S = 60.0
READY_POLL_S = 0.1
READY_REQUEST_S = 2.0
BUILD_TIMEOUT_S = 1800.0
STOP_TIMEOUT_S = 30.0
_FILES = ("Containerfile", "entrypoint.sh", "browser.sh")
_build_lock = asyncio.Lock()


class BrowserUnavailable(RuntimeError):
    """The isolated Chrome cannot be started (Apple's ``container`` missing or
    not running, the image cannot be built, Chrome did not come up)."""


@dataclass(frozen=True)
class BrowserSession:
    """A running Chrome: its debugging address and the name of its container
    (``None`` for a Chrome the caller started and stops, such as the one of
    ``andamentum-research --cdp-url``)."""

    cdp_url: str
    container: str | None = None


def image_tag() -> str:
    """The image's name: a hash of the files that make it."""
    digest = hashlib.sha256()
    for name in _FILES:
        digest.update(name.encode())
        digest.update((CONTAINER_DIR / name).read_bytes())
    return f"{IMAGE_REPOSITORY}:{digest.hexdigest()[:12]}"


def require_container_tool() -> str:
    """The path of Apple's ``container``, or ``BrowserUnavailable`` naming it."""
    found = shutil.which("container")
    if found is None:
        raise BrowserUnavailable(
            "the isolated browser needs Apple's `container` tool (a Mac with Apple "
            "silicon), and no `container` is on the PATH: install it from "
            "https://github.com/apple/container and run `container system start`. "
            "On another machine, start a Chrome yourself and give its address "
            "(`andamentum-research --cdp-url`)"
        )
    return found


async def _run(*args: str, timeout: float = 120.0) -> tuple[int, str, str]:
    """Run a command; (return code, stdout, stderr). A command that outlives
    *timeout* is killed and raises ``BrowserUnavailable``."""
    process = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError as slow:
        process.kill()
        await process.wait()
        raise BrowserUnavailable(
            f"`{' '.join(args[:3])}` did not finish within {timeout:.0f} s"
        ) from slow
    except BaseException:
        process.kill()
        raise
    return (
        process.returncode if process.returncode is not None else -1,
        out.decode(errors="replace"),
        err.decode(errors="replace"),
    )


async def ensure_image(*, progress: Callable[[str], None] | None = None) -> str:
    """The tag of the image, built first when it is missing."""
    tool = require_container_tool()
    tag = image_tag()
    async with _build_lock:
        code, out, err = await _run(tool, "system", "status")
        if code != 0:
            raise BrowserUnavailable(
                "Apple's container service is not running; start it with "
                f"`container system start` ({(err or out).strip()[-500:]})"
            )
        code, _out, _err = await _run(tool, "image", "inspect", tag)
        if code == 0:
            return tag
        say = progress or (lambda line: print(line, file=sys.stderr, flush=True))
        say(
            f"building the isolated browser image {tag} (Debian + chromium; a few "
            "minutes, once)"
        )
        code, out, err = await _run(
            tool,
            "build",
            "--tag",
            tag,
            "--file",
            str(CONTAINER_DIR / "Containerfile"),
            str(CONTAINER_DIR),
            timeout=BUILD_TIMEOUT_S,
        )
        if code != 0:
            raise BrowserUnavailable(
                f"the browser image could not be built (exit {code}):\n"
                f"{(err or out).strip()[-2000:]}"
            )
        say(f"built {tag}")
    return tag


def run_arguments(*, name: str, tag: str) -> list[str]:
    """The ``container run`` arguments of one browser container."""
    return [
        "run",
        "--detach",
        "--rm",
        "--name",
        name,
        "--label",
        LABEL,
        "--memory",
        MEMORY,
        "--read-only",
        "--user",
        "0",
        "--tmpfs",
        "/profile",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/home/browser",
        "--cap-drop",
        "ALL",
        "--cap-add",
        "CAP_NET_ADMIN",
        "--cap-add",
        "CAP_SETUID",
        "--cap-add",
        "CAP_SETGID",
        "--shm-size",
        "256M",
        tag,
    ]


def connect_arguments(*, name: str) -> list[str]:
    """The ``container`` arguments that join standard input and output to the
    debugging port of the Chrome in *name*."""
    return [
        "exec",
        "--interactive",
        "--user",
        BROWSER_UID,
        name,
        "socat",
        "-",
        f"TCP:127.0.0.1:{DEBUG_PORT}",
    ]


def _remove(tool: str, name: str) -> None:
    """Remove the container, blocking: it must run even when the event loop is
    being torn down by a cancellation."""
    try:
        done = subprocess.run(
            [tool, "rm", "--force", name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=STOP_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as slow:
        raise BrowserUnavailable(
            f"the browser container {name} was not removed within "
            f"{STOP_TIMEOUT_S:.0f} s; remove it with `container rm --force {name}`"
        ) from slow
    # "not found" is a container that never started or already went away
    if done.returncode != 0 and "not found" not in done.stderr:
        raise BrowserUnavailable(
            f"the browser container {name} was not removed "
            f"({done.stderr.strip()[-500:]}); remove it with "
            f"`container rm --force {name}`"
        )


class _Bridge:
    """A Unix socket whose every connection is one command's input and output.

    It runs on a thread with an event loop of its own: the caller's loop can stand
    still for seconds (a page extraction that loads its models), and a bridge on
    that loop would stand still with it and make Chrome look dead.
    """

    def __init__(self, command: list[str], *, path: Path) -> None:
        self._command = command
        self._path = path
        self._open: set[asyncio.Task[None]] = set()
        self._started: Future[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = (
            Future()
        )
        self._thread = threading.Thread(
            target=lambda: asyncio.run(self._serve()), name="chrome-bridge", daemon=True
        )

    async def start(self) -> None:
        self._thread.start()
        await asyncio.wrap_future(self._started)

    def stop(self) -> None:
        """End every connection and the thread. Blocking, like ``_remove``."""
        if self._thread.ident is None:
            return  # never started
        try:
            loop, ending = self._started.result(timeout=STOP_TIMEOUT_S)
        except (OSError, CancelledError):
            return  # the socket could not be opened: start() raised it
        loop.call_soon_threadsafe(ending.set)
        self._thread.join(timeout=STOP_TIMEOUT_S)

    async def _serve(self) -> None:
        try:
            server = await asyncio.start_unix_server(self._accept, path=self._path)
        except OSError as failed:
            self._started.set_exception(failed)
            return
        ending = asyncio.Event()
        self._started.set_result((asyncio.get_running_loop(), ending))
        await ending.wait()
        server.close()
        for task in self._open:
            task.cancel()
        await asyncio.gather(*self._open, return_exceptions=True)

    def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.create_task(self._join(reader, writer))
        self._open.add(task)
        task.add_done_callback(self._open.discard)

    async def _join(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Carry bytes both ways until either side ends."""
        try:
            process = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            assert process.stdin is not None and process.stdout is not None
            pumps = [
                asyncio.create_task(_pump(reader, process.stdin)),
                asyncio.create_task(_pump(process.stdout, writer)),
            ]
            try:
                await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for pump in pumps:
                    pump.cancel()
                await asyncio.gather(*pumps, return_exceptions=True)
                if process.returncode is None:
                    process.kill()
                await process.wait()
        finally:
            writer.close()


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        return  # the other side hung up: the connection is over, which is the end here


async def _wait_ready(url: str, *, tool: str, name: str) -> None:
    deadline = asyncio.get_running_loop().time() + READY_TIMEOUT_S
    while True:
        try:
            await websocket_address(url, timeout=READY_REQUEST_S)
            return
        except CdpError:
            pass  # not up yet; the deadline below ends the wait
        if asyncio.get_running_loop().time() >= deadline:
            _code, logs, err = await _run(tool, "logs", "-n", "20", name)
            raise BrowserUnavailable(
                f"Chrome in {name} did not answer within {READY_TIMEOUT_S:.0f} s; "
                f"its log:\n{(logs or err).strip()}"
            )
        await asyncio.sleep(READY_POLL_S)


@asynccontextmanager
async def browser_session(
    *, progress: Callable[[str], None] | None = None
) -> AsyncIterator[BrowserSession]:
    """Start the isolated Chrome, yield its session, remove the container after.

    Raises ``BrowserUnavailable`` when Apple's ``container`` is missing or not
    running, the image cannot be built, or Chrome does not come up (the container
    is removed then too).
    """
    tool = require_container_tool()
    tag = await ensure_image(progress=progress)
    name = f"andamentum-chrome-{uuid.uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory(prefix="am-chrome-") as folder:  # mode 0700
        path = Path(folder) / "cdp.sock"
        bridge = _Bridge([tool, *connect_arguments(name=name)], path=path)
        try:
            code, out, err = await _run(tool, *run_arguments(name=name, tag=tag))
            if code != 0:
                raise BrowserUnavailable(
                    f"the browser container could not be started (exit {code}): "
                    f"{(err or out).strip()[-2000:]}"
                )
            await bridge.start()
            url = f"unix://{path}"
            await _wait_ready(url, tool=tool, name=name)
            yield BrowserSession(cdp_url=url, container=name)
        finally:
            try:
                bridge.stop()
            finally:
                _remove(tool, name)
