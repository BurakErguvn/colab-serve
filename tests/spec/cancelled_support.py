"""Helpers for the tests about requests whose client leaves or whose task is cancelled.

`httpx.ASGITransport` cannot report that the client is gone, so the app is called
through plain ASGI (`Call`) in front of a fake model server (`Upstream`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

from colab_serve.server import create_app
from tests.spec.shutdown_support import LedgerBackend, settings

HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
JSON = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n"
        b"Connection: close\r\n\r\n{}")
CHAT = "/v1/chat/completions"
COMPLETIONS = "/v1/completions"
MSG = {"messages": [{"role": "user", "content": "x"}]}
BODIES = {CHAT: MSG, COMPLETIONS: {"prompt": "x"}}


# --------------------------------------------------------------------------- manager helpers

def queued(m) -> int:
    return m.get_status()["queued"]


async def leave(*tasks) -> None:
    """Cancel the tasks and wait for them; each one must end with CancelledError."""
    if not tasks:
        return
    for task in tasks:
        task.cancel()
    _, pending = await asyncio.wait(tasks, timeout=1)
    assert not pending, f"{len(pending)} cancelled request(s) did not finish within 1s"
    assert all(task.cancelled() for task in tasks), "a cancelled request returned a result"


async def release(*leases) -> None:
    for lease in leases:
        await asyncio.wait_for(lease.release(), 1)


def assert_silent(caplog) -> None:
    """No record of level WARNING or higher from the `colab_serve` loggers."""
    loud = [f"{r.levelname} {r.name}: {r.getMessage()}" for r in caplog.records
            if r.name.split(".")[0] == "colab_serve" and r.levelno >= logging.WARNING]
    assert not loud, loud


# --------------------------------------------------------------------------- server harness

_live: list[asyncio.Future] = []  # request tasks to clean up when `serving` ends


def track(coro) -> asyncio.Future:
    task = asyncio.ensure_future(coro)
    _live.append(task)
    return task


class Upstream:
    """Fake llama-server: writes `first`, then `rest` once `go` is set."""

    def __init__(self, first=b"", rest=b""):
        self.first, self.rest, self.go = first, rest, asyncio.Event()
        self.requests = self.closed = 0  # closed: the client side hung up first

    async def handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            size = next(int(line.split(b":")[1]) for line in head.lower().split(b"\r\n")
                        if line.startswith(b"content-length:"))
            await reader.readexactly(size)
            self.requests += 1
            writer.write(self.first)
            go = asyncio.ensure_future(self.go.wait())
            gone = asyncio.ensure_future(reader.read(1))
            try:
                await asyncio.wait({go, gone}, return_when=asyncio.FIRST_COMPLETED)
                self.closed += gone.done()
            finally:
                go.cancel()
                gone.cancel()
                await asyncio.gather(go, gone, return_exceptions=True)
            writer.write(self.rest)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass  # hung up before the request was complete
        finally:
            writer.close()


class UrlBackend(LedgerBackend):
    url = ""

    async def open_tunnel(self, *args, **kwargs):
        handle = await super().open_tunnel(*args, **kwargs)
        handle.base_url = self.url
        return handle


class Call:
    """One request through plain ASGI; its client leaves when `gone` is set."""

    def __init__(self, app, path, body, leave_at_start=False):
        self.gone, self.sent = asyncio.Event(), []
        unread = [{"type": "http.request", "body": json.dumps(body).encode(),
                   "more_body": False}]

        async def receive():
            if unread:
                return unread.pop()
            await self.gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if leave_at_start:
                self.gone.set()
            await asyncio.sleep(0)
            self.sent.append(message)

        self.task = track(app({
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
            "raw_path": path.encode(), "root_path": "", "query_string": b"",
            "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}, receive, send))

    @property
    def status(self):
        return next(m["status"] for m in self.sent if m["type"] == "http.response.start")

    @property
    def body(self):
        return b"".join(m.get("body", b"") for m in self.sent)


def assert_ended_quietly(call: Call) -> None:
    """The app returned normally; a server would have nothing to log."""
    assert call.task.done(), "the request task is still running"
    assert not call.task.cancelled(), "the app let CancelledError escape"
    assert call.task.exception() is None, f"the app raised {call.task.exception()!r}"


@contextlib.asynccontextmanager
async def serving(upstream, **overrides):
    """(app, manager, backend); a server in front of `upstream`, without a GPU so far."""
    listener = await asyncio.start_server(upstream.handle, "127.0.0.1", 0)
    b = UrlBackend()
    b.url = "http://127.0.0.1:%d" % listener.sockets[0].getsockname()[1]
    app = create_app(settings=settings(**{"preset": "devstral-small", "orphan_check_seconds": 0,
                                          **overrides}), backend=b)
    _live.clear()
    try:
        async with app.router.lifespan_context(app):
            try:
                yield app, app.state.manager, b
            finally:
                for gate in b.gates.values():
                    gate.set()
                upstream.go.set()
                for task in _live:
                    task.cancel()
                if _live:
                    done, _ = await asyncio.wait(_live, timeout=2)
                    for task in done:
                        if not task.cancelled():
                            task.exception()  # mark as retrieved
                _live.clear()
    finally:
        upstream.go.set()
        listener.close()
        listener.close_clients()
        await asyncio.wait_for(listener.wait_closed(), 2)
