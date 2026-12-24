"""Helpers for the tests about the first connection to a GPU and about unreachable requests.

`connect_fails` makes the first tunnel attempts fail. `cut` gives the active session a
tunnel whose port is closed and whose `ssh` still looks alive until `EndingProcess.end`
is called.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import httpx
import pytest

from colab_serve.colab_driver import ColabDriverError, TunnelHandle
from tests.spec.cancelled_support import BODIES, CHAT, Call, assert_ended_quietly
from tests.spec.fake_scripts import free_port
from tests.spec.shutdown_support import eventually

# (stream, sse_keepalive_seconds)
FORMS = [
    pytest.param(False, 5, id="plain"),
    pytest.param(True, 5, id="stream-5"),
    pytest.param(True, 0.05, id="stream-0.05"),
]


def connect_fails(b, n, exc=None):
    """The first `n` attempts fail; call it before the first acquire.

    `b.times` records when each attempt began and `b.forced` its `force` argument.
    """
    real, left, b.times, b.forced = b.open_tunnel, [n], [], []

    async def open_tunnel(*args, force=False, **kw):
        b.times.append(time.monotonic())
        b.forced.append(force)
        number = len(b.times)
        handle = await real(*args, force=force, **kw)
        if left[0] > 0:
            left[0] -= 1
            raise exc or ColabDriverError(f"no route {number}")
        return handle

    b.open_tunnel = open_tunnel


class EndingProcess:
    """An `ssh` that has died, although its exit is only reported once `end()` is called."""

    returncode = None

    def __init__(self):
        self.over, self.waits, self.signals = asyncio.Event(), 0, 0

    def end(self):
        self.returncode = -9
        self.over.set()

    async def wait(self):  # the waiters wake up 0.1 s apart
        n, self.waits = self.waits, self.waits + 1
        await self.over.wait()
        await asyncio.sleep(n * 0.1)
        return self.returncode

    def send_signal(self, sig=None):
        self.signals += 1
        self.end()

    kill = terminate = send_signal


def cut(m, url=None) -> EndingProcess:
    """Give the active tunnel a closed port (or `url`) and a process that looks alive."""
    p = EndingProcess()
    m.active_session.tunnel = TunnelHandle(
        local_port=1, remote_port=2, process=p,
        base_url=url or f"http://127.0.0.1:{free_port()}")
    return p


def logged(caplog) -> str:
    """The text of every `colab_serve` record of level WARNING or higher."""
    formatter = logging.Formatter()
    return "\n".join(
        formatter.format(r) for r in caplog.records
        if r.name.split(".")[0] == "colab_serve" and r.levelno >= logging.WARNING)


async def health(app) -> dict:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return (await asyncio.wait_for(client.get("/health"), 1)).json()


async def finish(call, timeout: float = 1.0) -> None:
    done, _ = await asyncio.wait([call.task], timeout=timeout)
    assert done, f"the request did not finish within {timeout}s"
    assert_ended_quietly(call)


def last_event(body: bytes) -> dict:
    events = [e for e in body.replace(b"\r\n", b"\n").split(b"\n\n") if e.strip()]
    assert events and events[-1].startswith(b"data:"), body
    return json.loads(events[-1][len(b"data:"):])


async def waiting_call(app, p: EndingProcess, stream: bool, path: str = CHAT) -> Call:
    """Send a request over a cut tunnel and wait until it waits for `ssh` to end."""
    call = Call(app, path, {**BODIES[path], "stream": stream})
    await eventually(lambda: p.waits == 1, 1, "the request waiting for ssh to end")
    return call


async def keepalive_started(call: Call, stream: bool, interval: float) -> None:
    """With a short keepalive interval, wait until the response has started."""
    if stream and interval < 1:
        await eventually(lambda: b": keepalive" in call.body, 1, "a keepalive")
