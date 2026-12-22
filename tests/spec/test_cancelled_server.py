"""Server behaviour when the client of a completion request goes away.

Whenever the client leaves, streaming or not, the request leaves the queue, the
upstream connection is closed and the lease is released within one second.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import time

import httpx
import pytest
import uvicorn

from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import (
    BODIES,
    CHAT,
    COMPLETIONS,
    HEAD,
    JSON,
    MSG,
    Call,
    Upstream,
    assert_ended_quietly,
    assert_silent,
    queued,
    release,
    serving,
    track,
)
from tests.spec.shutdown_support import DeadProcess, eventually

# (body additions, settings): the non-streaming request and three keepalive intervals.
FORMS = [
    pytest.param({}, {}, id="plain"),
    pytest.param({"stream": True}, {"sse_keepalive_seconds": 5}, id="stream-5"),
    pytest.param({"stream": True}, {"sse_keepalive_seconds": 0}, id="stream-0"),
    pytest.param({"stream": True}, {"sse_keepalive_seconds": 0.05}, id="stream-0.05"),
]


# --------------------------------------------------------------------------- AC-12

@pytest.mark.parametrize("extra,options", FORMS)
async def test_ac12_leaving_while_waiting_for_a_gpu(caplog, extra, options):
    """A client that leaves while the GPU is awaited leaves the queue and causes no GPU start."""
    up = Upstream()
    async with serving(up, burst_coalesce_seconds=0.5, **options) as (app, m, b):
        call = Call(app, CHAT, {**MSG, **extra})
        await eventually(lambda: queued(m) == 1, what="one queued request")
        await asyncio.sleep(0.15)
        call.gone.set()
        await eventually(lambda: queued(m) == 0 and call.task.done(), 1,
                         "an empty queue and a finished request")
        assert_ended_quietly(call)

        await asyncio.sleep(0.5)
        assert b.calls == []
        assert up.requests == 0
        assert_silent(caplog)


# --------------------------------------------------------------------------- AC-13

@pytest.mark.parametrize("path", [CHAT, COMPLETIONS])
@pytest.mark.parametrize("extra,options", FORMS)
async def test_ac13_leaving_while_the_upstream_is_silent(caplog, path, extra, options):
    """A client that leaves while the model is silent closes the upstream and frees the lease."""
    up = Upstream()
    async with serving(up, **options) as (app, m, b):
        call = Call(app, path, {**BODIES[path], **extra})
        await eventually(lambda: up.requests == 1, what="the upstream request")
        await asyncio.sleep(0.15)
        assert m.in_flight == 1
        call.gone.set()
        await eventually(lambda: m.in_flight == 0 and up.closed == 1 and call.task.done(), 1,
                         "a released lease, a closed upstream and a finished request")
        assert_ended_quietly(call)
        assert_silent(caplog)


# --------------------------------------------------------------------------- AC-14

@pytest.mark.parametrize("ending", ["disconnect", "cancel", "answered"])
@pytest.mark.parametrize("extra,options", FORMS)
async def test_ac14_lease_is_released_although_the_manager_is_busy(extra, options, ending):
    """A lease is released even if the request is cancelled again while the release has to wait."""
    up = Upstream(rest=JSON)
    async with serving(up, **options) as (app, m, b):
        call = Call(app, CHAT, {**MSG, **extra})
        await eventually(lambda: up.requests == 1, what="the upstream request")
        m.active_session.tunnel.process = DeadProcess()
        b.hold("reconnect")
        second = track(m.acquire())
        await asyncio.wait_for(b.reached["reconnect"].wait(), 1)

        if ending == "disconnect":
            call.gone.set()
        elif ending == "cancel":
            call.task.cancel()
        else:  # the answer arrives, then the client leaves during the release
            up.go.set()
            await asyncio.sleep(0.05)
            call.gone.set()
            call.task.cancel()
        await asyncio.sleep(0.05)
        call.task.cancel()
        b.gates["reconnect"].set()

        lease = await asyncio.wait_for(second, 1)
        await eventually(lambda: m.in_flight == 1 and call.task.done(), 1,
                         "only the second request's lease")
        await release(lease)
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-15

async def test_ac15_prewarm_endpoint_continues_after_its_client_left():
    """The GPU asked for through /admin/prewarm is started even if that client goes away."""
    async with serving(Upstream()) as (app, m, b):
        b.hold("usage")
        call = Call(app, "/admin/prewarm", {})
        await asyncio.wait_for(b.reached["usage"].wait(), 1)
        call.gone.set()
        await asyncio.sleep(0.1)
        assert queued(m) == 1
        b.gates["usage"].set()
        await eventually(lambda: m.state == RuntimeState.READY and call.task.done(), 1,
                         "a ready GPU and a finished request")
        assert b.n("create") == 1
        assert_ended_quietly(call)


# --------------------------------------------------------------------------- AC-16

async def test_ac16_leaving_before_the_body_is_read():
    """A client that leaves as the response starts still has its upstream closed and lease freed."""
    up = Upstream(first=HEAD)
    async with serving(up, sse_keepalive_seconds=5) as (app, m, b):
        call = Call(app, CHAT, {**MSG, "stream": True}, leave_at_start=True)
        done, _ = await asyncio.wait([call.task], timeout=1)
        assert done, "the request did not finish within 1s"
        await eventually(lambda: up.closed == 1 and m.in_flight == 0, 1,
                         "a closed upstream and a released lease")
        assert up.requests == 1
        assert_ended_quietly(call)


# --------------------------------------------------------------------------- AC-17

@contextlib.asynccontextmanager
async def uvicorn_running(app):
    config = uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_config=None,
                            timeout_graceful_shutdown=1)
    server = uvicorn.Server(config)
    running = asyncio.ensure_future(server.serve())
    try:
        await eventually(lambda: server.started, 5, "uvicorn startup")
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(running, 5)


async def _health_until(client, url, key, value, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        health = (await client.get(f"{url}/health")).json()
        if health[key] == value:
            return
        assert time.monotonic() < deadline, f"{key} is {health[key]}, not {value}"
        await asyncio.sleep(0.01)


async def _request(client, url, stream):
    body = {**MSG, "stream": True} if stream else MSG
    async with client.stream("POST", url + CHAT, content=json.dumps(body),
                             headers={"content-type": "application/json"}) as response:
        async for _ in response.aiter_raw():
            pass


async def _cancel_client(task) -> None:
    assert not task.done(), f"the request ended before the client left: {task!r}"
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=1)
    assert done, "the client task did not finish"


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
async def test_ac17_real_server_notices_a_client_that_left(caplog, monkeypatch, stream):
    """Behind a real uvicorn, a departed client leaves the queue and frees the upstream."""
    for name in ("colab_serve", "uvicorn", "uvicorn.error"):
        monkeypatch.setattr(logging.getLogger(name), "propagate", True)
    gc.collect()  # report leftovers of earlier tests before this one starts counting
    caplog.clear()
    up = Upstream()
    async with serving(up, burst_coalesce_seconds=0.5, sse_keepalive_seconds=5) as (app, m, b):
        async with uvicorn_running(app) as url, httpx.AsyncClient(
                trust_env=False, timeout=5) as client:
            first = track(_request(client, url, stream))
            await _health_until(client, url, "queued", 1)
            await _cancel_client(first)
            await _health_until(client, url, "queued", 0)

            second = track(_request(client, url, stream))
            await eventually(lambda: up.requests == 1, 2, "the upstream request")
            await _cancel_client(second)
            await _health_until(client, url, "in_flight", 0)
            await eventually(lambda: up.closed == 1, 1, "a closed upstream")
            assert up.requests == 1
    gc.collect()
    errors = [f"{r.name}: {r.getMessage()}" for r in caplog.records
              if r.levelno >= logging.ERROR]
    assert not errors, errors


# --------------------------------------------------------------------------- AC-18

@pytest.mark.parametrize("path", [CHAT, COMPLETIONS])
async def test_ac18_request_whose_client_stays_is_answered_as_before(path):
    """A non-streaming request whose client stays gets the upstream answer unchanged."""
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up) as (app, m, b):
        call = Call(app, path, BODIES[path])
        await asyncio.wait_for(asyncio.shield(call.task), 2)
        assert call.status == 200
        assert json.loads(call.body) == {}
        await eventually(lambda: m.in_flight == 0, 1, "a released lease")
