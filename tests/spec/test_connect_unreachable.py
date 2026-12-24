"""A request that cannot connect because its tunnel has just died is sent once more."""

from __future__ import annotations

import asyncio

import pytest

from colab_serve.colab_driver import ColabDriverError
from tests.spec.cancelled_support import (
    CHAT,
    COMPLETIONS,
    JSON,
    MSG,
    Call,
    Upstream,
    serving,
    track,
)
from tests.spec.connect_support import (
    FORMS,
    EndingProcess,
    cut,
    finish,
    keepalive_started,
    last_event,
    waiting_call,
)
from tests.spec.fake_scripts import free_port
from tests.spec.shutdown_support import assert_clean, eventually, idle_session, ticks
from tests.spec.tunnel_lost_support import lost, retry

PLAIN_OR_STREAM = [pytest.param(False, id="plain"), pytest.param(True, id="stream")]


def answering() -> Upstream:
    """A model server that answers at once."""
    up = Upstream(rest=JSON)
    up.go.set()
    return up


# --------------------------------------------------------------------------- AC-12

@pytest.mark.parametrize("path", [CHAT, COMPLETIONS])
@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac12_the_request_is_sent_again_over_a_reopened_tunnel(path, stream, interval):
    """The request waits for ssh to be reported dead, then succeeds over a new tunnel."""
    up = Upstream(rest=JSON)
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        await idle_session(m)
        p = cut(m)
        call = await waiting_call(app, p, stream, path)

        await asyncio.sleep(0.12)
        assert b.n("reconnect") == 0
        assert not call.task.done()
        p.end()

        await eventually(lambda: up.requests == 1, 1, "the request sent again")
        await asyncio.sleep(0.05)
        assert m.in_flight == 1
        up.go.set()

        await finish(call)
        assert call.status == 200
        assert call.body.endswith(b"{}"), call.body
        if stream and interval == 0.05:
            assert b": keepalive" in call.body
        assert up.requests == 1
        assert b.n("reconnect") == 1
        assert b.n("create") == 1
        assert b.n("stop") == 0
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-13

async def test_ac13_requests_that_fail_together_share_one_reconnect():
    """Each request judges the tunnel it used itself, and all of them reopen it only once."""
    up = answering()
    async with serving(up, sse_keepalive_seconds=5) as (app, m, b):
        await idle_session(m)
        p = cut(m)
        calls = [Call(app, CHAT, {**MSG, "stream": i % 2 == 0}) for i in range(5)]
        await eventually(lambda: p.waits == 5, 1, "five requests waiting for ssh to end")
        p.end()

        done, pending = await asyncio.wait([c.task for c in calls], timeout=2)
        assert not pending, f"{len(pending)} request(s) did not finish within 2s"
        for call in calls:
            await finish(call)
            assert call.status == 200
            assert call.body.endswith(b"{}"), call.body
        assert up.requests == 5
        assert b.n("reconnect") == 1
        assert b.n("create") == 1
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-14

def reopen_dead(b):
    """Every reopened tunnel has a closed port and an ssh that is reported dead 50 ms later."""
    real = b.open_tunnel

    async def open_tunnel(*args, **kwargs):
        handle = await real(*args, **kwargs)
        handle.base_url = f"http://127.0.0.1:{free_port()}"
        handle.process = EndingProcess()
        asyncio.get_running_loop().call_later(0.05, handle.process.end)
        return handle

    b.open_tunnel = open_tunnel


@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac14_the_request_is_sent_again_at_most_once(stream, interval):
    """If the second connection fails too, the request ends with a 502."""
    up = answering()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        await idle_session(m)
        reopen_dead(b)
        p = cut(m)
        call = await waiting_call(app, p, stream)
        await keepalive_started(call, stream, interval)
        p.end()

        await finish(call)
        prefix = "Upstream stream error: " if stream else "Upstream error: "
        if stream and interval == 0.05:
            assert call.status == 200
            error = last_event(call.body)["error"]
            assert error["code"] == 502
            # a late error event carries the status in front of the text
            assert error["message"].removeprefix("502 ").startswith(prefix), error
        else:
            assert call.status == 502
            assert f'"{prefix}'.encode() in call.body, call.body
        assert b.n("reconnect") == 1
        assert up.requests == 0
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-15

@pytest.mark.parametrize("stream", PLAIN_OR_STREAM)
@pytest.mark.parametrize("process", ["running", "none"])
async def test_ac15_a_tunnel_whose_ssh_is_alive_is_left_alone(monkeypatch, process, stream):
    """While ssh lives, or there is no process to watch, the request just gets the 502."""
    monkeypatch.setattr("colab_serve.scheduler.TUNNEL_EXIT_WAIT_SECONDS",
                        0.1 if process == "running" else 30)
    up = answering()
    async with serving(up, sse_keepalive_seconds=5) as (app, m, b):
        await idle_session(m)
        p = cut(m)
        tunnel = m.active_session.tunnel
        if process == "none":
            tunnel.process = None

        call = Call(app, CHAT, {**MSG, "stream": stream})
        await finish(call, 1)

        assert call.status == 502
        assert b.n("reconnect") == 0
        assert b.n("stop") == 0
        assert p.signals == 0
        assert m.active_session.tunnel is tunnel
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-16

@pytest.mark.parametrize("stream", PLAIN_OR_STREAM)
@pytest.mark.parametrize("read_head", [False, True], ids=["unread", "head-read"])
async def test_ac16_a_request_over_an_established_connection_is_not_sent_again(
        read_head, stream):
    """Once connected the request may have reached the model, even if nothing comes back."""
    connections = []
    p = None

    async def handle(reader, writer):
        connections.append(writer)
        try:
            if read_head:
                await reader.readuntil(b"\r\n\r\n")
            else:
                await asyncio.sleep(0.05)  # the client has seen the connection succeed
            p.end()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    listener = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        url = "http://127.0.0.1:%d" % listener.sockets[0].getsockname()[1]
        up = answering()
        async with serving(up, sse_keepalive_seconds=5) as (app, m, b):
            await idle_session(m)
            p = cut(m, url)

            call = Call(app, CHAT, {**MSG, "stream": stream})
            await finish(call, 1)

            assert call.status == 502
            await asyncio.sleep(0.1)
            assert len(connections) == 1
            assert b.n("reconnect") == 0
            assert up.requests == 0
            assert m.in_flight == 0
    finally:
        listener.close()
        listener.close_clients()
        await asyncio.wait_for(listener.wait_closed(), 2)


# --------------------------------------------------------------------------- AC-17

@pytest.mark.parametrize("new_start_fails", [False, True], ids=["gpu-opens", "gpu-fails"])
@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac17_a_tunnel_that_cannot_be_reopened_is_replaced_by_a_new_gpu(
        monkeypatch, stream, interval, new_start_fails):
    """The request is answered by a new GPU, or gets a 503 if that one cannot start."""
    retry(monkeypatch, 0, 5)
    up = answering()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        await idle_session(m)
        p = cut(m)
        b.fail["reconnect"] = ColabDriverError("tunnel gone")
        if new_start_fails:
            b.fail["create"] = ColabDriverError("offline")

        call = await waiting_call(app, p, stream)
        await keepalive_started(call, stream, interval)
        p.end()

        await finish(call)
        if not new_start_fails:
            assert call.status == 200
            assert call.body.endswith(b"{}"), call.body
            assert b.n("create") == 2
            assert lost(m) == 1
            assert up.requests == 1
        elif stream and interval == 0.05:
            assert call.status == 200
            error = last_event(call.body)["error"]
            assert error["code"] == 503
            assert "offline" in error["message"]
        else:
            assert call.status == 503
            assert b"offline" in call.body
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-18

@pytest.mark.parametrize("stream", PLAIN_OR_STREAM)
@pytest.mark.parametrize("drain", [False, True], ids=["shutdown", "begin_drain"])
async def test_ac18_a_shutdown_while_waiting_prevents_the_second_send(drain, stream):
    """A request is not sent again after a shutdown, which would open a GPU the user stopped."""
    up = answering()
    async with serving(up, sse_keepalive_seconds=5) as (app, m, b):
        await idle_session(m)
        p = cut(m)
        call = await waiting_call(app, p, stream)

        if drain:
            m.begin_drain()
        else:
            closing = track(m.shutdown())
            await ticks(20)
        p.end()

        await finish(call)
        assert call.status == 503
        assert b"Runtime shut down before request could start." in call.body, call.body
        if not drain:
            await asyncio.wait_for(closing, 1)

        await asyncio.sleep(0.1)
        assert b.n("create") == 1
        assert b.n("reconnect") == 0
        assert up.requests == 0
        if not drain:
            assert_clean(b, m)


# --------------------------------------------------------------------------- AC-19

@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac19_a_client_that_leaves_while_waiting_causes_no_reconnect(stream, interval):
    """When the client leaves, the wait ends at once and the request is not sent again."""
    up = answering()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        await idle_session(m)
        p = cut(m)
        call = await waiting_call(app, p, stream)

        call.gone.set()
        await finish(call)
        await eventually(lambda: m.in_flight == 0, 1, "the lease being released")

        p.end()
        await asyncio.sleep(0.1)
        assert b.n("reconnect") == 0
        assert up.requests == 0
