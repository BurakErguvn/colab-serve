"""Connecting to a new GPU: the tunnel is tried again before the GPU is given up."""

from __future__ import annotations

import asyncio

import pytest

from colab_serve import colab_driver, scheduler
from colab_serve.colab_driver import AuthRequiredError, ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import CHAT, JSON, MSG, Call, Upstream, leave, release, serving
from tests.spec.connect_support import (
    FORMS,
    connect_fails,
    finish,
    health,
    last_event,
    logged,
)
from tests.spec.shutdown_support import (
    assert_clean,
    eventually,
    expect_driver_error,
    settle,
    ticks,
)
from tests.spec.tunnel_lost_support import (
    ALWAYS,
    count_turns,
    retry,
    turns,
)


async def first_attempt(b):
    """Wait until the first attempt has been made and has failed."""
    await eventually(lambda: len(b.times) == 1, 1, "the first attempt")
    await ticks(20)


# --------------------------------------------------------------------------- AC-1

def test_ac1_the_waiting_times_have_their_documented_values():
    """A dropped or new tunnel is tried for 60 s, 5 s apart; ssh gets 2 s to end, 30 s to start."""
    assert scheduler.TUNNEL_RETRY_WINDOW_SECONDS == 60.0
    assert scheduler.TUNNEL_RETRY_DELAY_SECONDS == 5.0
    assert scheduler.TUNNEL_EXIT_WAIT_SECONDS == 2.0
    assert colab_driver.TUNNEL_READY_TIMEOUT_SECONDS == 30.0


@pytest.mark.parametrize("exc", [
    None, AuthRequiredError("x"), OSError("x"), TimeoutError(),
], ids=["driver", "auth", "os", "timeout"])
async def test_ac1_the_new_gpu_is_kept_when_a_later_attempt_succeeds(
        env, monkeypatch, caplog, exc):
    """Every kind of error is tried again on the same GPU, forcing all attempts but the first."""
    retry(monkeypatch, 5, 0.02)
    b, m = env.new()
    connect_fails(b, 3, exc)

    requests = [env.spawn(m.acquire()) for _ in range(3)]
    prewarm = env.spawn(m.prewarm())
    *leases, status = await settle([*requests, prewarm], 1)

    assert not any(isinstance(x, BaseException) for x in leases), leases
    name = leases[0].session_name
    assert [lease.session_name for lease in leases] == [name] * 3
    assert status["state"] == "ready"
    assert m.active_session.session_name == name
    assert b.forced == [False, True, True, True]
    assert b.n("create") == 1
    assert b.n("bootstrap") == 1
    assert b.n("stop") == 0
    assert m.in_flight == 3
    if exc is None:
        text = logged(caplog)
        for wanted in (name, "no route 1", "no route 2", "no route 3"):
            assert wanted in text, f"{wanted!r} was not logged: {text!r}"
    await release(*leases)


# --------------------------------------------------------------------------- AC-2

async def test_ac2_giving_up_stops_the_session_and_reports_the_last_error(
        env, monkeypatch, caplog):
    """After the time limit the GPU is stopped, then the waiting request gets the last error."""
    retry(monkeypatch, 0.5, 0.3)
    b, m = env.new()
    connect_fails(b, ALWAYS)
    b.hold("stop")

    request = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    await asyncio.sleep(0.05)
    assert not request.done(), "the error was returned before the stop had finished"
    assert m.state == RuntimeState.STARTING
    assert len(b.times) == 2
    assert b.times[1] - b.times[0] >= 0.28

    b.gates["stop"].set()
    error = await expect_driver_error(request)
    assert "no route 2" in str(error)
    text = logged(caplog)
    assert "no route 1" in text and "no route 2" in text, text
    assert b.n("create") == 1
    assert m.get_status()["history"] == []
    assert_clean(b, m)

    del b.open_tunnel  # the connection works again
    lease = await asyncio.wait_for(m.acquire(), 1)
    assert b.n("create") == 2
    await release(lease)


# --------------------------------------------------------------------------- AC-3

async def test_ac3_no_wait_when_the_next_attempt_would_be_too_late(env, monkeypatch):
    """If the delay reaches past the time limit, the GPU is given up without waiting."""
    retry(monkeypatch, 2, 3)
    b, m = env.new()
    connect_fails(b, ALWAYS)

    await expect_driver_error(env.spawn(m.acquire()), 1)
    assert len(b.times) == 1
    assert_clean(b, m)


# --------------------------------------------------------------------------- AC-4

async def test_ac4_a_running_attempt_is_not_cut_off_by_the_time_limit(env, monkeypatch):
    """An attempt still running when the time limit passes may finish and keep the GPU."""
    retry(monkeypatch, 0.1, 0.02)
    b, m = env.new()
    connect_fails(b, 0)
    b.hold("tunnel")

    request = env.spawn(m.acquire())
    await asyncio.sleep(0.3)
    assert not request.done()
    assert b.n("stop") == 0

    b.gates["tunnel"].set()
    lease = await asyncio.wait_for(request, 1)
    assert len(b.times) == 1
    assert not b.cancelled
    await release(lease)


# --------------------------------------------------------------------------- AC-5

async def everyone_leaves_after_the_first_attempt(env, monkeypatch, window, failures):
    retry(monkeypatch, window, 0.3)
    b, m = env.new()
    connect_fails(b, failures)
    request = env.spawn(m.acquire())
    await first_attempt(b)
    await leave(request)
    assert m.state == RuntimeState.STARTING
    return b, m


async def test_ac5_the_attempts_go_on_without_a_waiting_request_and_succeed(env, monkeypatch):
    """A GPU that was asked for is still connected to after every request has left."""
    b, m = await everyone_leaves_after_the_first_attempt(env, monkeypatch, 60, 1)

    await eventually(lambda: m.state == RuntimeState.READY, 1, "a ready GPU")
    assert b.n("stop") == 0
    assert len(b.times) == 2
    assert b.n("create") == 1


async def test_ac5_the_attempts_go_on_without_a_waiting_request_and_give_up(env, monkeypatch):
    """Without a waiting request the GPU is still stopped when the time limit is reached."""
    b, m = await everyone_leaves_after_the_first_attempt(env, monkeypatch, 0.5, ALWAYS)

    await eventually(lambda: m.state == RuntimeState.STOPPED, 2, "a stopped GPU")
    assert b.n("stop") == 1
    assert not b.server
    assert len(b.times) == 2
    assert b.n("create") == 1


# --------------------------------------------------------------------------- AC-6

async def waiting_between_attempts(env, monkeypatch):
    """Three calls waiting for a new GPU, in the pause after the first attempt."""
    retry(monkeypatch, 60, 30)
    b, m = env.new()
    connect_fails(b, ALWAYS)
    calls = [env.spawn(m.acquire())]
    await first_attempt(b)
    calls += [env.spawn(m.acquire()), env.spawn(m.prewarm())]
    await ticks(20)

    status = m.get_status()
    assert status["state"] == "starting"
    assert status["active_session"] is None
    assert status["queued"] == 3
    return b, m, calls


def assert_closed_after_one_attempt(b, m):
    assert len(b.times) == 1
    assert b.n("stop") == 1
    assert b.n("stopped") == 1
    assert_clean(b, m)


async def test_ac6_shutdown_between_attempts_answers_at_once(env, monkeypatch):
    """Shutdown does not wait for the next attempt; every waiting call fails right away."""
    b, m, calls = await waiting_between_attempts(env, monkeypatch)

    await asyncio.wait_for(m.shutdown(), 1)
    results = await settle(calls, 1)
    assert all(isinstance(x, ColabDriverError) for x in results), results
    assert_closed_after_one_attempt(b, m)


async def test_ac6_begin_drain_between_attempts_answers_at_once(env, monkeypatch):
    """A drain ends the pause between attempts; the session is stopped exactly once."""
    b, m, calls = await waiting_between_attempts(env, monkeypatch)

    m.begin_drain()
    results = await settle(calls, 1)
    assert all(isinstance(x, ColabDriverError) for x in results), results
    await asyncio.wait_for(m.shutdown(final=True), 1)
    assert_closed_after_one_attempt(b, m)


# --------------------------------------------------------------------------- AC-7

def hide_cancellation(b):
    """A cancelled attempt ends with a driver error instead of the cancellation."""
    real = b.open_tunnel

    async def open_tunnel(*args, **kwargs):
        try:
            return await real(*args, **kwargs)
        except asyncio.CancelledError:
            raise ColabDriverError("cut") from None

    b.open_tunnel = open_tunnel


@pytest.mark.parametrize("swallow", [False, True], ids=["cancelled", "other-error"])
@pytest.mark.parametrize("drain", [False, True], ids=["shutdown", "begin_drain"])
@pytest.mark.parametrize("held", ["tunnel", "reconnect"])
async def test_ac7_shutdown_cuts_a_running_attempt(env, monkeypatch, held, drain, swallow):
    """Shutdown interrupts an attempt in progress and no further attempt is made."""
    retry(monkeypatch, 60, 0.01)
    b, m = env.new()
    connect_fails(b, ALWAYS)
    if swallow:
        hide_cancellation(b)
    b.hold(held)  # "tunnel" is the first attempt, "reconnect" every later one
    made = 1 if held == "tunnel" else 2

    request = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached[held].wait(), 1)
    assert len(b.times) == made

    if drain:
        m.begin_drain()
        await asyncio.wait_for(m.shutdown(final=True), 1)
    else:
        await asyncio.wait_for(m.shutdown(), 1)
    await expect_driver_error(request)

    await asyncio.sleep(0.1)
    assert len(b.times) == made
    assert b.n("stop") == 1
    assert_clean(b, m)


# --------------------------------------------------------------------------- AC-8

async def shut_down_and_settle(env, m, request, ctx=""):
    """Shut down, giving back the lease if the request got one; the request must end."""
    closing = env.spawn(m.shutdown())
    [result] = await settle([request], 1)
    if isinstance(result, BaseException):
        assert isinstance(result, ColabDriverError), f"{ctx}: {result!r}"
    else:
        await asyncio.wait_for(result.release(), 1)
    await asyncio.wait_for(closing, 1)


@pytest.mark.parametrize("failures", [2, ALWAYS], ids=["connects", "never-connects"])
async def test_ac8_shutdown_is_clean_at_every_point_of_the_attempts(env, monkeypatch, failures):
    """Whenever shutdown arrives while connecting, nothing is left behind or tried again."""
    retry(monkeypatch, 60, 0)

    def start():
        b, m = env.new(shutdown_timeout_seconds=1)
        connect_fails(b, failures)
        return b, m, env.spawn(m.acquire())

    b, m, request = start()
    total = await count_turns(m, request, 80)
    await shut_down_and_settle(env, m, request, "probe")

    for k in range(1, total + 3):
        ctx = f"shutdown after {k} turns"
        b, m, request = start()
        await turns(m, k, ctx)
        await shut_down_and_settle(env, m, request, ctx)
        assert_clean(b, m, ctx)

        made = len(b.times)
        await ticks(20)
        assert len(b.times) == made, ctx
        assert_clean(b, m, ctx)


# --------------------------------------------------------------------------- AC-9

async def held_after_the_first_attempt(app, b, stream):
    """Send a request and check `/health` while its GPU is still being connected to."""
    b.hold("reconnect")
    call = Call(app, CHAT, {**MSG, "stream": stream})
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    assert (await health(app))["runtime_state"] == "starting"
    b.gates["reconnect"].set()
    return call


@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac9_the_request_waits_until_the_connection_succeeds(monkeypatch, stream, interval):
    """A request is answered once a later attempt succeeds, with keepalives meanwhile."""
    retry(monkeypatch, 5, 0.15)
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        connect_fails(b, 2)
        call = await held_after_the_first_attempt(app, b, stream)

        await finish(call)
        assert call.status == 200
        assert call.body.endswith(b"{}"), call.body
        if stream and interval == 0.05:
            assert call.body.count(b": keepalive") >= 3, call.body
        assert b.n("create") == 1
        assert up.requests == 1
        assert m.in_flight == 0


@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac9_the_request_gets_the_last_error_when_no_attempt_succeeds(
        monkeypatch, stream, interval):
    """A request whose GPU cannot be connected to ends with a 503 carrying the last error."""
    retry(monkeypatch, 0.5, 0.3)
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        connect_fails(b, ALWAYS)
        call = await held_after_the_first_attempt(app, b, stream)

        await finish(call)
        if stream and interval == 0.05:
            assert call.status == 200
            assert call.body.count(b": keepalive") >= 3, call.body
            error = last_event(call.body)["error"]
            assert error["code"] == 503
            assert "no route 2" in error["message"]
        else:
            assert call.status == 503
            assert b"no route 2" in call.body
        assert b.n("create") == 1
        assert b.n("stop") == 1
        assert up.requests == 0
        assert m.in_flight == 0
