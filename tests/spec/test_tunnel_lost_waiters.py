"""Requests that wait for another request's attempts to reopen a dropped tunnel."""

from __future__ import annotations

import asyncio

import pytest

from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import leave, release
from tests.spec.shutdown_support import (
    assert_clean,
    eventually,
    expect_driver_error,
    settle,
    ticks,
)
from tests.spec.tunnel_lost_support import (
    ALWAYS,
    flaky,
    lost,
    retry,
    time_stops,
    with_session,
)


# --------------------------------------------------------------------------- AC-22

async def test_ac22_a_waiting_request_takes_over_the_attempts_at_once(env, monkeypatch):
    """When the trying request leaves, the waiting one tries at once and keeps the session."""
    retry(monkeypatch, 60, 30)
    b, m, old = await with_session(env)
    flaky(b, m, 1)

    first = env.spawn(m.acquire())
    await eventually(lambda: b.n("reconnect") == 1, 1, "the first attempt")
    second = env.spawn(m.acquire())
    await ticks(20)
    await leave(first)

    lease = await asyncio.wait_for(second, 1)
    assert lease.session_name == old
    assert b.n("reconnect") == 2
    assert b.n("create") == 1
    assert b.n("stop") == 0
    assert m.in_flight == 1
    await release(lease)


async def test_ac22_a_waiting_request_that_takes_over_gets_only_the_time_left(env, monkeypatch):
    """Taking over the attempts does not restart the time limit of the drop."""
    retry(monkeypatch, 2, 0.05)
    b, m, old = await with_session(env)
    flaky(b, m, ALWAYS)
    b.hold("stop")
    time_stops(b)

    first = env.spawn(m.acquire())
    await ticks(3)
    second = env.spawn(m.acquire())
    await asyncio.sleep(1.4)
    await leave(first)
    await asyncio.wait_for(b.reached["stop"].wait(), 4)
    elapsed = b.stop_times[0] - b.times[0]
    assert 1.6 <= elapsed <= 3.0, f"stopped {elapsed:.3f}s after the first attempt"

    b.gates["stop"].set()
    lease = await asyncio.wait_for(second, 1)
    assert lease.session_name != old
    await release(lease)


# --------------------------------------------------------------------------- AC-23

async def test_ac23_the_time_limit_of_a_waiting_request_counts_from_its_turn(env, monkeypatch):
    """A request whose turn comes after the limit has passed gets a new limit."""
    retry(monkeypatch, 1.5, 0.05)
    b, m, old = await with_session(env)
    flaky(b, m, 1)
    b.hold("reconnect")

    first = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    second = env.spawn(m.acquire())
    await asyncio.sleep(1.7)
    await leave(first)  # in the middle of its attempt
    await eventually(lambda: b.n("reconnect") == 2, 1, "the attempt of the second request")
    b.gates["reconnect"].set()

    lease = await asyncio.wait_for(second, 1)
    assert lease.session_name == old
    assert b.n("reconnect") == 3
    assert b.n("create") == 1
    assert b.n("stop") == 0
    await release(lease)


# --------------------------------------------------------------------------- AC-24

@pytest.mark.parametrize("closing", ["shutdown", "begin_drain"])
@pytest.mark.parametrize("failures", [0, ALWAYS], ids=["attempt-succeeds", "attempt-fails"])
@pytest.mark.parametrize("window", [60, 0], ids=["window-60", "window-0"])
async def test_ac24_closing_while_an_attempt_runs(env, monkeypatch, window, failures, closing):
    """Waiting calls fail at once, the trying one when its attempt ends; no attempt follows."""
    retry(monkeypatch, window, 0.01)
    b, m, old = await with_session(env)
    flaky(b, m, failures)
    b.hold("reconnect")

    trying = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    waiting = [env.spawn(m.acquire()), env.spawn(m.prewarm())]
    await ticks(20)

    def assert_session_left_alone():
        assert m.state == RuntimeState.READY
        assert m.active_session.session_name == old
        assert b.n("stop") == 0

    if closing == "shutdown":
        await asyncio.wait_for(m.shutdown(), 1)
    else:
        m.begin_drain()

    results = await settle(waiting, 1)
    assert all(isinstance(x, ColabDriverError) for x in results), results
    await asyncio.sleep(0.05)
    assert not trying.done()
    if closing == "begin_drain":
        assert_session_left_alone()

    b.gates["reconnect"].set()
    await expect_driver_error(trying)
    await asyncio.sleep(0.2)
    assert b.n("reconnect") == 1
    if closing == "begin_drain":
        assert_session_left_alone()
        await asyncio.wait_for(m.shutdown(final=True), 1)

    assert_clean(b, m)
    assert b.n("stop") == 1
    assert b.n("create") == 1
    assert lost(m) == 0
