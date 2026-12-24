"""Reopening a dropped tunnel: the attempts, their time limit, and what interrupts them."""

from __future__ import annotations

import asyncio

import pytest

from colab_serve.colab_driver import AuthRequiredError, ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import leave, release
from tests.spec.orphan_support import start
from tests.spec.shutdown_support import assert_clean, eventually, settle, ticks
from tests.spec.tunnel_lost_support import (
    ALWAYS,
    flaky,
    get_lease,
    lost,
    retry,
    time_stops,
    with_session,
)


async def first_attempt(b):
    """Wait until the first attempt has been made and has failed."""
    await eventually(lambda: b.n("reconnect") == 1, 1, "the first attempt")
    await ticks(20)


# --------------------------------------------------------------------------- AC-12

@pytest.mark.parametrize("exc", [
    ColabDriverError("x"), AuthRequiredError("x"), OSError("x"), TimeoutError(),
], ids=["driver", "auth", "os", "timeout"])
async def test_ac12_the_session_is_kept_when_a_later_attempt_succeeds(env, monkeypatch, exc):
    """Every kind of error is tried again, and all waiting requests share the attempts."""
    retry(monkeypatch, 5, 0.02)
    b, m, old = await with_session(env)
    flaky(b, m, 3, exc)

    requests = [env.spawn(m.acquire()) for _ in range(5)]
    prewarm = env.spawn(m.prewarm())
    *leases, status = await settle([*requests, prewarm], 1)

    assert not any(isinstance(x, BaseException) for x in leases), leases
    assert [lease.session_name for lease in leases] == [old] * 5
    assert status["state"] == "ready"
    assert m.active_session.session_name == old
    assert b.n("reconnect") == 4
    assert b.n("create") == 1
    assert b.n("stop") == 0
    assert m.in_flight == 5
    assert m.state == RuntimeState.READY
    await release(*leases)


# --------------------------------------------------------------------------- AC-13

async def test_ac13_attempts_are_spaced_and_end_with_the_time_limit(env, monkeypatch):
    """No attempt starts after the limit, and the stop follows the last one at once."""
    retry(monkeypatch, 2, 1.2)
    b, m, old = await with_session(env)
    flaky(b, m, ALWAYS)
    b.hold("stop")
    time_stops(b)

    request = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["stop"].wait(), 4)

    times = b.times
    assert len(times) == 2, f"{len(times)} attempts"  # a third one would be due at 2.4 s
    assert times[1] - times[0] >= 1.15
    assert b.stop_times[0] - times[1] <= 0.5

    b.gates["stop"].set()
    lease = await asyncio.wait_for(request, 1)
    assert lease.session_name != old
    assert lost(m) == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-14

async def test_ac14_no_wait_when_the_next_attempt_would_be_too_late(env, monkeypatch):
    """If the delay reaches past the limit, the session is given up without waiting."""
    retry(monkeypatch, 2, 3)
    b, m, old = await with_session(env)
    flaky(b, m, ALWAYS)

    lease = await get_lease(m, 1.5)
    assert lease.session_name != old
    assert b.n("reconnect") == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-15

async def test_ac15_a_running_attempt_is_not_cut_off_by_the_time_limit(env, monkeypatch):
    """An attempt still running when the limit passes may finish and keep the session."""
    retry(monkeypatch, 0.2, 0.05)
    b, m, old = await with_session(env)
    flaky(b, m, 0)
    b.hold("reconnect")

    request = env.spawn(m.acquire())
    await asyncio.sleep(0.4)
    assert not request.done()
    assert b.n("stop") == 0

    b.gates["reconnect"].set()
    lease = await asyncio.wait_for(request, 1)
    assert lease.session_name == old
    assert b.n("reconnect") == 1
    assert not b.cancelled
    await release(lease)


# --------------------------------------------------------------------------- AC-16

async def test_ac16_leaving_between_attempts_ends_them_and_the_next_request_tries_at_once(
        env, monkeypatch):
    """While waiting the GPU shows as ready; without a request nothing is tried or stopped."""
    retry(monkeypatch, 60, 30)
    b, m, old = await with_session(env)
    flaky(b, m, 1)

    request = env.spawn(m.acquire())
    await first_attempt(b)
    status = m.get_status()
    assert status["state"] == "ready"
    assert old in status["active_session"].values()
    assert status["in_flight"] == 0

    await leave(request)
    await asyncio.sleep(0.2)
    assert b.n("reconnect") == 1
    assert b.n("stop") == 0
    assert m.state == RuntimeState.READY

    lease = await get_lease(m)
    assert lease.session_name == old
    assert b.n("reconnect") == 2
    await release(lease)


# --------------------------------------------------------------------------- AC-17

async def test_ac17_a_new_request_does_not_restart_the_time_limit(env, monkeypatch):
    """The limit belongs to the drop: a request arriving within it gets only what is left."""
    retry(monkeypatch, 2, 0.05)
    b, m, old = await with_session(env)
    flaky(b, m, ALWAYS)
    b.hold("stop")
    time_stops(b)

    first = env.spawn(m.acquire())
    await asyncio.sleep(1.4)
    await leave(first)
    second = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["stop"].wait(), 4)
    elapsed = b.stop_times[0] - b.times[0]
    # A limit restarted by the second request would end after 3.3 s at the earliest.
    assert 1.6 <= elapsed <= 3.0, f"stopped {elapsed:.3f}s after the first attempt"

    b.gates["stop"].set()
    lease = await asyncio.wait_for(second, 1)
    assert lease.session_name != old
    await release(lease)


async def test_ac17_a_drop_after_a_successful_reconnect_gets_a_full_time_limit(env, monkeypatch):
    """A successful reconnect ends the drop, so the next drop starts a new limit."""
    retry(monkeypatch, 2, 0.1)
    b, m, old = await with_session(env)
    flaky(b, m, 1)
    lease = await get_lease(m, 4)
    assert lease.session_name == old
    await release(lease)

    await asyncio.sleep(1.5)
    flaky(b, m, 7)
    lease = await get_lease(m, 4)
    assert lease.session_name == old
    assert b.n("stop") == 0
    await release(lease)


async def test_ac17_a_request_after_the_limit_has_passed_starts_a_new_one(env, monkeypatch):
    """An expired limit left by a request that went away is not applied to a later request."""
    retry(monkeypatch, 2, 0.05)
    b, m, old = await with_session(env)
    flaky(b, m, 4)

    first = env.spawn(m.acquire())
    await first_attempt(b)
    await leave(first)
    await asyncio.sleep(2.2)

    lease = await get_lease(m, 3)
    assert lease.session_name == old
    assert b.n("stop") == 0
    await release(lease)


# --------------------------------------------------------------------------- AC-18

async def waiting_between_attempts(env, monkeypatch):
    """Three calls waiting on a dropped tunnel, in the pause after the first attempt."""
    retry(monkeypatch, 60, 30)
    b, m, old = await with_session(env)
    flaky(b, m, ALWAYS)
    calls = [env.spawn(m.acquire())]
    await eventually(lambda: b.n("reconnect") == 1, 1, "the first attempt")
    calls += [env.spawn(m.acquire()), env.spawn(m.prewarm())]
    await ticks(20)
    return b, m, old, calls


def assert_all_refused(results):
    assert all(isinstance(x, ColabDriverError) for x in results), results


def assert_closed_after_one_attempt(b, m):
    assert_clean(b, m)
    assert b.n("reconnect") == 1
    assert b.n("stop") == 1
    assert lost(m) == 0


async def test_ac18_shutdown_between_attempts_answers_at_once(env, monkeypatch):
    """Shutdown does not wait for the next attempt; every waiting call fails right away."""
    b, m, _, calls = await waiting_between_attempts(env, monkeypatch)

    await asyncio.wait_for(m.shutdown(), 1)
    assert_all_refused(await settle(calls, 1))
    assert_closed_after_one_attempt(b, m)


async def test_ac18_begin_drain_between_attempts_keeps_the_session_until_shutdown(
        env, monkeypatch):
    """The drain fails the waiting calls at once and leaves the session to the final shutdown."""
    b, m, old, calls = await waiting_between_attempts(env, monkeypatch)

    m.begin_drain()
    assert_all_refused(await settle(calls, 1))
    assert m.state == RuntimeState.READY
    assert m.active_session.session_name == old
    assert b.n("stop") == 0

    await asyncio.wait_for(m.shutdown(final=True), 1)
    assert_closed_after_one_attempt(b, m)


# --------------------------------------------------------------------------- AC-19

async def test_ac19_the_gpu_is_not_idle_while_a_request_waits_for_an_attempt(env, monkeypatch):
    """The idle timeout does not stop a session that a request is trying to reconnect."""
    retry(monkeypatch, 5, 0.4)
    b, m, old = await with_session(env, idle_timeout_seconds=0.2)
    flaky(b, m, 1)

    request = env.spawn(m.acquire())
    await eventually(lambda: b.n("reconnect") == 1, 1, "the first attempt")
    await start(m)
    lease = await asyncio.wait_for(request, 1)
    assert lease.session_name == old
    assert b.n("stop") == 0

    await asyncio.sleep(0.3)
    assert m.state == RuntimeState.READY
    await release(lease)
    await eventually(lambda: m.state == RuntimeState.STOPPED, 2, "idle stop")
