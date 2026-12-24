"""A dropped tunnel that cannot be reopened: the session is stopped and a new GPU starts."""

from __future__ import annotations

import asyncio
import logging

import pytest
import pytest_asyncio

from colab_serve import scheduler
from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import leave, release
from tests.spec.orphan_support import OrphanEnv, start
from tests.spec.shutdown_support import (
    error_text,
    eventually,
    expect_driver_error,
    lease_of,
    settle,
    ticks,
)
from tests.spec.tunnel_lost_support import get_lease, lose, lost, retry, with_session


@pytest_asyncio.fixture
async def oenv():
    e = OrphanEnv()
    yield e
    await e.close()


# --------------------------------------------------------------------------- AC-1

def test_ac1_default_retry_window_and_delay():
    """A dropped tunnel is tried for 60 seconds, with 5 seconds between attempts."""
    assert scheduler.TUNNEL_RETRY_WINDOW_SECONDS == 60.0
    assert scheduler.TUNNEL_RETRY_DELAY_SECONDS == 5.0


@pytest.mark.parametrize("exc", [
    ColabDriverError("x"), OSError("x"), RuntimeError("x"), TimeoutError(),
], ids=["driver", "os", "runtime", "timeout"])
async def test_ac1_an_unrecoverable_tunnel_is_replaced_by_a_new_gpu(env, monkeypatch, exc):
    """Whatever the error, the old session is stopped and then the request gets a new one."""
    retry(monkeypatch, 0)
    b, m, old = await with_session(env)
    lose(b, m, exc)

    lease = await get_lease(m)
    new = lease.session_name
    assert new != old
    assert m.state == RuntimeState.READY
    assert m.in_flight == 1
    assert b.n("create") == 2
    assert b.n("reconnect") == 1
    assert b.n("stop") == 1 and ("stop", old) in b.calls
    assert b.server == {new}
    assert lost(m) == 1
    assert b.calls.index(("stopped", old)) < b.calls.index(("create", new))

    again = await get_lease(m)
    assert again.session_name == new
    await release(lease, again)


# --------------------------------------------------------------------------- AC-2

async def test_ac2_a_failed_new_start_is_reported_and_tried_again(env, monkeypatch):
    """If the new GPU cannot start either, each request gets that error and nothing gets stuck."""
    retry(monkeypatch, 0)
    b, m, _ = await with_session(env)
    lose(b, m)
    b.fail["create"] = ColabDriverError("offline")

    for attempt in range(3):
        error = await expect_driver_error(env.spawn(m.acquire()))
        assert "offline" in str(error), f"request {attempt}: {error}"
        assert m.state == RuntimeState.STOPPED
        assert m.active_session is None
        assert m.in_flight == 0
    assert b.n("reconnect") == 1

    del b.fail["create"]
    lease = await get_lease(m)
    assert lease.session_name
    assert lost(m) == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-3

async def test_ac3_requests_that_meet_the_drop_share_one_new_gpu(env, monkeypatch):
    """The status shows ready while reconnecting and stopping while the old session is stopped."""
    retry(monkeypatch, 0)
    b, m, old = await with_session(env)
    lose(b, m)
    b.hold("reconnect")
    b.hold("stop")

    first = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    status = m.get_status()
    assert status["state"] == "ready"
    assert old in status["active_session"].values()

    others = [env.spawn(m.acquire()) for _ in range(4)]
    prewarm = env.spawn(m.prewarm())
    await ticks(10)
    b.gates["reconnect"].set()
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    await asyncio.sleep(0.05)

    status = m.get_status()
    assert status["state"] == "stopping"
    assert status["active_session"] is None
    assert status["idle_remaining_seconds"] is None
    assert b.n("create") == 1
    assert not any(task.done() for task in [first, *others, prewarm])

    b.gates["stop"].set()
    leases = await settle([first, *others], 1)
    assert not any(isinstance(x, BaseException) for x in leases), leases
    names = {lease.session_name for lease in leases}
    assert len(names) == 1 and old not in names
    assert (await asyncio.wait_for(prewarm, 1))["state"] == "ready"
    assert b.n("reconnect") == 1
    assert b.n("create") == 2
    assert b.n("stop") == 1
    assert m.in_flight == 5
    await release(*leases)


# --------------------------------------------------------------------------- AC-4

@pytest.mark.parametrize("op", ["stop", "usage"])
async def test_ac4_the_stop_goes_on_after_the_request_that_noticed_leaves(env, monkeypatch, op):
    """A later request waits for the old session to be closed before a new GPU is asked for."""
    retry(monkeypatch, 0)
    b, m, old = await with_session(env)
    lose(b, m)
    b.hold(op)

    first = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached[op].wait(), 1)
    await leave(first)
    await ticks(20)
    assert m.state == RuntimeState.STOPPING
    assert m.active_session is None

    second = env.spawn(m.acquire())
    await asyncio.sleep(0.05)
    assert b.n("create") == 1
    assert not second.done()

    b.gates[op].set()
    lease = await asyncio.wait_for(second, 1)
    assert lease.session_name != old
    assert b.n("stop") == 1
    assert lost(m) == 1
    assert b.server == {lease.session_name}
    await release(lease)


# --------------------------------------------------------------------------- AC-5

async def test_ac5_nobody_waiting_means_no_new_gpu(env, monkeypatch):
    """When every request leaves, the old session is still closed and nothing is started."""
    retry(monkeypatch, 0)
    b, m, _ = await with_session(env)
    lose(b, m)
    b.hold("stop")

    request = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    await leave(request)
    b.gates["stop"].set()
    await eventually(lambda: m.state == RuntimeState.STOPPED, 1, "state STOPPED")
    await ticks(30)
    assert m.state == RuntimeState.STOPPED
    assert b.n("create") == 1
    assert b.n("stop") == 1
    assert lost(m) == 1
    assert not b.server


# --------------------------------------------------------------------------- AC-6

async def test_ac6_a_lease_of_the_lost_session_still_counts_as_in_flight(env, monkeypatch):
    """Releasing a lease from before the drop does not make the new session look idle."""
    retry(monkeypatch, 0)
    b, m = env.new(idle_timeout_seconds=0.3)
    old_lease = await lease_of(m)
    lose(b, m)

    new_lease = await get_lease(m)
    assert new_lease.session_name != old_lease.session_name
    assert m.in_flight == 2

    await start(m)
    await release(old_lease)
    assert m.in_flight == 1
    await asyncio.sleep(0.5)
    assert m.state == RuntimeState.READY

    await release(new_lease)
    await eventually(lambda: m.state == RuntimeState.STOPPED, 2, "idle stop")
    assert not b.server


# --------------------------------------------------------------------------- AC-7

async def test_ac7_a_session_that_did_not_stop_is_stopped_again_before_the_new_one(
        oenv, monkeypatch):
    """A leftover session is found and stopped again before the new GPU is created."""
    retry(monkeypatch, 0)
    b, m, old = await with_session(oenv)
    lose(b, m)
    b.stop_fail[old] = 1

    lease = await get_lease(m)
    new = lease.session_name
    assert new != old
    stops = [i for i, call in enumerate(b.calls) if call == ("stop", old)]
    assert len(stops) == 2 and b.n("stop") == 2
    created = b.calls.index(("create", new))
    assert max(stops) < created
    assert b.calls.index(("stopped", old)) < created
    assert b.n("reconnect") == 1
    assert b.server == {new}
    await release(lease)


async def test_ac7_a_refused_new_gpu_does_not_bring_the_old_session_back(oenv, monkeypatch):
    """While the old session survives, the request fails; it is stopped later, never reused."""
    retry(monkeypatch, 0)
    b, m, old = await with_session(oenv)
    lose(b, m)
    b.stop_fail[old] = 2
    b.quota_fail = {"L4", "A100", "G4"}

    await expect_driver_error(oenv.spawn(m.acquire()))
    assert m.state == RuntimeState.STOPPED
    assert old in b.server

    b.quota_fail = set()
    del b.fail["reconnect"]  # from here on, taking the session back would succeed
    lease = await get_lease(m)
    assert lease.session_name != old
    assert b.calls.count(("stop", old)) == 3
    assert b.n("reconnect") == 1
    assert b.server == {lease.session_name}
    await release(lease)


async def test_ac7_a_stop_that_raises_is_logged_and_a_new_gpu_still_starts(
        env, monkeypatch, caplog):
    """An error from stopping the lost session is logged with its name and does not block."""
    caplog.set_level(logging.DEBUG)
    retry(monkeypatch, 0)
    b, m, old = await with_session(env)
    lose(b, m)
    b.fail["stop"] = OSError("no colab")

    lease = await get_lease(m)
    assert lease.session_name != old
    assert m.state == RuntimeState.READY
    assert old in error_text(caplog)
    del b.fail["stop"]
    await release(lease)


# --------------------------------------------------------------------------- AC-9

async def test_ac9_a_stop_that_ends_late_leaves_the_newer_session_alone(env, monkeypatch):
    """An old stop finishing after a shutdown does not change the state of the next session."""
    retry(monkeypatch, 0)
    b, m, old = await with_session(env, shutdown_timeout_seconds=0.1)
    lose(b, m)
    b.hold("stop")

    request = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    await asyncio.wait_for(m.shutdown(), 1)
    await expect_driver_error(request)
    assert m.state == RuntimeState.STOPPED

    old_gate = b.gates.pop("stop")  # later stops are not held
    lease = await get_lease(m)
    assert lease.session_name != old
    old_gate.set()
    await ticks(30)
    assert m.state == RuntimeState.READY
    assert m.active_session.session_name == lease.session_name
    assert b.server == {lease.session_name}
    assert lost(m) == 1
    await release(lease)
