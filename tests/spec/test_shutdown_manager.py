"""Scheduler behaviour when shutdown interrupts session creation and teardown.

Every Colab session that was created must be stopped, whichever step the
shutdown interrupts, and shutdown must finish within its budget.
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.shutdown_support import (
    DeadProcess,
    assert_clean,
    error_records,
    error_text,
    eventually,
    expect_driver_error,
    first_session,
    idle_session,
    lease_of,
    settle,
    ticks,
)

KINDS = ["acquire", "prewarm"]


def start_request(env, m, kind):
    return env.spawn(m.acquire() if kind == "acquire" else m.prewarm())


# --------------------------------------------------------------------------- AC-1

@pytest.mark.parametrize("kind", KINDS)
async def test_ac1_shutdown_during_create_waits_for_it_then_stops(env, kind):
    """A shutdown during create_session lets it finish and only then stops the session."""
    b, m = env.new()
    b.hold("create")
    req = start_request(env, m, kind)
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    sd = env.spawn(m.shutdown())
    await asyncio.sleep(0.02)
    assert not sd.done()
    assert b.n("stop") == 0
    b.gates["create"].set()
    await asyncio.wait_for(sd, 1)
    assert_clean(b, m)
    assert b.n("stop") == 1
    await expect_driver_error(req)


# --------------------------------------------------------------------------- AC-2

@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("op", ["bootstrap", "tunnel"])
async def test_ac2_shutdown_during_bootstrap_or_tunnel_stops_the_session(env, op, kind):
    """A shutdown during bootstrap or tunnel setup abandons that step and stops the session."""
    b, m = env.new()
    b.hold(op)  # the gate is never opened
    req = start_request(env, m, kind)
    await asyncio.wait_for(b.reached[op].wait(), 1)
    await asyncio.wait_for(m.shutdown(), 1)
    assert_clean(b, m)
    assert b.n("stop") == 1
    await expect_driver_error(req)


# --------------------------------------------------------------------------- AC-3

async def test_ac3_quota_failure_during_shutdown_does_not_try_the_next_tier(env):
    """After a quota failure that races with shutdown, no further GPU tier is attempted."""
    b, m = env.new()
    b.quota_fail = {"A100"}
    b.hold("create")
    req = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    sd = env.spawn(m.shutdown())
    await asyncio.sleep(0.02)
    b.gates["create"].set()
    await asyncio.wait_for(sd, 1)
    assert b.n("create") == 1
    assert b.n("stop") == 0
    assert_clean(b, m)
    await expect_driver_error(req)


# --------------------------------------------------------------------------- AC-4

async def test_ac4_shutdown_before_create_never_creates_a_session(env):
    """A shutdown that arrives while usage is being measured prevents any session creation."""
    b, m = env.new()
    b.hold("usage")
    req = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["usage"].wait(), 1)
    await asyncio.wait_for(m.shutdown(), 1)
    b.gates["usage"].set()
    await ticks(30)
    assert b.n("create") == 0
    assert_clean(b, m)
    await expect_driver_error(req)


# --------------------------------------------------------------------------- AC-5

async def _two_acquires(env, b, m):
    return [env.spawn(m.acquire()), env.spawn(m.acquire())]


async def _acquire_with_bootstrap_failure(env, b, m):
    b.fail["bootstrap"] = ColabDriverError("x")
    return [env.spawn(m.acquire())]


async def _prewarm(env, b, m):
    return [env.spawn(m.prewarm())]


async def _l4_idle_then_prewarm(env, b, m):
    lease = await idle_session(m)
    return [env.spawn(m.prewarm(agents=4, context=32768))]


async def _l4_leased_then_prewarm(env, b, m):
    lease = await lease_of(m)
    task = env.spawn(m.prewarm(agents=4, context=32768))
    for _ in range(2000):
        if m.state == RuntimeState.PROMOTING:
            break
        await asyncio.sleep(0)
    else:
        pytest.fail("the state never became PROMOTING")
    await asyncio.wait_for(lease.release(), 2)
    return [task]


# id, preset, starter, request variants that cancel the task, expects READY when uncut
SWEEPS = [
    ("two_acquires", "qwen4-35b-a3b", _two_acquires, [False], True),
    ("bootstrap_failure", "qwen4-35b-a3b", _acquire_with_bootstrap_failure, [False], False),
    ("prewarm", "qwen4-35b-a3b", _prewarm, [False, True], True),
    ("l4_idle_prewarm", "devstral-small", _l4_idle_then_prewarm, [False, True], True),
    ("l4_leased_prewarm", "devstral-small", _l4_leased_then_prewarm, [False], True),
]


def _sweep_params():
    for name, preset, starter, variants, ready in SWEEPS:
        for cancel in variants:
            yield pytest.param(name, preset, starter, cancel, ready,
                               id=f"{name}-{'cancelled' if cancel else 'plain'}")


@pytest.mark.parametrize("name,preset,starter,cancel,ready", list(_sweep_params()))
async def test_ac5_shutdown_at_every_point_leaves_nothing_behind(
        env, name, preset, starter, cancel, ready):
    """Whatever turn of the event loop shutdown lands on, no session is left on the server."""
    # Uncut run: count the loop turns until the request tasks finish.
    b0, m0 = env.new(preset=preset)
    tasks0 = await starter(env, b0, m0)
    rounds = 0
    while not all(t.done() for t in tasks0):
        await asyncio.sleep(0)
        rounds += 1
        assert rounds < 2000, "the uncut scenario did not finish"
    results0 = await settle(tasks0)
    if ready:
        assert m0.state == RuntimeState.READY, f"uncut run ended in {m0.state}"
        assert not any(isinstance(r, BaseException) for r in results0), results0

    for k in range(1, rounds + 11):
        b, m = env.new(preset=preset)
        tasks = await starter(env, b, m)
        await ticks(k)
        if cancel:
            for t in tasks:
                t.cancel()
        try:
            await asyncio.wait_for(m.shutdown(), 3)
        except BaseException as exc:  # noqa: BLE001 - report the offending k
            pytest.fail(f"k={k}: shutdown() raised {exc!r}")
        assert_clean(b, m, f"k={k}, after shutdown")
        done, pending = await asyncio.wait(tasks, timeout=1)
        assert not pending, f"k={k}: request tasks did not finish within 1s"
        for t in done:
            if not t.cancelled():
                t.exception()  # mark as retrieved
        assert_clean(b, m, f"k={k}, after requests finished")
        if name == "two_acquires":
            assert b.n("create") <= 1, f"k={k}: concurrent requests created {b.n('create')} sessions"


# --------------------------------------------------------------------------- AC-6

@pytest.mark.parametrize("k", range(1, 41))
async def test_ac6_cancelled_shutdown_does_not_abandon_the_session(env, k):
    """Cancelling a shutdown call midway and shutting down again still stops the session once."""
    b, m = env.new()
    b.hold("bootstrap")  # never opened
    req = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["bootstrap"].wait(), 1)
    s1 = env.spawn(m.shutdown())
    await ticks(k)
    s1.cancel()
    await asyncio.wait_for(m.shutdown(), 3)
    assert_clean(b, m, f"k={k}")
    assert b.n("stop") == 1, f"k={k}: stop count {b.n('stop')}"
    await settle([s1, req])


# --------------------------------------------------------------------------- AC-7

async def test_ac7_shutdown_waits_for_a_running_idle_stop(env):
    """A shutdown during the idle stop waits for that stop instead of cancelling it."""
    b, m = env.new(idle_timeout_seconds=0.1)
    lease = await idle_session(m)
    b.hold("stop")
    result = m.start_background_tasks()
    if asyncio.iscoroutine(result):
        await result
    await asyncio.wait_for(b.reached["stop"].wait(), 3)
    sd = env.spawn(m.shutdown())
    await asyncio.sleep(0.05)
    assert not sd.done()
    b.gates["stop"].set()
    await asyncio.wait_for(sd, 1)
    assert_clean(b, m)
    assert b.n("stop") == 1


# --------------------------------------------------------------------------- AC-8

async def test_ac8_stop_failure_does_not_break_shutdown(env, caplog):
    """A stop_session exception is logged with the session name and shutdown still completes."""
    caplog.set_level(logging.DEBUG)
    b, m = env.new()
    lease = await idle_session(m)
    name = lease.session_name
    b.fail["stop"] = OSError("boom")
    await asyncio.wait_for(m.shutdown(), 3)
    assert m.state == RuntimeState.STOPPED
    assert name in error_text(caplog)
    del b.fail["stop"]
    lease2 = await asyncio.wait_for(m.acquire(), 2)
    assert b.n("create") == 2
    assert lease2.session_name


async def test_ac8_cleanup_failure_after_startup_error_reports_the_startup_error(env):
    """When cleanup after a startup failure also fails, the caller gets the startup error."""
    b, m = env.new()
    b.fail = {"stop": OSError("boom"), "bootstrap": ColabDriverError("first")}
    err = await expect_driver_error(env.spawn(m.acquire()), 2)
    assert "first" in str(err)
    assert m.state == RuntimeState.STOPPED


# --------------------------------------------------------------------------- AC-9

async def test_ac9_cancelling_a_prewarm_request_does_not_stop_the_startup(env):
    """The startup belongs to the manager, so cancelling the prewarm request does not abort it."""
    b, m = env.new()
    b.hold("bootstrap")
    req = env.spawn(m.prewarm())
    await asyncio.wait_for(b.reached["bootstrap"].wait(), 1)
    req.cancel()
    b.gates["bootstrap"].set()
    await eventually(lambda: m.state == RuntimeState.READY, 1, "state READY")
    assert b.n("create") == 1
    await settle([req])


# --------------------------------------------------------------------------- AC-10

async def test_ac10_prewarm_settles_for_a_smaller_tier(env):
    """If the target tier has no quota, prewarm keeps the smaller tier it got and does not reopen."""
    b, m = env.new(preset="devstral-small")
    b.quota_fail = {"A100"}
    await asyncio.wait_for(m.prewarm(agents=4, context=32768), 1)
    status = m.get_status()
    assert status["state"] == "ready"
    assert status["active_session"]["tier"] == "L4"
    assert b.n("create") == 2
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-11

async def test_ac11_requests_during_and_after_shutdown(env):
    """Requests made while shutdown runs fail; a request after a normal shutdown opens a new GPU."""
    b, m = env.new()
    lease = await idle_session(m)
    b.hold("stop")
    sd = env.spawn(m.shutdown())
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    r1 = env.spawn(m.acquire())
    r2 = env.spawn(m.prewarm())
    b.gates["stop"].set()
    await expect_driver_error(r1)
    await expect_driver_error(r2)
    await asyncio.wait_for(sd, 1)
    assert b.n("create") == 1
    lease2 = await asyncio.wait_for(m.acquire(), 2)
    assert lease2.session_name
    assert b.n("create") == 2


# --------------------------------------------------------------------------- AC-12

@pytest.mark.parametrize("case", ["create", "stop"])
async def test_ac12_budget_expires_without_final_flag(env, caplog, case):
    """When the budget runs out, shutdown returns, logs the leftover session and work continues."""
    caplog.set_level(logging.DEBUG)
    b, m = env.new(shutdown_timeout_seconds=0.3)
    if case == "create":
        b.hold("create")
        req = env.spawn(m.acquire())
        await asyncio.wait_for(b.reached["create"].wait(), 1)
        name = first_session(b)
    else:
        lease = await idle_session(m)
        name = lease.session_name
        b.hold("stop")
        req = None
    started = time.monotonic()
    await asyncio.wait_for(m.shutdown(), 3)
    elapsed = time.monotonic() - started
    assert 0.25 <= elapsed <= 0.8, f"shutdown took {elapsed:.3f}s"
    assert m.state == RuntimeState.STOPPED
    matching = [r.getMessage() for r in error_records(caplog) if name in r.getMessage()]
    assert matching, "no ERROR record names the remaining session"
    assert any("colab-serve stop --force-colab" in text for text in matching)
    b.gates[case].set()
    await eventually(lambda: not b.server, 1, "session removed after the gate opened")
    assert_clean(b, m)
    if req is not None:
        await settle([req])


# --------------------------------------------------------------------------- AC-13

async def test_ac13_budget_applies_while_the_lock_is_held_by_a_reconnect(env):
    """Shutdown still stops the active session while an acquire holds the lock reconnecting."""
    b, m = env.new(shutdown_timeout_seconds=0.3)
    lease = await idle_session(m)
    tunnel = m.active_session.tunnel
    object.__setattr__(tunnel, "process", DeadProcess())
    b.hold("reconnect")
    req = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    started = time.monotonic()
    await asyncio.wait_for(m.shutdown(), 3)
    elapsed = time.monotonic() - started
    assert elapsed <= 0.8, f"shutdown took {elapsed:.3f}s"
    assert not b.server
    b.gates["reconnect"].set()
    await expect_driver_error(req)
    assert_clean(b, m)


# --------------------------------------------------------------------------- AC-14

async def test_ac14_final_shutdown_cancels_remaining_work(env):
    """A final shutdown past its budget cancels the pending create and closes the manager."""
    b, m = env.new(shutdown_timeout_seconds=0.2)
    b.hold("create")
    req = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    name = first_session(b)
    await asyncio.wait_for(m.shutdown(final=True), 1.5)
    assert ("create", name) in b.cancelled
    await expect_driver_error(env.spawn(m.acquire()))
    await expect_driver_error(env.spawn(m.prewarm()))
    assert b.n("create") == 1
    await settle([req])


# --------------------------------------------------------------------------- AC-15

async def test_ac15_usage_measurement_is_bounded_and_comes_after_stops(env):
    """The shutdown usage measurement runs after the stops and gives up after its own limit."""
    b, m = env.new(shutdown_timeout_seconds=5, shutdown_usage_timeout_seconds=0.1)
    lease = await idle_session(m)
    b.calls.clear()
    b.hold("usage")
    await asyncio.wait_for(m.shutdown(reason="r"), 1)
    ops = [c[0] for c in b.calls]
    assert "stopped" in ops and "usage" in ops
    assert ops.index("usage") > ops.index("stopped")
    record = m.get_status()["history"][-1]
    assert record["stop_reason"] == "r"
    assert record["cu_before"] == 100.0
    assert record["cu_after"] is None
    assert record["cu_delta"] is None


async def test_ac15_usage_measurement_error_is_ignored(env):
    """An error from the shutdown usage measurement leaves the history record without CU deltas."""
    b, m = env.new(shutdown_timeout_seconds=5, shutdown_usage_timeout_seconds=0.1)
    lease = await idle_session(m)
    b.calls.clear()
    b.fail["usage"] = ColabDriverError("u")
    await asyncio.wait_for(m.shutdown(reason="r"), 1)
    record = m.get_status()["history"][-1]
    assert record["stop_reason"] == "r"
    assert record["cu_before"] == 100.0
    assert record["cu_after"] is None
    assert record["cu_delta"] is None


# --------------------------------------------------------------------------- AC-31

async def test_ac31_usage_error_after_idle_stop_does_not_leave_stopping(env):
    """A usage measurement error after an idle stop still records history and ends in STOPPED."""
    b, m = env.new(idle_timeout_seconds=0.1)
    await idle_session(m)
    b.fail["usage"] = OSError("u")
    result = m.start_background_tasks()
    if asyncio.iscoroutine(result):
        await result
    await eventually(
        lambda: m.state == RuntimeState.STOPPED and not b.server, 2,
        "idle stop finished in STOPPED with no session on the server")
    record = m.get_status()["history"][-1]
    assert record["stop_reason"] == "idle_timeout"
    assert record["cu_after"] is None
    assert record["cu_delta"] is None
    del b.fail["usage"]
    await asyncio.wait_for(m.acquire(), 1)
    assert b.n("create") == 2
    await asyncio.wait_for(m.shutdown(), 3)


# --------------------------------------------------------------------------- AC-25

@pytest.mark.parametrize("kind", KINDS)
async def test_ac25_begin_drain_releases_waiting_requests_and_stops_the_open(env, kind):
    """begin_drain fails every waiting request at once and stops a half-open session by itself."""
    b, m = env.new()
    b.hold("create")
    req = start_request(env, m, kind)
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    m.begin_drain()
    m.begin_drain()
    await expect_driver_error(req)
    await expect_driver_error(env.spawn(m.acquire()))
    await expect_driver_error(env.spawn(m.prewarm()))
    b.gates["create"].set()
    await eventually(lambda: not b.server and b.n("stop") == 1, 1,
                     "half-open session stopped without shutdown()")
    await asyncio.wait_for(m.shutdown(final=True), 1)
    assert_clean(b, m)
    assert b.n("create") == 1


# --------------------------------------------------------------------------- AC-26

async def test_ac26_begin_drain_keeps_a_leased_session_alive(env):
    """begin_drain leaves the leased session running; the final shutdown stops it."""
    b, m = env.new()
    lease = await lease_of(m)
    m.begin_drain()
    await asyncio.sleep(0.05)
    assert b.n("stop") == 0
    await asyncio.wait_for(lease.release(), 2)
    await asyncio.wait_for(m.shutdown(final=True), 2)
    assert_clean(b, m)
    assert b.n("stop") == 1


async def test_ac26_begin_drain_prevents_promotion_after_the_lease_is_released(env):
    """With begin_drain during a promotion wait, no bigger GPU is requested once the lease ends."""
    b, m = env.new(preset="devstral-small")
    lease = await lease_of(m)
    prewarm = env.spawn(m.prewarm(agents=4, context=32768))
    for _ in range(2000):
        if m.state == RuntimeState.PROMOTING:
            break
        await asyncio.sleep(0)
    else:
        pytest.fail("the state never became PROMOTING")
    m.begin_drain()
    await asyncio.wait_for(lease.release(), 2)
    await asyncio.sleep(0.05)
    await ticks(30)
    assert b.n("create") == 1
    await expect_driver_error(prewarm)
    await asyncio.wait_for(m.shutdown(final=True), 2)
    assert_clean(b, m)


# --------------------------------------------------------------------------- AC-27

async def test_ac27_drain_and_shutdown_share_one_deadline(env):
    """The deadline of a final shutdown counts from begin_drain, not from the shutdown call."""
    b, m = env.new(shutdown_timeout_seconds=1.0)
    b.hold("create")
    req = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    m.begin_drain()
    drained = time.monotonic()
    await asyncio.sleep(0.6)
    await asyncio.wait_for(m.shutdown(final=True), 5)
    elapsed = time.monotonic() - drained
    assert 0.9 <= elapsed <= 1.4, f"shutdown returned {elapsed:.3f}s after begin_drain"
    await settle([req])
