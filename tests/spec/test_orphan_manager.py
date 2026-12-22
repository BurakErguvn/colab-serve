"""Scheduler behaviour for sessions left behind by an earlier service process.

A suitable orphaned session is taken over instead of opening a second GPU; every
other one is stopped.
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest
import pytest_asyncio
from pydantic import ValidationError

from colab_serve.colab_driver import ColabDriverError
from colab_serve.config import GPUTierConfig
from colab_serve.scheduler import RuntimeState
from tests.spec.orphan_support import OrphanEnv, start, status_field, tier
from tests.spec.shutdown_support import (
    DeadProcess,
    eventually,
    expect_driver_error,
    lease_of,
    settings,
    ticks,
)


@pytest_asyncio.fixture
async def oenv():
    e = OrphanEnv()
    yield e
    await e.close()


def start_request(oenv, m, kind):
    return oenv.spawn(m.acquire() if kind == "acquire" else m.prewarm())


async def release(lease):
    await asyncio.wait_for(lease.release(), 2)


def opening_calls(b) -> list[str]:
    """The searches, usage measurements and creates, in the order they were made."""
    return [op for op, _ in b.calls if op in ("list", "usage", "create")]


def assert_search_before_create(b) -> None:
    """One search, made before the create and before the measurement preceding it."""
    ops = opening_calls(b)
    assert ops.count("list") == 1 and "create" in ops, ops
    before_create = ops[:ops.index("create")]
    assert "usage" in before_create, ops
    last_measurement = len(before_create) - 1 - before_create[::-1].index("usage")
    assert ops.index("list") < last_measurement, ops


def two_slot_sizes() -> dict:
    """An L4 with 64K slots below an A100 with 128K slots."""
    def make(name, slot, rank, other):
        return GPUTierConfig(
            name=name, colab_gpu=name, quant="Q4_K_M", parallel_slots=4, total_ctx=4 * slot,
            max_ctx_per_slot=slot, rank=rank, fallback_tiers=[other])
    return {"L4": make("L4", 64 * 1024, 1, "A100"), "A100": make("A100", 128 * 1024, 2, "L4")}


# --------------------------------------------------------------------------- AC-1

async def test_ac1_start_takes_over_a_suitable_session_without_a_request(oenv):
    """With no request at all, a suitable orphan becomes the active session."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    await start(m)
    await eventually(lambda: m.state == RuntimeState.READY, 1, "state READY")
    assert m.active_session.session_name == "o1"
    configured = settings(preset="devstral-small")
    assert m.active_session.tunnel.local_port == configured.local_tunnel_port
    assert m.active_session.tunnel.remote_port == configured.remote_port
    assert status_field(m, "uptime_sec") >= 99
    assert status_field(m, "idle_remaining_seconds") > 55
    assert b.n("create") == 0
    assert b.n("usage") == 0
    assert b.n("reconnect") == 1
    lease = await lease_of(m)
    assert lease.session_name == "o1"
    await release(lease)
    await asyncio.wait_for(m.shutdown(), 3)
    assert not b.server
    assert b.n("stop") == 1


async def test_ac1_a_second_start_does_not_start_a_second_search_loop(oenv):
    """A call made after the first search has finished does not search at once again."""
    b, m = oenv.new()
    await start(m)
    await eventually(lambda: b.n("list") == 1, 1, "first search")
    await ticks(30)  # the first search is over
    await start(m)
    await asyncio.sleep(0.05)
    assert b.n("list") == 1


async def test_ac1_a_second_start_does_not_raise_the_search_rate(oenv):
    """However often it is started, there is at most one search per interval."""
    interval = 0.1
    b, m = oenv.new(orphan_check_seconds=interval)
    await start(m)
    await eventually(lambda: b.n("list") == 1, 1, "first search")
    await asyncio.sleep(interval / 2)  # a second loop would run between the first one's turns
    await start(m)
    before, since = b.n("list"), time.monotonic()
    await asyncio.sleep(0.6)
    allowed = int((time.monotonic() - since) / interval) + 1
    assert b.n("list") - before <= allowed


# --------------------------------------------------------------------------- AC-2

@pytest.mark.parametrize("kind", ["acquire", "prewarm"])
async def test_ac2_first_request_takes_over_instead_of_creating(oenv, kind):
    """The first request searches before creating and uses the orphan it finds."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    await asyncio.wait_for(start_request(oenv, m, kind), 1)
    assert m.active_session.session_name == "o1"
    assert b.n("create") == 0
    assert b.n("list") == 1
    assert b.n("usage") == 0


@pytest.mark.parametrize("kind", ["acquire", "prewarm"])
async def test_ac2_an_opening_searches_then_measures_then_creates(oenv, kind):
    """With nothing to take over, the search comes before the measurement and the create."""
    b, m = oenv.new()
    await asyncio.wait_for(start_request(oenv, m, kind), 1)
    assert opening_calls(b) == ["list", "usage", "create"]


async def test_ac2_an_upgrade_searches_once_before_creating(oenv):
    """Replacing the active session with a bigger one searches again, once."""
    b, m = oenv.new()
    await release(await lease_of(m))
    assert b.n("list") == 1
    await asyncio.wait_for(m.prewarm(agents=4, context=32768), 2)
    assert b.n("list") == 2
    assert m.active_session.tier.name == "A100"


@pytest.mark.parametrize("trigger", ["acquire", "prewarm"])
async def test_ac2_an_upgrade_behind_a_lease_searches_before_creating(oenv, trigger):
    """A large request that waits for a lease to end still searches before the new create."""
    b, m = oenv.new(gpu_tiers=two_slot_sizes())
    held = await asyncio.wait_for(m.acquire(estimated_ctx=1000), 1)
    assert held.tier_name == "L4"
    b.calls.clear()
    large = 100 * 1024
    request = oenv.spawn(m.acquire(estimated_ctx=large) if trigger == "acquire"
                         else m.prewarm(agents=1, context=large))
    await eventually(lambda: m.state == RuntimeState.PROMOTING, 1, "state PROMOTING")
    assert b.n("create") == 0
    await release(held)
    await asyncio.wait_for(request, 2)
    assert m.active_session.tier.name == "A100"
    assert b.n("create") == 1
    assert_search_before_create(b)


async def test_ac2_falling_back_to_another_tier_does_not_search_again(oenv):
    """One opening searches once, even when the first tier has no quota."""
    b, m = oenv.new()
    b.quota_fail = {"A100"}
    await asyncio.wait_for(m.prewarm(agents=4, context=32768), 2)
    assert b.n("create") == 2
    assert b.n("list") == 1


# --------------------------------------------------------------------------- AC-3

@pytest.mark.parametrize("op", ["list", "reconnect"])
async def test_ac3_requests_wait_for_a_running_search_or_takeover(oenv, op):
    """Requests that arrive during the search or takeover wait and share its session."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    b.hold(op)
    await start(m)
    await asyncio.wait_for(b.reached[op].wait(), 1)
    if op == "reconnect":
        assert m.state == RuntimeState.STARTING
    first, second = oenv.spawn(m.acquire()), oenv.spawn(m.acquire())
    warm = oenv.spawn(m.prewarm())
    await asyncio.sleep(0.05)
    assert not any(t.done() for t in (first, second, warm))
    assert b.n("list") == 1, "a second search ran while one was in progress"
    b.gates[op].set()
    leases = await asyncio.wait_for(asyncio.gather(first, second), 1)
    await asyncio.wait_for(warm, 1)
    assert [lease.session_name for lease in leases] == ["o1", "o1"]
    assert m.active_session.session_name == "o1"
    assert b.n("create") == 0
    assert b.n("reconnect") == 1
    for lease in leases:
        await release(lease)


# --------------------------------------------------------------------------- AC-4

async def test_ac4_a_taken_over_session_is_closed_when_idle(oenv):
    """The idle time starts at the takeover, and the history has no usage figures."""
    b, m = oenv.new(idle_timeout_seconds=0.3)
    b.add_orphan("o1", tier("L4"))
    b.hold("reconnect")
    await start(m)
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    ready_after = time.monotonic()
    b.gates["reconnect"].set()
    await eventually(lambda: m.state == RuntimeState.READY, 1, "state READY")
    await eventually(
        lambda: m.state == RuntimeState.STOPPED and not b.server
        and len(m.get_status()["history"]) == 1,
        2, "idle stop of the taken over session")
    assert time.monotonic() - ready_after >= 0.2, "closed before the idle time passed"
    record = m.get_status()["history"][-1]
    assert record["stop_reason"] == "idle_timeout"
    assert record["cu_before"] is None
    assert record["cu_delta"] is None
    assert record["duration_sec"] >= 99


# --------------------------------------------------------------------------- AC-5

async def test_ac5_start_stops_an_unsuitable_session(oenv):
    """A session that does not match the current settings is stopped, not used."""
    b, m = oenv.new()
    b.add_orphan("o1")
    await start(m)
    await eventually(lambda: not b.server, 1, "unsuitable session stopped")
    await ticks(30)
    assert b.n("stop") == 1
    assert b.n("reconnect") == 0
    assert b.n("create") == 0
    assert m.state == RuntimeState.STOPPED
    assert m.get_status()["history"] == []


@pytest.mark.parametrize("started", [False, True], ids=["not_started", "background_stop"])
async def test_ac5_create_waits_until_the_unsuitable_session_is_stopped(oenv, started):
    """No new session is created while an unsuitable orphan is still being stopped."""
    b, m = oenv.new()
    b.add_orphan("o1")
    b.hold("stop")
    if started:
        await start(m)
        await asyncio.wait_for(b.reached["stop"].wait(), 1)
        assert m.state == RuntimeState.STOPPED, "only stopping must keep the state STOPPED"
    req = oenv.spawn(m.acquire())
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    await asyncio.sleep(0.05)
    assert b.n("create") == 0
    assert not req.done()
    b.gates["stop"].set()
    lease = await asyncio.wait_for(req, 1)
    assert lease.session_name != "o1"
    assert b.server == {lease.session_name}
    assert b.n("stop") == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-6

@pytest.mark.parametrize("order", [("o1", "o2"), ("o2", "o1")], ids=["o1_first", "o2_first"])
@pytest.mark.parametrize("started", [False, True], ids=["not_started", "started"])
async def test_ac6_failed_tunnel_stops_all_and_opens_normally(oenv, started, order):
    """If the takeover tunnel fails, no other orphan is tried and the request still succeeds."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"), started_at=1000)
    b.add_orphan("o2", tier("L4"), started_at=2000)
    b.fail["reconnect"] = ColabDriverError("x")
    b.hold("reconnect")
    b.hold("stop:o1")
    b.hold("stop:o2")
    if started:
        await start(m)
        await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    req = oenv.spawn(m.acquire())
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    await asyncio.sleep(0.02)
    b.gates["reconnect"].set()
    await eventually(lambda: b.n("stop") >= 1, 1, "a stop after the failed tunnel")
    for name in order:  # no create while either stop is unfinished
        await asyncio.sleep(0.05)
        assert b.n("create") == 0, f"created before the stop of {name} finished"
        b.gates[f"stop:{name}"].set()
    lease = await asyncio.wait_for(req, 2)
    assert lease.session_name not in ("o1", "o2")
    assert ("reconnect", "o2") in b.calls
    assert b.n("reconnect") == 1
    assert b.n("create") == 1
    assert b.n("stop") == 2
    assert b.server == {lease.session_name}
    assert m.get_status()["history"] == []
    await release(lease)


async def test_ac6_a_failed_takeover_with_no_request_ends_stopped(oenv):
    """A background takeover that fails leaves the manager stopped, with nobody waiting."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    b.fail["reconnect"] = ColabDriverError("x")
    b.hold("reconnect")
    await start(m)
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    assert m.state == RuntimeState.STARTING
    b.gates["reconnect"].set()
    await eventually(lambda: m.state == RuntimeState.STOPPED and not b.server, 1,
                     "state STOPPED with the session stopped")
    await ticks(30)
    assert m.state == RuntimeState.STOPPED
    assert m.active_session is None
    assert b.n("create") == 0
    assert m.get_status()["history"] == []


# --------------------------------------------------------------------------- AC-7

async def test_ac7_newest_session_is_taken_and_the_rest_stopped_in_the_background(oenv):
    """The most recently started suitable session is used without waiting for the other stops."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"), started_at=1000)
    b.add_orphan("o3")
    b.add_orphan("o2", tier("L4"), started_at=2000)
    b.add_orphan("o4", tier("L4"), started_at=1500)
    b.hold("stop")
    lease = await asyncio.wait_for(m.acquire(), 1)
    assert lease.session_name == "o2"
    b.gates["stop"].set()
    await eventually(lambda: b.server == {"o2"}, 1, "other sessions stopped")
    await ticks(30)
    for name in ("o1", "o3", "o4"):
        assert b.calls.count(("stop", name)) == 1, name
    assert b.n("stop") == 3
    assert b.n("create") == 0
    await release(lease)


# --------------------------------------------------------------------------- AC-8

async def test_ac8_a_failed_stop_does_not_block_opening_and_is_retried(oenv):
    """A session that cannot be stopped does not block a new one and is stopped later."""
    b, m = oenv.new(orphan_check_seconds=0.05, idle_timeout_seconds=0.3)
    b.add_orphan("o1")
    b.stop_fail["o1"] = 1
    lease = await lease_of(m)
    assert b.n("create") == 1
    await release(lease)
    await start(m)
    await eventually(lambda: lease.session_name not in b.server, 2, "idle stop")
    await eventually(lambda: not b.server, 2, "retried stop of o1")
    assert b.calls.count(("stop", "o1")) == 2


# --------------------------------------------------------------------------- AC-9

async def test_ac9_a_session_that_failed_to_stop_is_retried_and_never_taken_back(oenv):
    """The manager's own session whose stop failed is only stopped again."""
    b, m = oenv.new(idle_timeout_seconds=0.1, orphan_check_seconds=0.05)
    lease = await lease_of(m)
    name = lease.session_name
    b.stop_fail[name] = 2
    await release(lease)
    await start(m)
    await eventually(lambda: not b.server, 2, "session stopped after two failures")
    assert b.calls.count(("stop", name)) == 3
    assert b.n("reconnect") == 0
    await eventually(lambda: m.state == RuntimeState.STOPPED, 1, "state STOPPED")


async def test_ac9_a_session_left_by_a_failed_shutdown_is_not_taken_back(oenv):
    """After a shutdown whose stop failed, the next request opens a new session."""
    b, m = oenv.new()
    lease = await lease_of(m)
    name = lease.session_name
    await release(lease)
    b.stop_fail[name] = 1
    await asyncio.wait_for(m.shutdown(), 3)
    second = await lease_of(m)
    assert second.session_name != name
    assert b.n("reconnect") == 0
    assert b.server == {second.session_name}
    await release(second)


# --------------------------------------------------------------------------- AC-10

async def test_ac10_background_search_after_shutdown_only_stops(oenv):
    """Once shutdown() was called, the background search takes nothing over."""
    b, m = oenv.new()
    await asyncio.wait_for(m.shutdown(), 3)
    b.add_orphan("o1", tier("L4"))
    await start(m)
    await eventually(lambda: not b.server, 1, "orphan stopped")
    await ticks(30)
    assert b.calls.count(("stop", "o1")) == 1
    assert b.n("reconnect") == 0
    assert b.n("create") == 0
    assert m.state == RuntimeState.STOPPED


async def test_ac10_a_new_request_after_shutdown_may_take_over(oenv):
    """A request made after shutdown() can use a suitable orphan."""
    b, m = oenv.new()
    await asyncio.wait_for(m.shutdown(), 3)
    b.add_orphan("o2", tier("L4"))
    lease = await lease_of(m)
    assert lease.session_name == "o2"
    assert b.n("create") == 0
    await release(lease)


# --------------------------------------------------------------------------- AC-11

async def test_ac11_no_search_while_a_session_is_active(oenv):
    """The background search is skipped while a session is active."""
    b, m = oenv.new(orphan_check_seconds=0.03, idle_timeout_seconds=0.1)
    lease = await lease_of(m)
    b.add_orphan("o1")
    searches = b.n("list")
    await start(m)
    await asyncio.sleep(0.2)
    assert b.n("list") == searches
    assert b.server == {"o1", lease.session_name}
    assert b.n("stop") == 0
    await release(lease)
    await eventually(lambda: not b.server, 2, "idle stop and then the orphan stop")
    assert b.n("create") == 1


# --------------------------------------------------------------------------- AC-12

async def test_ac12_prewarm_replaces_a_taken_over_session_that_is_too_small(oenv):
    """A prewarm that needs a bigger GPU upgrades from the taken over one."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    status = await asyncio.wait_for(m.prewarm(agents=4, context=32768), 2)
    assert status["active_session"]["tier"] == "A100"
    assert m.active_session.session_name != "o1"
    assert m.active_session.session_name in status["active_session"].values()
    assert m.active_session.tier.name == "A100"
    assert b.calls.count(("stop", "o1")) == 1
    assert b.n("create") == 1
    assert len(b.server) == 1
    assert "o1" not in b.server


async def test_ac12_prewarm_keeps_a_taken_over_session_that_is_big_enough(oenv):
    """A prewarm is satisfied by a taken over session of the required tier."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("A100"))
    status = await asyncio.wait_for(m.prewarm(agents=4, context=32768), 2)
    assert status["active_session"]["tier"] == "A100"
    assert "o1" in status["active_session"].values()
    assert m.active_session.session_name == "o1"
    assert b.n("create") == 0
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-13

def warnings_about(caplog, text: str) -> list[logging.LogRecord]:
    found = []
    for record in caplog.records:
        if record.name.split(".")[0] != "colab_serve" or record.levelno < logging.WARNING:
            continue
        error = str(record.exc_info[1]) if record.exc_info else ""
        if text in record.getMessage() or text in error:
            found.append(record)
    return found


@pytest.mark.parametrize("error", [ColabDriverError, OSError])
async def test_ac13_search_errors_warn_once_and_change_nothing_else(oenv, caplog, error):
    """A failing search keeps the loop alive, warns once, and does not block opening."""
    caplog.set_level(logging.DEBUG)
    b, m = oenv.new(orphan_check_seconds=0.03)
    b.fail["list"] = error("no net")
    await start(m)
    await eventually(lambda: b.n("list") >= 4, 3, "four searches")
    records = warnings_about(caplog, "no net")
    assert len(records) == 1, [r.getMessage() for r in records]
    b.add_orphan("o1")
    del b.fail["list"]
    await eventually(lambda: not b.server, 1, "orphan stopped once the search works")
    assert b.calls.count(("stop", "o1")) == 1
    b.fail["list"] = error("no net")
    lease = await lease_of(m)
    assert b.n("create") == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-14

async def test_ac14_no_search_while_a_create_is_still_running(oenv):
    """A create that outlived a shutdown blocks the search until it finishes."""
    b, m = oenv.new(shutdown_timeout_seconds=0.2, orphan_check_seconds=0.03)
    b.hold("create")
    req = oenv.spawn(m.acquire())
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    await asyncio.wait_for(m.shutdown(), 1.5)
    await expect_driver_error(req)
    searches = b.n("list")
    await start(m)
    await asyncio.sleep(0.2)
    assert b.n("list") == searches
    b.gates["create"].set()
    await eventually(lambda: b.n("list") > searches and not b.server, 1,
                     "search resumed and the late session is stopped")


# --------------------------------------------------------------------------- AC-15

@pytest.mark.parametrize("how", ["shutdown", "begin_drain"])
async def test_ac15_shutdown_during_a_takeover_stops_that_session(oenv, how):
    """A session being taken over is abandoned and stopped, and waiting requests fail."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    b.hold("reconnect")  # never opened
    await start(m)
    await asyncio.wait_for(b.reached["reconnect"].wait(), 1)
    req = oenv.spawn(m.acquire())
    await ticks(5)
    if how == "shutdown":
        await asyncio.wait_for(m.shutdown(), 1)
    else:
        m.begin_drain()
        await eventually(lambda: not b.server, 1, "session stopped without shutdown()")
        await asyncio.wait_for(m.shutdown(final=True), 1)
    await expect_driver_error(req)
    assert not b.server
    assert b.n("stop") == 1
    assert b.n("create") == 0
    assert m.state == RuntimeState.STOPPED


async def test_ac15_final_shutdown_cancels_a_running_search(oenv):
    """A search in progress is cancelled; what it had not returned is left alone."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    b.hold("list")
    await start(m)
    await asyncio.wait_for(b.reached["list"].wait(), 1)
    await asyncio.wait_for(m.shutdown(final=True), 1)
    b.gates["list"].set()
    await ticks(30)
    assert ("list", "") in b.cancelled
    assert b.n("stop") == 0
    assert b.n("create") == 0
    assert b.n("reconnect") == 0


async def test_ac15_shutdown_waits_for_a_running_orphan_stop(oenv):
    """A shutdown waits for a stop that the search has already started."""
    b, m = oenv.new()
    b.add_orphan("o1")
    b.hold("stop")
    await start(m)
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    sd = oenv.spawn(m.shutdown())
    await asyncio.sleep(0.05)
    assert not sd.done()
    b.gates["stop"].set()
    await asyncio.wait_for(sd, 1)
    assert not b.server
    assert b.n("stop") == 1


@pytest.mark.parametrize("how", ["final_shutdown", "begin_drain"])
async def test_ac15_a_closing_service_starts_no_new_search(oenv, how):
    """After the service starts closing, the periodic search does not run again."""
    b, m = oenv.new(orphan_check_seconds=0.02)
    await start(m)
    await eventually(lambda: b.n("list") >= 2, 2, "periodic search")
    if how == "final_shutdown":
        await asyncio.wait_for(m.shutdown(final=True), 1)
    else:
        m.begin_drain()
    searches = b.n("list")
    await asyncio.sleep(0.15)
    assert b.n("list") == searches


# --------------------------------------------------------------------------- AC-16

async def test_ac16_shutdown_at_every_point_loses_no_session(oenv):
    """Whatever turn shutdown lands on, only never returned sessions may stay open."""
    for suitable in (True, False):
        for started in (False, True):
            case = f"suitable={suitable}, started={started}"

            async def scenario():
                b, m = oenv.new()
                b.add_orphan("o1", tier("L4") if suitable else None)
                if started:
                    await start(m)
                return b, m, oenv.spawn(m.acquire())

            async def drop(b, m):
                await asyncio.wait_for(m.shutdown(final=True), 3)
                oenv.pairs.remove((b, m))

            # Uncut run: count the loop turns until the request finishes.
            b, m, req = await scenario()
            rounds = 0
            while not req.done():
                await asyncio.sleep(0)
                rounds += 1
                assert rounds < 2000, f"{case}: the uncut run did not finish"
            lease = req.result()
            assert (lease.session_name == "o1") is suitable, case
            assert b.n("create") == (0 if suitable else 1), case
            await release(lease)
            await drop(b, m)

            for k in range(1, rounds + 11):
                where = f"{case}, k={k}"
                b, m, req = await scenario()
                await ticks(k)
                try:
                    await asyncio.wait_for(m.shutdown(), 1)
                except BaseException as exc:  # noqa: BLE001 - report the offending k
                    pytest.fail(f"{where}: shutdown() raised {exc!r}")
                done, _ = await asyncio.wait([req], timeout=1)
                assert done, f"{where}: the request did not finish"
                if not req.cancelled():
                    req.exception()  # mark as retrieved
                await ticks(20)
                assert b.server == set(b.orphans), f"{where}: sessions left {sorted(b.server)}"
                assert m.state == RuntimeState.STOPPED, f"{where}: state {m.state}"
                assert b.calls.count(("stop", "o1")) <= 1, where
                assert not [c for c in b.cancelled if c[0] in ("create", "stop")], (
                    f"{where}: cancelled {b.cancelled}")
                await drop(b, m)


# --------------------------------------------------------------------------- AC-17

async def test_ac17_a_session_left_by_a_broken_tunnel_is_stopped_again(oenv):
    """A session whose tunnel broke and whose stop failed is stopped again, not reused."""
    b, m = oenv.new(orphan_check_seconds=0.03)
    lease = await lease_of(m)
    name = lease.session_name
    await release(lease)
    m.active_session.tunnel.process = DeadProcess()
    b.fail["reconnect"] = ColabDriverError("x")
    b.stop_fail[name] = 1
    b.hold("stop")
    await start(m)
    oenv.spawn(m.acquire())  # its outcome is not specified
    await asyncio.wait_for(b.reached["stop"].wait(), 1)
    attempts = b.n("reconnect")
    del b.fail["reconnect"]  # from here on, taking the session back would succeed
    b.gates["stop"].set()
    await eventually(lambda: name not in b.server, 2, "second stop of the broken session")
    await ticks(30)
    assert b.calls.count(("stop", name)) == 2
    assert b.n("reconnect") == attempts, "the session was taken over again"
    assert m.active_session is None or m.active_session.session_name != name


# --------------------------------------------------------------------------- AC-18

def test_ac18_defaults_of_the_new_settings():
    """Orphans are searched every five minutes and records live under the home folder."""
    s = settings()
    assert s.orphan_check_seconds == 300.0
    assert s.state_dir == "~/.local/state/colab-serve"


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_ac18_an_invalid_search_interval_is_rejected(value):
    """The search interval must be a finite number that is not negative."""
    with pytest.raises(ValidationError) as info:
        settings(orphan_check_seconds=value)
    errors = info.value.errors()
    assert [e["loc"] for e in errors] == [("orphan_check_seconds",)]
    assert errors[0]["type"] != "extra_forbidden", "the setting does not exist"


async def test_ac18_a_zero_interval_searches_only_at_start(oenv):
    """With an interval of zero the background search runs once."""
    b, m = oenv.new(orphan_check_seconds=0)
    await start(m)
    await asyncio.sleep(0.1)
    assert b.n("list") == 1
