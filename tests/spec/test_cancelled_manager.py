"""Runtime manager behaviour when waiting `acquire` and `prewarm` calls are cancelled.

A request that left no longer waits: nobody waiting means no new GPU is requested
and the running GPU is not replaced, while a GPU already requested finishes
starting.
"""

from __future__ import annotations

import asyncio

import pytest

from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import assert_silent, leave, queued, release
from tests.spec.shutdown_support import DeadProcess, eventually, lease_of, settle, ticks


def devstral(env, **overrides):
    return env.new(preset="devstral-small", orphan_check_seconds=0, **overrides)


async def promoting(env):
    """Two leases on an L4 and a third request that made the manager start a promotion."""
    b, m = devstral(env, drain_timeout_seconds=5)
    leases = [await lease_of(m), await lease_of(m)]
    third = env.spawn(m.acquire())
    await eventually(lambda: m.state == RuntimeState.PROMOTING, what="state PROMOTING")
    return b, m, leases, third


async def got(task, timeout: float = 1.0):
    return await asyncio.wait_for(task, timeout)


# --------------------------------------------------------------------------- AC-1

@pytest.mark.parametrize("leavers,tier", [(3, "L4"), (0, "A100")],
                         ids=["three_leave", "nobody_leaves"])
async def test_ac1_tier_is_chosen_from_the_requests_still_waiting(env, leavers, tier):
    """Cancelled requests leave the queue at once and do not count towards the GPU tier."""
    b, m = devstral(env, burst_coalesce_seconds=0.3)
    tasks = [env.spawn(m.acquire()) for _ in range(4)]
    await ticks(5)
    assert queued(m) == 4

    await leave(*tasks[:leavers])
    assert queued(m) == 4 - leavers

    leases = await settle(tasks[leavers:], 1)
    assert [lease.tier_name for lease in leases] == [tier] * (4 - leavers)
    assert b.n("create") == 1
    await release(*leases)


# --------------------------------------------------------------------------- AC-2

async def test_ac2_everyone_leaving_while_coalescing_requests_no_gpu(env, caplog):
    """When the last waiter leaves during coalescing, the start is dropped without calling Colab."""
    b, m = devstral(env, burst_coalesce_seconds=0.3)
    tasks = [env.spawn(m.acquire()) for _ in range(2)]
    await ticks(5)
    assert queued(m) == 2

    await leave(*tasks)
    await ticks(5)
    assert m.state == RuntimeState.STOPPED
    assert queued(m) == 0

    await asyncio.sleep(0.5)
    assert b.calls == []
    assert m.state == RuntimeState.STOPPED
    assert_silent(caplog)

    lease = await got(env.spawn(m.acquire()))
    assert b.n("create") == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-3

async def test_ac3_leaving_before_create_requests_no_gpu(env, caplog):
    """With nobody waiting, create_session is not called and a later request still gets a GPU."""
    b, m = devstral(env)
    b.hold("usage")
    first = env.spawn(m.acquire())
    await got(b.reached["usage"].wait())

    await leave(first)
    assert queued(m) == 0
    b.gates["usage"].set()
    await eventually(lambda: m.state == RuntimeState.STOPPED, what="state STOPPED")
    await ticks(30)
    assert b.n("create") == 0
    assert m.state == RuntimeState.STOPPED
    assert_silent(caplog)

    lease = await got(env.spawn(m.acquire()))
    assert lease.tier_name == "L4"
    assert b.n("create") == 1
    await release(lease)


async def test_ac3_request_arriving_after_the_last_one_left_is_not_lost(env, caplog):
    """A request that arrives after everyone left, but before the check, still gets a GPU."""
    b, m = devstral(env)
    b.hold("usage")
    first = env.spawn(m.acquire())
    await got(b.reached["usage"].wait())

    await leave(first)
    assert queued(m) == 0
    second = env.spawn(m.acquire())
    await ticks(5)
    assert queued(m) == 1
    b.gates["usage"].set()

    lease = await got(second)
    assert lease.tier_name == "L4"
    assert b.n("create") == 1
    assert_silent(caplog)
    await release(lease)


async def test_ac3_departures_during_the_start_do_not_change_the_selected_tier(env):
    """Once the start is under way, requests that leave do not change the selected GPU tier."""
    b, m = devstral(env, burst_coalesce_seconds=0.1)
    b.hold("usage")
    tasks = [env.spawn(m.acquire()) for _ in range(4)]
    await got(b.reached["usage"].wait())
    assert m.state == RuntimeState.STARTING
    assert queued(m) == 4

    await leave(*tasks[:3])
    assert queued(m) == 1
    b.gates["usage"].set()

    lease = await got(tasks[3])
    assert lease.tier_name == "A100"
    assert b.n("create") == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-4

async def _two_waiting_on_an_unavailable_l4(env):
    b, m = devstral(env)
    b.quota_fail = {"L4"}
    b.hold("create")
    tasks = [env.spawn(m.acquire()) for _ in range(2)]
    await got(b.reached["create"].wait())
    await ticks(5)
    assert queued(m) == 2
    return b, m, tasks


async def test_ac4a_no_fallback_tier_is_requested_when_everyone_left(env):
    """After a quota failure, the next tier is not requested if nobody is waiting."""
    b, m, tasks = await _two_waiting_on_an_unavailable_l4(env)
    await leave(*tasks)
    b.gates["create"].set()
    await eventually(lambda: m.state == RuntimeState.STOPPED, what="state STOPPED")
    await ticks(30)
    assert b.n("create") == 1
    assert not b.server
    assert m.state == RuntimeState.STOPPED


async def test_ac4b_fallback_tier_is_requested_while_someone_still_waits(env):
    """After a quota failure, the next tier is requested for the request that stayed."""
    b, m, tasks = await _two_waiting_on_an_unavailable_l4(env)
    await leave(tasks[0])
    b.gates["create"].set()
    lease = await got(tasks[1])
    assert lease.tier_name == "A100"
    assert b.n("create") == 2
    await release(lease)


# --------------------------------------------------------------------------- AC-5

async def test_ac5_requested_gpu_finishes_starting_and_then_idles_out(env):
    """A GPU already requested finishes starting and is then stopped by the idle timeout."""
    b, m = devstral(env, idle_timeout_seconds=0.8)
    m.start_background_tasks()
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await got(b.reached["bootstrap"].wait())

    await leave(request)
    await asyncio.sleep(0.1)
    assert m.state == RuntimeState.STARTING
    assert queued(m) == 0
    assert b.n("stop") == 0

    # Longer than the idle timeout in total: the idle time only counts from READY.
    await asyncio.sleep(0.9)
    assert m.state == RuntimeState.STARTING
    assert b.n("stop") == 0

    b.gates["bootstrap"].set()
    await eventually(lambda: m.state == RuntimeState.READY, what="state READY")
    await asyncio.sleep(0.3)
    assert m.state == RuntimeState.READY, "the idle timeout did not restart at READY"
    await eventually(lambda: m.state == RuntimeState.STOPPED, 2.5, "state STOPPED")
    assert not b.server
    assert b.n("stop") == 1
    assert b.n("create") == 1


# --------------------------------------------------------------------------- AC-6

async def test_ac6_promotion_is_abandoned_when_its_request_leaves(env, caplog):
    """A promotion nobody needs any more is dropped and the running GPU is kept."""
    b, m, leases, third = await promoting(env)

    await leave(third)
    await ticks(5)
    assert m.state == RuntimeState.READY
    assert queued(m) == 0
    assert m.in_flight == 2

    await release(*leases)
    await asyncio.sleep(0.1)
    assert m.state == RuntimeState.READY
    assert m.active_session.tier.name == "L4"
    assert b.n("stop") == 0
    assert b.n("create") == 1
    assert_silent(caplog)


async def test_ac6_abandoned_promotion_does_not_delay_the_next_one(env):
    """A request arriving right after an abandoned promotion promotes without any back-off."""
    b, m, leases, third = await promoting(env)

    await leave(third)
    newcomer = env.spawn(m.acquire())
    await ticks(5)
    assert m.state == RuntimeState.PROMOTING

    await release(*leases)
    lease = await got(newcomer)
    assert lease.tier_name == "A100"
    assert b.n("stop") == 1
    await release(lease)


# --------------------------------------------------------------------------- AC-7

async def _big_and_small_waiting_on_a_promotion(env):
    b, m = env.new(preset="qwen4-35b-a3b", orphan_check_seconds=0,
                   promote_queue_threshold=99, drain_timeout_seconds=5)
    first = await lease_of(m)
    assert first.tier_name == "A100"
    big = env.spawn(m.acquire(estimated_ctx=200000))
    await eventually(lambda: m.state == RuntimeState.PROMOTING, what="state PROMOTING")
    small = env.spawn(m.acquire())
    await ticks(5)
    assert queued(m) == 2
    return b, m, first, big, small


async def test_ac7a_small_request_is_served_when_the_big_one_leaves(env):
    """Once the request that needs a bigger GPU leaves, the rest are served by the running one."""
    b, m, first, big, small = await _big_and_small_waiting_on_a_promotion(env)
    await leave(big)
    lease = await got(small)  # the first lease is still held
    assert lease.tier_name == "A100"
    assert m.in_flight == 2
    assert b.n("stop") == 0
    assert m.state == RuntimeState.READY
    await release(first, lease)


async def test_ac7b_promotion_continues_while_a_request_still_needs_it(env):
    """A departure that leaves the bigger GPU still needed does not abandon the promotion."""
    b, m, first, big, small = await _big_and_small_waiting_on_a_promotion(env)
    await leave(small)
    await ticks(5)
    assert m.state == RuntimeState.PROMOTING
    assert queued(m) == 1

    await release(first)
    lease = await got(big)
    assert lease.tier_name == "G4"
    await release(lease)


# --------------------------------------------------------------------------- AC-8

async def test_ac8_leaving_after_the_stop_began_requests_no_new_gpu(env):
    """A queued request leaves at once during a stop, and no new GPU is requested afterwards."""
    b, m, leases, third = await promoting(env)
    b.hold("stop")
    await release(*leases)
    await got(b.reached["stop"].wait())
    assert queued(m) == 1  # the request is in the queue while the stop is under way

    await leave(third)
    assert queued(m) == 0  # removed without waiting for the stop to finish
    assert not b.gates["stop"].is_set()
    b.gates["stop"].set()
    await eventually(lambda: m.state == RuntimeState.STOPPED, what="state STOPPED")
    await ticks(30)
    assert b.n("create") == 1
    assert not b.server
    assert m.state == RuntimeState.STOPPED


# --------------------------------------------------------------------------- AC-9

@pytest.mark.parametrize("op", ["usage", "create", "bootstrap", "tunnel"])
async def test_ac9a_start_begun_by_prewarm_continues_when_everyone_leaves(env, op):
    """A start begun by prewarm completes even if the prewarm call and all waiters leave."""
    b, m = devstral(env)
    b.hold(op)
    warm = env.spawn(m.prewarm())
    await got(b.reached[op].wait())
    request = env.spawn(m.acquire())
    await ticks(5)
    assert queued(m) == 2

    await leave(warm, request)
    assert queued(m) == 0
    b.gates[op].set()
    await eventually(lambda: m.state == RuntimeState.READY, what="state READY")
    await ticks(30)
    assert m.state == RuntimeState.READY
    assert b.n("create") == 1
    assert m.in_flight == 0


async def test_ac9a_prewarm_cancelled_while_coalescing_still_starts_the_gpu(env):
    """A start begun by prewarm is not dropped when it is cancelled during coalescing."""
    b, m = devstral(env, burst_coalesce_seconds=0.2)
    warm = env.spawn(m.prewarm())
    await ticks(5)
    assert queued(m) == 1

    await leave(warm)
    assert queued(m) == 0
    await eventually(lambda: m.state == RuntimeState.READY, what="state READY")
    assert b.n("create") == 1


async def test_ac9b_prewarm_joining_a_start_keeps_waiting_when_the_starter_leaves(env):
    """A prewarm that joined another request's start still gets a ready GPU when that one leaves."""
    b, m = devstral(env, burst_coalesce_seconds=0.2)
    request = env.spawn(m.acquire())
    await ticks(1)
    warm = env.spawn(m.prewarm())
    await ticks(5)
    assert queued(m) == 2

    await leave(request)
    status = await got(warm)
    assert status["state"] == "ready"
    assert b.n("create") == 1


async def test_ac9b_prewarm_that_only_joined_a_start_is_an_ordinary_waiter(env):
    """A prewarm that joined another request's start does not keep that start alive by leaving."""
    b, m = devstral(env, burst_coalesce_seconds=0.2)
    request = env.spawn(m.acquire())
    await ticks(1)
    warm = env.spawn(m.prewarm())
    await ticks(5)
    assert queued(m) == 2

    await leave(request, warm)
    await ticks(5)
    assert m.state == RuntimeState.STOPPED
    await asyncio.sleep(0.4)
    assert b.calls == []


async def test_ac9c_promotion_begun_by_prewarm_continues_when_everyone_leaves(env):
    """A promotion begun by prewarm completes even if the prewarm call and all waiters leave."""
    b, m = devstral(env, drain_timeout_seconds=5)
    lease = await lease_of(m)
    assert lease.tier_name == "L4"
    warm = env.spawn(m.prewarm(agents=4, context=32768))
    await eventually(lambda: m.state == RuntimeState.PROMOTING, what="state PROMOTING")
    request = env.spawn(m.acquire())
    await ticks(5)
    assert queued(m) == 2

    await leave(warm, request)
    assert queued(m) == 0
    await ticks(5)
    assert m.state == RuntimeState.PROMOTING

    await release(lease)
    await eventually(
        lambda: m.state == RuntimeState.READY and m.active_session.tier.name == "A100",
        2, "a ready A100")


# --------------------------------------------------------------------------- AC-10

MODES = ["before", "just_before", "same_turn", "one_turn_later", "30_turns_later"]


async def _cancel_and_arrive(env, m, victim, mode, early):
    """Cancel `victim` and return the second request, started as `mode` says."""
    if mode == "before":
        victim.cancel()
        return early
    if mode == "just_before":
        second = env.spawn(m.acquire())
        victim.cancel()
        return second
    victim.cancel()
    if mode == "one_turn_later":
        await ticks(1)
    elif mode == "30_turns_later":
        await ticks(30)
    return env.spawn(m.acquire())


async def _check_outcome(b, m, victim, second, where):
    done, _ = await asyncio.wait([victim, second], timeout=1)
    assert second in done, f"the second request is stuck [{where}]"
    assert victim in done, f"the cancelled request is stuck [{where}]"
    assert not second.cancelled() and second.exception() is None, f"{second!r} [{where}]"
    assert victim.cancelled() or victim.exception() is None, f"{victim!r} [{where}]"
    leases = [task.result() for task in (victim, second) if not task.cancelled()]
    assert queued(m) == 0, where
    assert m.state == RuntimeState.READY, f"{m.state} [{where}]"
    assert len(b.server) == 1, f"sessions on the server: {sorted(b.server)} [{where}]"
    assert m.in_flight == len(leases), where
    return leases


@pytest.mark.parametrize("mode", MODES)
async def test_ac10_cancel_at_every_turn_of_a_start(env, mode):
    """Whatever turn the cancel lands on, one GPU is requested and no lease is lost or stuck."""
    _, m0 = devstral(env)
    uncut = env.spawn(m0.acquire())
    turns = 0
    while not uncut.done():
        await asyncio.sleep(0)
        turns += 1
        assert turns < 500, "the uncut acquire did not finish"
    await release(uncut.result())

    for k in range(turns + 5):
        b, m = devstral(env)
        first = env.spawn(m.acquire())
        early = env.spawn(m.acquire()) if mode == "before" else None
        await ticks(k)
        second = await _cancel_and_arrive(env, m, first, mode, early)
        leases = await _check_outcome(b, m, first, second, f"k={k}")
        assert b.n("create") == 1, f"k={k}: {b.n('create')} sessions were requested"
        await release(*leases)


@pytest.mark.parametrize("mode", MODES)
async def test_ac10_cancel_at_every_turn_of_a_promotion(env, mode):
    """Whatever turn of a promotion the cancel lands on, the next request is served."""
    for k in range(25):
        b, m, held, third = await promoting(env)
        early = env.spawn(m.acquire()) if mode == "before" else None
        await release(*held)
        await ticks(k)
        second = await _cancel_and_arrive(env, m, third, mode, early)
        leases = await _check_outcome(b, m, third, second, f"k={k}")
        await release(*leases)


# --------------------------------------------------------------------------- AC-11

async def test_ac11_cancelling_while_waiting_for_a_busy_manager_ends_at_once(env):
    """A request cancelled while another operation holds the manager ends at once, leaseless."""
    b, m = devstral(env)
    first = await lease_of(m)
    m.active_session.tunnel.process = DeadProcess()
    b.hold("reconnect")
    second = env.spawn(m.acquire())
    await got(b.reached["reconnect"].wait())

    third = env.spawn(m.acquire())
    await ticks(3)
    await leave(third)  # the reconnect gate is still closed

    b.gates["reconnect"].set()
    lease = await got(second)
    assert m.in_flight == 2
    assert queued(m) == 0
    await release(first, lease)
