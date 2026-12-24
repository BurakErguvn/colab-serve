"""Prewarming under the rule that a running GPU is never exchanged.

Only when no GPU is running or starting do the announced agents and context
choose one.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import pytest_asyncio

from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import Call, Upstream, leave, serving
from tests.spec.gpu_policy_support import K, finished, lease, release, requested, table
from tests.spec.orphan_support import OrphanEnv, start
from tests.spec.shutdown_support import eventually, idle_session, ticks


@pytest_asyncio.fixture
async def oenv():
    e = OrphanEnv()
    yield e
    await e.close()


def qwen4(env, **overrides):
    return env.new(preset="qwen4-35b-a3b", orphan_check_seconds=0, **overrides)


async def prewarm(m, **kw):
    return await asyncio.wait_for(m.prewarm(**kw), 1)


# --------------------------------------------------------------------------- AC-21

@pytest.mark.parametrize("leased", [True, False], ids=["leased", "idle"])
@pytest.mark.parametrize("agents, context", [(8, 1024), (1, 200000)],
                         ids=["many-agents", "long-context"])
async def test_ac21_prewarm_keeps_the_running_gpu(env, agents, context, leased):
    """With a GPU running, a prewarm that would need a larger one returns it at once."""
    b, m = qwen4(env)
    held = await lease(m)
    if not leased:
        await release(held)
    status = await prewarm(m, agents=agents, context=context)
    assert status["active_session"]["tier"] == "L4"
    assert b.n("create") == 1
    assert b.n("stop") == 0
    if leased:
        await release(held)


async def test_ac21_prewarm_restarts_the_idle_time(env):
    """A prewarm of an idle GPU starts its idle time again."""
    b, m = qwen4(env, idle_timeout_seconds=0.6)
    await idle_session(m)
    await start(m)
    await asyncio.sleep(0.4)
    await prewarm(m)
    await asyncio.sleep(0.35)
    assert m.state == RuntimeState.READY
    assert b.n("stop") == 0
    await eventually(lambda: m.state == RuntimeState.STOPPED, 2, "state STOPPED")
    assert b.n("stop") == 1


# --------------------------------------------------------------------------- AC-22

@pytest.mark.parametrize("options, unavailable, tier, asked", [
    ({}, set(), "L4", ["l4"]),
    ({"agents": 4, "context": 32768}, set(), "A100", ["a100"]),
    ({"agents": 8}, set(), "G4", ["g4"]),
    ({"agents": 8}, {"G4", "A100"}, "L4", ["g4", "a100", "l4"]),
], ids=["default", "four-agents", "eight-agents", "only-l4-available"])
async def test_ac22_prewarm_without_a_gpu_uses_the_announced_agents(
        env, options, unavailable, tier, asked):
    """Without a GPU the agent count chooses it, and a smaller fallback is accepted."""
    b, m = env.new()
    b.quota_fail = unavailable
    status = await prewarm(m, **options)
    assert status["active_session"]["tier"] == tier
    assert requested(b) == asked
    assert b.n("stop") == 0


SHORT_T4 = dict(T4=56 * K, L4=64 * K, A100=64 * K)


@pytest.mark.parametrize("options, tier, asked", [
    ({}, "A100", ["l4", "a100"]),
    ({"context": 32768}, "T4", ["l4", "t4"]),
], ids=["default-context", "short-context"])
async def test_ac22_prewarm_context_orders_the_fallback(env, options, tier, asked):
    """A T4 whose slot is shorter than the announced context is tried after the others."""
    b, m = env.new(gpu_tiers=table(**SHORT_T4))
    b.quota_fail = {"L4"}
    status = await prewarm(m, **options)
    assert status["active_session"]["tier"] == tier
    assert requested(b) == asked
    assert b.n("stop") == 0


async def held_search(oenv):
    """A manager without an L4 whose search for earlier sessions is held."""
    b, m = oenv.new(gpu_tiers=table(**SHORT_T4))
    b.quota_fail = {"L4"}
    b.hold("list")
    return b, m


@pytest.mark.parametrize("late_request", [False, True], ids=["nobody", "short-request"])
async def test_ac22_context_counts_although_the_prewarm_caller_left(oenv, late_request):
    """A start begun by a prewarm goes on for its context after the caller has left."""
    b, m = await held_search(oenv)
    warm = oenv.spawn(m.prewarm())
    await asyncio.wait_for(b.reached["list"].wait(), 1)
    await leave(warm)
    request = None
    if late_request:
        request = oenv.spawn(m.acquire(estimated_ctx=1024))
        await ticks(5)
    b.gates["list"].set()

    await eventually(lambda: m.state == RuntimeState.READY, 1, "state READY")
    assert m.active_session.tier.name == "A100"
    assert requested(b) == ["l4", "a100"]
    if request is not None:
        item = await asyncio.wait_for(request, 1)
        assert item.tier_name == "A100"
        await release(item)


async def test_ac22_longer_request_joining_a_prewarm_orders_the_fallback(oenv):
    """A longer prompt that joins a prewarm's start counts for the fallback order."""
    b, m = await held_search(oenv)
    warm = oenv.spawn(m.prewarm(context=32768))
    await asyncio.wait_for(b.reached["list"].wait(), 1)
    request = oenv.spawn(m.acquire(estimated_ctx=60000))
    await ticks(5)
    b.gates["list"].set()

    status, item = await asyncio.wait_for(asyncio.gather(warm, request), 1)
    assert status["active_session"]["tier"] == "A100"
    assert item.tier_name == "A100"
    assert requested(b) == ["l4", "a100"]
    await release(item)


# --------------------------------------------------------------------------- AC-23

async def test_ac23_prewarm_joins_a_start_under_way(env):
    """A prewarm during a start waits for that GPU and does not ask for a larger one."""
    b, m = qwen4(env)
    b.hold("create")
    request = env.spawn(m.acquire())
    await asyncio.wait_for(b.reached["create"].wait(), 1)
    warm = env.spawn(m.prewarm(agents=8, context=1024))
    await asyncio.sleep(0.02)
    assert not warm.done()
    b.gates["create"].set()

    item, status = await asyncio.wait_for(asyncio.gather(request, warm), 1)
    assert item.tier_name == "L4"
    assert status["active_session"]["tier"] == "L4"
    assert b.n("create") == 1
    assert b.n("stop") == 0
    await release(item)


# --------------------------------------------------------------------------- AC-24

async def post_prewarm(app, body):
    call = Call(app, "/admin/prewarm", body)
    await finished(call)
    return call.status, json.loads(call.body)


@pytest.mark.parametrize("context", [65537, 1048577])
@pytest.mark.parametrize("running", [False, True], ids=["gpu-off", "gpu-ready"])
async def test_ac24_context_larger_than_every_slot_is_refused(running, context):
    """A prewarm context beyond the largest slot is a 400 and never touches a GPU."""
    async with serving(Upstream()) as (app, m, b):
        if running:
            await release(await lease(m))
        calls = list(b.calls)
        status, body = await post_prewarm(app, {"context": context})
        assert status == 400
        assert "65536" in str(body["detail"])
        assert b.calls == calls
        assert b.n("stop") == 0


async def test_ac24_context_equal_to_the_largest_slot_is_accepted():
    """The context is an exact slot size, so the largest slot itself is accepted."""
    async with serving(Upstream()) as (app, m, b):
        status, _ = await post_prewarm(app, {"context": 65536})
        assert status == 200
        assert m.active_session.tier.name == "L4"


async def test_ac24_empty_body_is_accepted_with_small_slots():
    """Without a context the default never exceeds the largest slot."""
    async with serving(Upstream(), gpu_tiers=table(T4=40 * K)) as (app, m, b):
        status, _ = await post_prewarm(app, {})
        assert status == 200
        assert m.active_session.tier.name == "T4"
