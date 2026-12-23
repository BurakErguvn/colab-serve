"""Which GPU is requested when none is running.

L4 is asked for first whatever the number of requests; only the longest waiting
prompt and unavailable GPUs lead elsewhere.
"""

from __future__ import annotations

import asyncio

import pytest

from colab_serve.config import Settings
from colab_serve.scheduler import RuntimeState
from colab_serve.tier_selector import select_tier_for_demand
from tests.spec.cancelled_support import (
    CHAT,
    COMPLETIONS,
    JSON,
    Call,
    Upstream,
    leave,
    queued,
    serving,
)
from tests.spec.gpu_policy_support import (
    K,
    chat,
    completion,
    finished,
    lease,
    release,
    requested,
    table,
    together,
)
from tests.spec.shutdown_support import ticks

QWEN4 = Settings(_env_file=None, preset="qwen4-35b-a3b").gpu_tiers


# --------------------------------------------------------------------------- AC-7

@pytest.mark.parametrize("tiers, requests, ctx, tier", [
    (QWEN4, 1, 1024, "L4"),
    (QWEN4, 1, 65536, "L4"),
    (QWEN4, 1, 200000, "L4"),
    (QWEN4, 2, 65536, "L4"),
    (QWEN4, 4, 65536, "A100"),
    (QWEN4, 8, 65536, "G4"),
    (QWEN4, 32, 200000, "G4"),
    (table(T4=64 * K, L4=64 * K), 1, 1024, "L4"),
    (table(T4=128 * K, L4=64 * K), 1, 65537, "T4"),
    (table(T4=64 * K), 1, 1024, "T4"),
    (table(L4=64 * K, A100=128 * K, G4=128 * K), 1, 65536, "L4"),
    (table(L4=64 * K, A100=128 * K, G4=128 * K), 1, 65537, "A100"),
    (table(L4=64 * K, A100=128 * K, G4=128 * K), 1, 400000, "A100"),
    # nobody has enough slots and two tiers have the most: the earlier one in the order
    (table(A100=64 * K, G4=64 * K), 5, 1024, "A100"),
], ids=[
    "qwen4-1-1024", "qwen4-1-65536", "qwen4-1-200000", "qwen4-2", "qwen4-4", "qwen4-8",
    "qwen4-32", "l4-before-t4", "only-t4-is-long-enough", "t4-alone", "fits-l4",
    "one-past-l4", "fits-nowhere", "tie-on-slot-count",
])
def test_ac7_tier_selection(tiers, requests, ctx, tier):
    """L4, A100, G4, T4: the first tier with a long enough slot and enough slots is chosen."""
    assert select_tier_for_demand(tiers, requests, ctx) == tier
    reordered = dict(reversed(list(tiers.items())))
    assert select_tier_for_demand(reordered, requests, ctx) == tier


# --------------------------------------------------------------------------- AC-8

@pytest.mark.parametrize("preset, count, tier", [
    ("qwen4-35b-a3b", 1, "L4"),
    ("qwen4-35b-a3b", 3, "L4"),
    ("qwen4-35b-a3b", 8, "L4"),
    ("gpt-oss-20b", 1, "L4"),
    ("gpt-oss-20b", 8, "L4"),
    ("glm-4.7-flash", 8, "A100"),
])
async def test_ac8_number_of_requests_does_not_choose_the_gpu(env, preset, count, tier):
    """Requests arriving together all get the GPU that a single request would get."""
    b, m = env.new(preset=preset, burst_coalesce_seconds=0.1)
    leases = await together(env, m, count)
    assert [item.tier_name for item in leases] == [tier] * count
    assert b.n("create") == 1
    assert b.n("stop") == 0
    await release(*leases)


# --------------------------------------------------------------------------- AC-9

@pytest.mark.parametrize("preset, unavailable, tier, asked", [
    ("qwen4-35b-a3b", {"L4"}, "A100", ["l4", "a100"]),
    ("qwen4-35b-a3b", {"L4", "A100"}, "G4", ["l4", "a100", "g4"]),
    ("gpt-oss-20b", {"L4"}, "T4", ["l4", "t4"]),
])
async def test_ac9_fallback_when_l4_is_unavailable(env, preset, unavailable, tier, asked):
    """An unavailable L4 is followed by the fallback tiers in their order."""
    b, m = env.new(preset=preset, burst_coalesce_seconds=0.1)
    b.quota_fail = unavailable
    leases = await together(env, m, 8)
    assert [item.tier_name for item in leases] == [tier] * 8
    assert requested(b) == asked
    assert b.n("stop") == 0
    await release(*leases)


# --------------------------------------------------------------------------- AC-10

# G4 is listed so that the long prompt's tier is not the highest one, which would end
# the gathering of requests at once.
SLOT_SIZES = dict(L4=64 * K, A100=128 * K, G4=128 * K)


@pytest.mark.parametrize("contexts", [(1024, 100000), (100000, 1024)],
                         ids=["short-first", "long-first"])
async def test_ac10_longest_waiting_prompt_chooses_the_gpu(env, contexts):
    """Prompts gathered together get one GPU with a slot long enough for the longest."""
    b, m = env.new(gpu_tiers=table(**SLOT_SIZES), burst_coalesce_seconds=0.3)
    tasks = [env.spawn(m.acquire(estimated_ctx=ctx)) for ctx in contexts]
    leases = await asyncio.wait_for(asyncio.gather(*tasks), 1)
    assert [item.tier_name for item in leases] == ["A100", "A100"]
    assert b.n("create") == 1
    await release(*leases)


async def test_ac10_a_long_prompt_that_left_is_not_counted(env):
    """A long request cancelled while requests are gathered has no say in the choice."""
    b, m = env.new(gpu_tiers=table(**SLOT_SIZES), burst_coalesce_seconds=0.3)
    short = env.spawn(m.acquire(estimated_ctx=1024))
    long = env.spawn(m.acquire(estimated_ctx=100000))
    await ticks(5)
    assert queued(m) == 2

    await leave(long)
    item = await asyncio.wait_for(short, 1)
    assert item.tier_name == "L4"
    assert requested(b) == ["l4"]
    await release(item)


# --------------------------------------------------------------------------- AC-27

async def test_ac27_leaving_after_the_start_began_keeps_the_chosen_gpu(env):
    """Once the start is under way, a long request that leaves does not change the GPU."""
    b, m = env.new(gpu_tiers=table(**SLOT_SIZES), burst_coalesce_seconds=0.1)
    b.hold("usage")
    short = env.spawn(m.acquire(estimated_ctx=1024))
    long = env.spawn(m.acquire(estimated_ctx=100000))
    await asyncio.wait_for(b.reached["usage"].wait(), 1)
    assert m.state == RuntimeState.STARTING
    assert queued(m) == 2
    assert b.n("create") == 0

    await leave(long)
    b.gates["usage"].set()
    item = await asyncio.wait_for(short, 1)
    assert item.tier_name == "A100"
    assert requested(b) == ["a100"]
    assert b.n("stop") == 0
    await release(item)


# --------------------------------------------------------------------------- AC-28

@pytest.mark.parametrize("path, body", [
    (CHAT, chat(35256, max_tokens=32768)),
    (CHAT, chat(35256, max_completion_tokens=32768)),
    (COMPLETIONS, completion(35256, max_tokens=32768)),
], ids=["chat-max_tokens", "chat-max_completion_tokens", "completion-max_tokens"])
async def test_ac28_output_limit_does_not_count_for_the_first_gpu(path, body):
    """A large output limit does not make a moderate prompt ask for a larger GPU."""
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, gpu_tiers=table(L4=64 * K, A100=128 * K)) as (app, m, b):
        call = Call(app, path, body)
        await finished(call)
        assert call.status == 200
        assert requested(b) == ["l4"]


# --------------------------------------------------------------------------- AC-11

THREE_SIZES = dict(T4=40 * K, L4=64 * K, A100=64 * K)


@pytest.mark.parametrize("unavailable, ctx, tier, asked", [
    ({"L4"}, 50000, "A100", ["l4", "a100"]),
    ({"L4"}, 30000, "T4", ["l4", "t4"]),
    ({"L4", "A100"}, 50000, "T4", ["l4", "a100", "t4"]),
    ({"L4"}, 70000, "A100", ["l4", "a100"]),
], ids=["long-skips-t4", "short-takes-t4", "t4-is-the-last-resort", "fits-no-slot"])
async def test_ac11_tiers_too_small_for_the_prompt_are_tried_last(
        env, unavailable, ctx, tier, asked):
    """Slots too small for the prompt, capped at the largest slot, are tried last."""
    b, m = env.new(gpu_tiers=table(**THREE_SIZES))
    b.quota_fail = unavailable
    item = await lease(m, ctx)
    assert item.tier_name == tier
    assert requested(b) == asked
    await release(item)


async def test_ac11_the_longest_waiting_prompt_orders_the_fallback(env):
    """The fallback order follows the longest of the requests that are waiting."""
    b, m = env.new(gpu_tiers=table(**THREE_SIZES), burst_coalesce_seconds=0.1)
    b.quota_fail = {"L4"}
    tasks = [env.spawn(m.acquire(estimated_ctx=ctx)) for ctx in (30000, 50000)]
    leases = await asyncio.wait_for(asyncio.gather(*tasks), 1)
    assert [item.tier_name for item in leases] == ["A100", "A100"]
    assert requested(b) == ["l4", "a100"]
    await release(*leases)
