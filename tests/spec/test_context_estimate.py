"""Context estimate used for GPU routing.

The routing number is the smallest per-slot context a request needs: the prompt
estimate plus a fixed reply reserve and an estimation margin. The client's output
limit has no influence on it, and a running GPU is never replaced for it.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from colab_serve.config import GPUTierConfig
from colab_serve.models import (
    estimate_required_context,
    normalize_chat_payload,
    normalize_completion_payload,
)
from colab_serve.server import create_app
from colab_serve.tier_selector import select_tier_for_demand
from tests.spec.shutdown_support import LedgerBackend, settings

K = 1024
RANK = {"T4": 0, "L4": 1, "A100": 2, "G4": 3}


def tiers(fallback=None, parallel=None, **slots):
    """Explicit tier table with the given per-slot contexts, independent of the catalog.

    `parallel` sets the number of slots per tier; tiers it does not name have 4.
    """
    names, out = sorted(slots, key=RANK.get), {}
    for i, n in enumerate(names):
        count = (parallel or {}).get(n, 4)
        out[n] = GPUTierConfig(
            name=n, colab_gpu=n, quant="Q4_K_M", parallel_slots=count, total_ctx=count * slots[n],
            max_ctx_per_slot=slots[n], rank=RANK[n],
            fallback_tiers=(fallback or {}).get(n, names[:i][::-1] + names[i + 1:]))
    return out


SMALL = dict(L4=64 * K, A100=128 * K)
MID = dict(A100=128 * K, G4=256 * K)
SINGLE = dict(G4=128 * K)
SAME = dict(L4=128 * K, A100=128 * K, G4=128 * K)  # the higher tiers have the same slot size
MANY = dict(L4=4, A100=6, G4=8)  # slot counts: 4 on L4

LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")


def completion(p, **kw):
    """A completion body whose prompt estimate is exactly `p` tokens (p > 256)."""
    return {"prompt": "x" * int(3.5 * (p - 256)), **kw}


def chat(p, **kw):
    """A chat body whose prompt estimate is exactly `p` tokens (p > 261)."""
    n = int(3.5 * (p - 256)) - len("roleusercontent")
    return {"messages": [{"role": "user", "content": "x" * n}], **kw}


def est(p, **kw):
    """The routing number of a chat request with a prompt of `p` tokens."""
    return normalize_chat_payload(chat(p, **kw), settings())[1]


async def acquire(m, e):
    return await asyncio.wait_for(m.acquire(estimated_ctx=e), 1)


async def release(lease):
    await asyncio.wait_for(lease.release(), 1)


async def use(m, e):
    """Lease a GPU for a request, release it at once and return the tier that served it."""
    lease = await acquire(m, e)
    name = lease.tier_name
    await release(lease)
    return name


# --------------------------------------------------------------------------- AC-1

@pytest.mark.parametrize("body", [completion, chat])
@pytest.mark.parametrize("prompt, needed", [
    (35256, 43725),
    (54886, 65536),
    (54887, 65537),
    (113868, 131072),
    (113869, 131073),
])
def test_ac1_context_is_prompt_plus_reserve_and_margin(body, prompt, needed):
    """The required slot size is ceil((prompt estimate + 4096) / 0.9)."""
    assert estimate_required_context(body(prompt)) == needed


@pytest.mark.parametrize("payload, needed", [
    ({"messages": [{"role": "user", "content": "hi"}]}, 4842),
    ({"messages": [], "tools": ["x" * 122500]}, 43725),
    ({"messages": [], "functions": ["x" * 122500]}, 43725),
    ({"prompt": ""}, 4836),
], ids=["short-chat", "tools", "functions", "empty-prompt"])
def test_ac1_context_counts_all_prompt_fields(payload, needed):
    """Messages, prompt, tools and functions all count towards the prompt estimate."""
    assert estimate_required_context(payload) == needed


# --------------------------------------------------------------------------- AC-2

LIMIT_VALUES = [None, 0, -1, 1, 8192, 32768, 1000000, "32768", 4096.5, True]

LIMIT_SHAPES = {
    "max_tokens": lambda v: {"max_tokens": v},
    "max_completion_tokens": lambda v: {"max_completion_tokens": v},
    "both": lambda v: {"max_tokens": 32768, "max_completion_tokens": v},
    "neither": lambda v: {},
}

NORMALIZERS = {
    "chat": (normalize_chat_payload, chat),
    "completion": (normalize_completion_payload, completion),
}


def output_limits(body):
    """The output limit fields of a body, keeping their types (True is not 1)."""
    return {k: (type(body[k]), body[k]) for k in LIMIT_FIELDS if k in body}


def check_limits(endpoint, limits):
    normalize, body = NORMALIZERS[endpoint]
    upstream, needed, *_ = normalize(body(35256, **limits), settings())
    assert needed == 43725
    assert output_limits(upstream) == output_limits(limits)


@pytest.mark.parametrize("endpoint", NORMALIZERS)
@pytest.mark.parametrize("shape", ["max_tokens", "max_completion_tokens", "both"])
@pytest.mark.parametrize("value", LIMIT_VALUES, ids=repr)
def test_ac2_output_limit_is_forwarded_and_does_not_change_context(endpoint, shape, value):
    """Any output limit is forwarded unchanged and leaves the required context alone."""
    check_limits(endpoint, LIMIT_SHAPES[shape](value))


@pytest.mark.parametrize("endpoint", NORMALIZERS)
def test_ac2_no_output_limit_is_added(endpoint):
    """A request without an output limit is forwarded without one."""
    check_limits(endpoint, LIMIT_SHAPES["neither"](None))


# --------------------------------------------------------------------------- AC-3

@pytest.mark.parametrize("slots, smallest", [(SMALL, "L4"), (MID, "A100")],
                         ids=["small", "mid"])
async def test_ac3_large_max_tokens_does_not_promote(env, slots, smallest):
    """A moderate prompt with a large max_tokens stays on the smallest tier."""
    b, m = env.new(gpu_tiers=tiers(**slots))
    assert await use(m, est(300)) == smallest
    assert await use(m, est(35256, max_tokens=32768)) == smallest
    assert b.n("create") == 1
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-5

@pytest.mark.parametrize("max_tokens", [1, 32768])
@pytest.mark.parametrize("prompt, tier", [
    (35256, "L4"),
    (54886, "L4"),
    (54887, "A100"),
    (57344, "A100"),
    (61000, "A100"),
])
async def test_ac5_first_launch_is_not_followed_by_a_promotion(env, prompt, tier, max_tokens):
    """The tier opened for a cold start is already the one the request stays on."""
    b, m = env.new(gpu_tiers=tiers(**SMALL))
    e = est(prompt, max_tokens=max_tokens)
    assert await use(m, e) == tier
    assert await use(m, e) == tier
    assert b.n("create") == 1
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-6

@pytest.mark.parametrize("slots", [MID, SINGLE], ids=["mid", "single"])
async def test_ac6_oversized_request_uses_the_top_tier_without_restarting_it(env, slots):
    """A request that fits no tier goes to the top tier, which is never shut down for it."""
    b, m = env.new(gpu_tiers=tiers(**slots))
    e = est(400000)
    for _ in range(3):
        assert await use(m, e) == "G4"
    assert b.n("create") == 1
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-7

async def test_ac7_same_size_slots_above_keep_the_running_gpu(env):
    """No context promotion happens when the higher tiers have no larger slot."""
    b, m = env.new(gpu_tiers=tiers(**SAME))
    assert await use(m, est(300)) == "L4"
    for prompt in (113869, 125000, 400000):
        e = est(prompt)
        for _ in range(3):
            assert await use(m, e) == "L4", f"prompt of {prompt} tokens"
    assert b.n("create") == 1
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-8

async def test_ac8_larger_tier_in_quota_cooldown_is_not_replaced_by_a_same_size_one(env):
    """While the larger-slot tier is out of quota, a same-slot tier is not switched to."""
    table = tiers(fallback={"G4": ["L4", "A100"]}, L4=128 * K, A100=128 * K, G4=256 * K)
    b, m = env.new(gpu_tiers=table)
    b.quota_fail = {"G4"}
    e = est(180000)
    assert await use(m, e) == "L4"
    assert await use(m, e) == "L4"
    assert b.n("create") == 2  # the refused G4 and then L4
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-11

@pytest.mark.parametrize("context, tier", [(65536, "L4"), (65537, "A100")])
def test_ac11_tier_selector_takes_a_slot_size(context, tier):
    """The tier selector treats its context argument as a slot size, with no added margin."""
    assert select_tier_for_demand(tiers(**SMALL), 1, context) == tier


async def test_ac11_prewarm_takes_a_slot_size(env):
    """A prewarm for exactly the first tier's slot size opens that tier."""
    _, m = env.new(gpu_tiers=tiers(**SMALL))
    result = await asyncio.wait_for(m.prewarm(agents=1, context=65536), 1)
    assert result["active_session"]["tier"] == "L4"


# --------------------------------------------------------------------------- AC-12

async def test_ac12_http_requests_with_large_max_tokens_stay_on_the_first_gpu(monkeypatch):
    """Over HTTP, a large max_tokens on a moderate prompt does not replace the GPU."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    b = LedgerBackend()
    app = create_app(settings(gpu_tiers=tiers(**SMALL)), b)
    requests = [
        ("/v1/chat/completions", chat(300)),
        ("/v1/chat/completions", chat(35256, max_tokens=32768)),
        ("/v1/completions", completion(35256, max_tokens=32768)),
    ]
    async with asyncio.timeout(10):  # also bounds lifespan start and shutdown
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for path, body in requests:
                    response = await asyncio.wait_for(client.post(path, json=body), 1)
                    # the fake backend has no model server behind the tunnel
                    assert response.status_code == 502, path
            assert app.state.manager.active_session.tier.name == "L4"
            assert b.n("create") == 1
            assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-13

PROMPTS_AROUND_THE_LIMIT = [300, 113868, 113869, 125000]


@pytest.mark.parametrize("prompt", PROMPTS_AROUND_THE_LIMIT)
async def test_ac13_oversized_request_with_a_free_slot_does_not_promote(env, prompt):
    """While a slot is free, a request of any length is served without a promotion."""
    b, m = env.new(gpu_tiers=tiers(parallel=MANY, **SAME), promote_queue_threshold=4)
    held = [await acquire(m, est(300)) for _ in range(3)]
    fourth = await acquire(m, est(prompt))
    assert [lease.tier_name for lease in [*held, fourth]] == ["L4"] * 4
    assert b.n("create") == 1
    assert b.n("stop") == 0
    for lease in [*held, fourth]:
        await release(lease)
