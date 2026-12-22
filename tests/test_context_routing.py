"""Tests for the slot size a request needs and for promotions caused by long prompts."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

from colab_serve.config import GPUTierConfig
from colab_serve.models import (
    estimate_required_context,
    normalize_chat_payload,
    normalize_completion_payload,
)
from colab_serve.scheduler import ActiveLease, ColabRuntimeManager, RuntimeState
from colab_serve.server import create_app
from colab_serve.tier_selector import select_tier_for_demand

from tests.shutdown_fakes import LedgerBackend, make_settings

K = 1024
RANK = {"T4": 0, "L4": 1, "A100": 2, "G4": 3}


def make_tiers(
    slots: dict[str, int],
    fallback: dict[str, list[str]] | None = None,
    parallel: dict[str, int] | None = None,
) -> dict[str, GPUTierConfig]:
    names = sorted(slots, key=RANK.__getitem__)
    counts = {name: (parallel or {}).get(name, 4) for name in names}
    return {
        name: GPUTierConfig(
            name=name,
            colab_gpu=name,
            quant="Q4_K_M",
            parallel_slots=counts[name],
            total_ctx=counts[name] * slots[name],
            max_ctx_per_slot=slots[name],
            rank=RANK[name],
            fallback_tiers=(fallback or {}).get(name, names[:i][::-1] + names[i + 1 :]),
        )
        for i, name in enumerate(names)
    }


SMALL = {"T4": 64 * K, "L4": 128 * K}
LARGE = {"A100": 128 * K, "G4": 256 * K}
EQUAL = {"L4": 128 * K, "A100": 128 * K, "G4": 128 * K}
GROW = {"L4": 128 * K, "A100": 128 * K, "G4": 256 * K}

# Parallel slots per tier
FEW = {"L4": 2, "A100": 6, "G4": 8}
MANY = {"L4": 4, "A100": 6, "G4": 8}


def completion(prompt_tokens: int, **extra: Any) -> dict[str, Any]:
    """A /v1/completions body whose prompt is estimated at exactly `prompt_tokens`."""
    return {"prompt": "x" * int(3.5 * (prompt_tokens - 256)), **extra}


def chat(prompt_tokens: int, **extra: Any) -> dict[str, Any]:
    """The same for /v1/chat/completions; keys and the role count as prompt text."""
    chars = int(3.5 * (prompt_tokens - 256)) - len("roleusercontent")
    return {"messages": [{"role": "user", "content": "x" * chars}], **extra}


def need(prompt_tokens: int, **extra: Any) -> int:
    return estimate_required_context(chat(prompt_tokens, **extra))


@contextlib.asynccontextmanager
async def running(
    backend: LedgerBackend,
    slots: dict[str, int],
    fallback: dict[str, list[str]] | None = None,
    parallel: dict[str, int] | None = None,
    **overrides: Any,
) -> AsyncIterator[ColabRuntimeManager]:
    settings = make_settings(gpu_tiers=make_tiers(slots, fallback, parallel), **overrides)
    mgr = ColabRuntimeManager(settings, backend)
    try:
        yield mgr
    finally:
        await asyncio.wait_for(mgr.shutdown(final=True), 5)


async def use(mgr: ColabRuntimeManager, ctx: int) -> str:
    lease = await asyncio.wait_for(mgr.acquire(estimated_ctx=ctx), 1)
    await lease.release()
    return lease.tier_name


# --- The estimate --------------------------------------------------------------------------------


@pytest.mark.parametrize("body", [chat, completion])
@pytest.mark.parametrize(
    ("prompt_tokens", "slot_ctx"),
    [
        (35_256, 43_725),
        (54_886, 65_536),
        (54_887, 65_537),
        (113_868, 131_072),
        (113_869, 131_073),
    ],
)
def test_required_slot_leaves_reply_room_and_margin(body, prompt_tokens, slot_ctx):
    assert estimate_required_context(body(prompt_tokens)) == slot_ctx


def test_required_slot_of_small_payloads_and_tool_definitions():
    hi = {"messages": [{"role": "user", "content": "hi"}]}
    assert estimate_required_context(hi) == 4_842
    assert estimate_required_context({"prompt": ""}) == 4_836
    for field in ("tools", "functions"):
        payload = {"messages": [], field: ["x" * 122_500]}
        assert estimate_required_context(payload) == 43_725


@pytest.mark.parametrize(
    "value", [None, 0, -1, 1, 8192, 32_768, 1_000_000, "32768", 4096.5, True], ids=repr
)
def test_max_tokens_is_forwarded_but_does_not_change_the_required_slot(value):
    settings = make_settings()
    for limits in (
        {"max_tokens": value},
        {"max_completion_tokens": value},
        {"max_tokens": 32_768, "max_completion_tokens": value},
    ):
        chat_upstream, chat_ctx, _ = normalize_chat_payload(chat(35_256, **limits), settings)
        text_upstream, text_ctx = normalize_completion_payload(
            completion(35_256, **limits), settings
        )
        assert chat_ctx == text_ctx == 43_725
        for upstream in (chat_upstream, text_upstream):
            sent = {k: upstream[k] for k in upstream if k in ("max_tokens", "max_completion_tokens")}
            assert sent == limits
            assert [type(v) for v in sent.values()] == [type(v) for v in limits.values()]


def test_max_tokens_is_not_added_when_the_client_sends_none():
    settings = make_settings()
    chat_upstream, _, _ = normalize_chat_payload(chat(300), settings)
    text_upstream, _ = normalize_completion_payload(completion(300), settings)
    for upstream in (chat_upstream, text_upstream):
        assert not {"max_tokens", "max_completion_tokens"} & upstream.keys()


# --- Promotion for a long prompt -----------------------------------------------------------------


@pytest.mark.parametrize("max_tokens", [1, 32_768])
@pytest.mark.parametrize(
    ("slots", "limit", "small", "large"),
    [(SMALL, 54_886, "T4", "L4"), (LARGE, 113_868, "A100", "G4")],
)
async def test_only_a_prompt_that_outgrows_the_slot_promotes(slots, limit, small, large, max_tokens):
    backend = LedgerBackend()
    async with running(backend, slots) as mgr:
        assert await use(mgr, need(300)) == small
        assert await use(mgr, need(35_256, max_tokens=max_tokens)) == small
        assert await use(mgr, need(limit, max_tokens=max_tokens)) == small
        assert (backend.n("create"), backend.n("stop")) == (1, 0)

        assert await use(mgr, need(limit + 1, max_tokens=max_tokens)) == large
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


@pytest.mark.parametrize("max_tokens", [1, 32_768])
@pytest.mark.parametrize(
    ("prompt_tokens", "tier"),
    [(35_256, "T4"), (54_886, "T4"), (54_887, "L4"), (57_344, "L4"), (61_000, "L4")],
)
async def test_cold_start_opens_the_tier_the_request_stays_on(prompt_tokens, tier, max_tokens):
    backend = LedgerBackend()
    async with running(backend, SMALL) as mgr:
        ctx = need(prompt_tokens, max_tokens=max_tokens)
        assert [await use(mgr, ctx) for _ in range(2)] == [tier, tier]
        assert (backend.n("create"), backend.n("stop")) == (1, 0)


@pytest.mark.parametrize("slots", [LARGE, {"G4": 128 * K}])
async def test_prompt_too_long_for_every_tier_uses_the_top_tier(slots):
    backend = LedgerBackend()
    async with running(backend, slots) as mgr:
        assert [await use(mgr, need(400_000)) for _ in range(3)] == ["G4"] * 3
        assert (backend.n("create"), backend.n("stop")) == (1, 0)


async def test_long_prompt_keeps_the_gpu_when_higher_tiers_have_equal_slots():
    backend = LedgerBackend()
    async with running(backend, EQUAL) as mgr:
        assert await use(mgr, need(300)) == "L4"
        for prompt_tokens in (113_869, 125_000, 400_000):
            assert [await use(mgr, need(prompt_tokens)) for _ in range(3)] == ["L4"] * 3
        assert (backend.n("create"), backend.n("stop")) == (1, 0)


async def test_long_prompt_keeps_the_gpu_while_the_larger_tier_has_no_quota():
    backend = LedgerBackend()
    backend.quota_fail = {"G4"}
    async with running(backend, GROW, fallback={"G4": ["L4", "A100"]}) as mgr:
        assert [await use(mgr, need(180_000)) for _ in range(2)] == ["L4", "L4"]
        assert (backend.n("create"), backend.n("stop")) == (2, 0)


async def test_promotion_skips_a_blocked_tier_for_a_higher_one_that_fits():
    """One promotion straight to G4, not a detour over L4, which is larger but still too small."""
    backend = LedgerBackend()
    slots = {"T4": 64 * K, "L4": 128 * K, "A100": 256 * K, "G4": 256 * K}
    async with running(backend, slots) as mgr:
        assert await use(mgr, need(300)) == "T4"
        mgr._mark_tier_quota_blocked("A100")
        assert await use(mgr, need(180_000)) == "G4"
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


@pytest.mark.parametrize("prompt_tokens", [60_000, 125_000])
async def test_long_prompt_takes_the_cheapest_tier_with_the_slots_it_can_get(prompt_tokens):
    """125,000 fits no tier, and G4 would not hold it any better than L4 does."""
    backend = LedgerBackend()
    async with running(backend, {"T4": 64 * K, **EQUAL}) as mgr:
        assert await use(mgr, need(300)) == "T4"
        assert [await use(mgr, need(prompt_tokens)) for _ in range(2)] == ["L4", "L4"]
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


async def test_context_promotion_ignores_the_fallback_order_of_a_blocked_tier():
    """The blocked G4 lists the old GPU first; following that would reopen it forever."""
    backend = LedgerBackend()
    slots = {"L4": 128 * K, "A100": 192 * K, "G4": 256 * K}
    async with running(backend, slots, fallback={"G4": ["L4", "A100"]}) as mgr:
        assert await use(mgr, need(300)) == "L4"
        mgr._mark_tier_quota_blocked("G4")
        assert [await use(mgr, need(200_000)) for _ in range(2)] == ["A100", "A100"]
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


# --- Promotion for concurrency -------------------------------------------------------------------


async def hold(mgr: ColabRuntimeManager, *ctxs: int) -> list[ActiveLease]:
    return [await asyncio.wait_for(mgr.acquire(estimated_ctx=ctx), 1) for ctx in ctxs]


async def release(leases: list[ActiveLease]) -> None:
    for lease in leases:
        await lease.release()


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0)


async def test_drain_backoff_applies_to_a_prompt_that_no_tier_can_help():
    backend = LedgerBackend()
    slots = {"L4": 128 * K, "A100": 128 * K}
    async with running(backend, slots, parallel=FEW, drain_timeout_seconds=0.3) as mgr:
        held = await hold(mgr, need(300), need(300))
        third = asyncio.create_task(mgr.acquire(need(125_000)))
        await until(lambda: mgr.state == RuntimeState.PROMOTING)

        lease = await asyncio.wait_for(third, 1.5)
        assert lease.tier_name == "L4"
        assert (backend.n("create"), backend.n("stop")) == (1, 0)
        await release([*held, lease])


async def test_concurrency_still_promotes_to_a_tier_with_equal_slots():
    backend = LedgerBackend()
    slots = {"L4": 128 * K, "A100": 128 * K}
    async with running(backend, slots, parallel=FEW) as mgr:
        held = await hold(mgr, need(300), need(300))
        third = asyncio.create_task(use(mgr, need(125_000)))
        await until(lambda: mgr.state == RuntimeState.PROMOTING)
        await release(held)
        assert await asyncio.wait_for(third, 1) == "A100"
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


@pytest.mark.parametrize("prompt_tokens", [300, 113_868, 113_869, 125_000])
async def test_oversized_prompt_does_not_promote_while_a_slot_is_free(prompt_tokens):
    backend = LedgerBackend()
    async with running(backend, EQUAL, parallel=MANY, promote_queue_threshold=4) as mgr:
        held = await hold(mgr, *[need(300)] * 3)
        assert await use(mgr, need(prompt_tokens)) == "L4"
        assert (backend.n("create"), backend.n("stop")) == (1, 0)
        await release(held)


@pytest.mark.parametrize("prompt_tokens", [300, 113_868, 113_869, 125_000])
async def test_oversized_prompt_does_not_make_a_concurrency_promotion_bigger(prompt_tokens):
    backend = LedgerBackend()
    async with running(backend, EQUAL, parallel=FEW, promote_queue_threshold=4) as mgr:
        held = await hold(mgr, *[need(300)] * 3)
        fourth = asyncio.create_task(use(mgr, need(prompt_tokens)))
        await until(lambda: mgr.state == RuntimeState.PROMOTING)
        await release(held)
        assert await asyncio.wait_for(fourth, 1) == "A100"
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


async def promote_with_late_request(
    mgr: ColabRuntimeManager, held: list[ActiveLease], late_ctx: int
) -> list[str]:
    """Start a concurrency promotion, queue one more request, then let the GPU drain."""
    third = asyncio.create_task(use(mgr, need(300)))
    await until(lambda: mgr.state == RuntimeState.PROMOTING)
    late = asyncio.create_task(use(mgr, late_ctx))
    await until(lambda: mgr.get_status()["queued"] == 2)
    await release(held)
    return await asyncio.wait_for(asyncio.gather(third, late), 1)


@pytest.mark.parametrize(
    ("slots", "prompt_tokens", "tier"),
    [
        (EQUAL, 125_000, "A100"),
        (GROW, 113_868, "A100"),
        (GROW, 125_000, "G4"),
        (GROW, 400_000, "G4"),
    ],
)
async def test_late_request_raises_the_target_only_for_larger_slots(slots, prompt_tokens, tier):
    backend = LedgerBackend()
    async with running(backend, slots, parallel=FEW) as mgr:
        held = await hold(mgr, need(300), need(300))
        assert await promote_with_late_request(mgr, held, need(prompt_tokens)) == [tier, tier]
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


async def test_late_request_does_not_raise_the_target_to_a_tier_without_quota():
    backend = LedgerBackend()
    backend.quota_fail = {"G4"}
    async with running(backend, GROW, fallback={"G4": ["L4", "A100"]}, parallel=FEW) as mgr:
        held = await hold(mgr, need(180_000), need(300))
        assert [lease.tier_name for lease in held] == ["L4", "L4"]
        tiers = await promote_with_late_request(mgr, held, need(180_000))
        assert tiers == ["A100", "A100"]
        assert (backend.n("create"), backend.n("stop")) == (3, 1)


async def test_waiting_requests_never_lower_the_target_of_a_prewarm():
    backend = LedgerBackend()
    async with running(backend, GROW, parallel=FEW) as mgr:
        held = await hold(mgr, need(300))
        prewarm = asyncio.create_task(mgr.prewarm(agents=8, context=1024))
        await until(lambda: mgr.state == RuntimeState.PROMOTING)
        await release(held)
        status = await asyncio.wait_for(prewarm, 1)
        assert status["active_session"]["tier"] == "G4"
        assert (backend.n("create"), backend.n("stop")) == (2, 1)


# --- Interfaces that take a slot size, and the HTTP path -----------------------------------------


async def test_explicit_slot_sizes_get_no_extra_margin():
    tiers = make_tiers(SMALL)
    assert select_tier_for_demand(tiers, 1, 65_536) == "T4"
    assert select_tier_for_demand(tiers, 1, 65_537) == "L4"
    async with running(LedgerBackend(), SMALL) as mgr:
        status = await asyncio.wait_for(mgr.prewarm(agents=1, context=65_536), 1)
        assert status["active_session"]["tier"] == "T4"


async def test_http_requests_with_large_max_tokens_stay_on_the_running_gpu():
    backend = LedgerBackend()
    app = create_app(make_settings(gpu_tiers=make_tiers(SMALL)), backend)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for path, body in (
                ("/v1/chat/completions", chat(300)),
                ("/v1/chat/completions", chat(35_256, max_tokens=32_768)),
                ("/v1/completions", completion(35_256, max_tokens=32_768)),
            ):
                resp = await asyncio.wait_for(client.post(path, json=body), 5)
                assert resp.status_code == 502  # the fake backend runs no model server
        assert app.state.manager.active_session.tier.name == "T4"
        assert (backend.n("create"), backend.n("stop")) == (1, 0)
