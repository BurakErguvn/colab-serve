"""A dropped tunnel, interrupted at every turn of the event loop.

Each test first counts the turns of an undisturbed run and then repeats it,
interrupting after `k` turns with a new backend and manager every time.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.spec.cancelled_support import leave, release
from tests.spec.shutdown_support import assert_clean, settle, ticks
from tests.spec.tunnel_lost_support import (
    ALWAYS,
    consistent,
    count_turns,
    flaky,
    get_lease,
    lose,
    lost,
    release_result,
    retry,
    turns,
    with_session,
)


async def cancel(task):
    """Cancel the request if it is still running."""
    if not task.done():
        await leave(task)


# --------------------------------------------------------------------------- AC-8

async def dropped(env):
    b, m, _ = await with_session(env, shutdown_timeout_seconds=1)
    lose(b, m)
    return b, m


async def turns_of_an_undisturbed_replacement(env) -> int:
    b, m = await dropped(env)
    task = env.spawn(m.acquire())
    n = await count_turns(m, task, 2000)
    assert task.done(), "the undisturbed request did not finish"
    await release(task.result())
    return n


async def test_ac8_leaving_at_every_step_keeps_the_manager_usable(env, monkeypatch):
    """Wherever the request leaves, the old session is closed once and the next one works."""
    retry(monkeypatch, 0)
    for k in range(1, await turns_of_an_undisturbed_replacement(env) + 3):
        b, m = await dropped(env)
        task = env.spawn(m.acquire())
        await turns(m, k, f"k={k}, before leaving:")
        await cancel(task)
        await turns(m, 40, f"k={k}, after leaving:")
        await release_result(task)

        lease = await get_lease(m)
        assert b.server == {lease.session_name}, f"k={k}"
        assert b.n("stop") == b.n("create") - 1, f"k={k}: {b.calls}"
        assert lost(m) == 1, f"k={k}"
        await release(lease)


async def test_ac8_shutdown_at_every_step_leaves_nothing_behind(env, monkeypatch):
    """Wherever shutdown lands, no session survives, none is stopped twice and it stays usable."""
    retry(monkeypatch, 0)
    for k in range(1, await turns_of_an_undisturbed_replacement(env) + 3):
        b, m = await dropped(env)
        task = env.spawn(m.acquire())
        await turns(m, k, f"k={k}, before shutdown:")
        await asyncio.wait_for(m.shutdown(), 1)
        assert_clean(b, m, f"k={k}, after shutdown")
        await settle([task], 1)
        assert_clean(b, m, f"k={k}, after the request")
        await release_result(task)

        lease = await get_lease(m)
        assert lease.session_name, f"k={k}"
        await release(lease)


async def test_ac8_begin_drain_at_every_step_stays_consistent(env, monkeypatch):
    """Wherever the drain starts, the state matches the session and the final shutdown is clean."""
    retry(monkeypatch, 0)
    for k in range(1, await turns_of_an_undisturbed_replacement(env) + 3):
        b, m = await dropped(env)
        task = env.spawn(m.acquire())
        await turns(m, k, f"k={k}, before the drain:")
        m.begin_drain()
        assert consistent(m), f"k={k}: right after begin_drain, {m.state}"
        await turns(m, 10, f"k={k}, after begin_drain:")
        await asyncio.wait_for(m.shutdown(final=True), 2)
        assert_clean(b, m, f"k={k}, after shutdown")
        await settle([task], 1)
        await release_result(task)


# --------------------------------------------------------------------------- AC-21

FAILURES = [pytest.param(2, id="two-failures"), pytest.param(ALWAYS, id="always-failing")]


async def reconnecting(env, failures):
    b, m, _ = await with_session(env, shutdown_timeout_seconds=1)
    flaky(b, m, failures)
    return b, m


async def turns_of_an_undisturbed_reconnect(env, failures) -> int:
    b, m = await reconnecting(env, failures)
    task = env.spawn(m.acquire())
    n = await count_turns(m, task, 60)
    await cancel(task)  # with endless failures the request is still trying
    await release_result(task)
    return n


@pytest.mark.parametrize("failures", FAILURES)
async def test_ac21_leaving_at_every_step_of_the_retries(env, monkeypatch, failures):
    """A request that leaves ends the attempts and neither stops nor replaces the session."""
    retry(monkeypatch, 60, 0)
    for k in range(1, await turns_of_an_undisturbed_reconnect(env, failures) + 3):
        b, m = await reconnecting(env, failures)
        task = env.spawn(m.acquire())
        await turns(m, k, f"k={k}, before leaving:")
        await cancel(task)
        await turns(m, 20, f"k={k}, after leaving:")
        attempts = b.n("reconnect")
        await turns(m, 20, f"k={k}, later:")
        assert b.n("reconnect") == attempts, f"k={k}: attempts went on without a request"
        assert b.n("stop") == 0, f"k={k}"
        assert b.n("create") == 1, f"k={k}"
        await release_result(task)


@pytest.mark.parametrize("failures", FAILURES)
async def test_ac21_shutdown_at_every_step_of_the_retries(env, monkeypatch, failures):
    """After shutdown returns, no new attempt starts and no session is left."""
    retry(monkeypatch, 60, 0)
    for k in range(1, await turns_of_an_undisturbed_reconnect(env, failures) + 3):
        b, m = await reconnecting(env, failures)
        task = env.spawn(m.acquire())
        await turns(m, k, f"k={k}, before shutdown:")
        await asyncio.wait_for(m.shutdown(), 1)
        attempts = b.n("reconnect")
        assert_clean(b, m, f"k={k}, after shutdown")
        await settle([task], 1)
        await ticks(20)
        assert b.n("reconnect") == attempts, f"k={k}: an attempt started after shutdown"
        assert_clean(b, m, f"k={k}, after the request")
        await release_result(task)
