"""Requests that leave while they wait: their place in the queue, and what was begun for them."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import uvicorn

from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import ActiveLease, ColabRuntimeManager, RuntimeState
from tests.shutdown_fakes import LedgerBackend, make_settings, ticks
from tests.test_sse_keepalive import (
    CHAT,
    CHAT_BODY,
    E1,
    HEAD,
    SILENCE,
    Env,
    leave,
    plain_response,
    running,
    until,
)

ENOUGH = 60  # event loop turns after which nothing moves any more
QUIET_BODY = {"messages": CHAT_BODY["messages"]}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)


def make(**overrides: Any) -> tuple[LedgerBackend, ColabRuntimeManager]:
    values = dict(preset="devstral-small", orphan_check_seconds=0)
    backend = LedgerBackend()
    return backend, ColabRuntimeManager(make_settings(**(values | overrides)), backend)


def queued(m: ColabRuntimeManager) -> int:
    return m.get_status()["queued"]


async def cancelled(*tasks: asyncio.Task[Any]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.wait(tasks, timeout=1)
    assert all(task.cancelled() for task in tasks)


async def within(task: Any, seconds: float = 1) -> Any:
    return await asyncio.wait_for(task, seconds)


def leases(*tasks: asyncio.Task[ActiveLease]) -> list[ActiveLease]:
    return [task.result() for task in tasks if task.done() and not task.cancelled()]


def problems(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


# --- Starts ---------------------------------------------------------------------------------


@pytest.mark.parametrize("collecting", [0, 5])
async def test_only_a_requested_session_is_started_for_nobody(collecting, caplog):
    outcomes = set()
    for k in range(40):
        # With an endless collection time, the event ends it after exactly `collecting` turns.
        b, m = make(burst_coalesce_seconds=1000 if collecting else 0)
        request = asyncio.create_task(m.acquire())
        await ticks(min(k, collecting))
        if k > collecting:
            m._coalesce_early_event.set()
            await ticks(k - collecting)
        request.cancel()
        await asyncio.wait([request])
        created = b.n("create")
        assert queued(m) == 0, k
        m._coalesce_early_event.set()
        await ticks(ENOUGH)
        assert k > collecting or b.calls == [], k
        assert b.n("create") == created, k
        assert m.state == (RuntimeState.READY if created else RuntimeState.STOPPED), k
        assert m.in_flight == len(leases(request)), k
        assert not m._owned or created, k
        outcomes.add(created)
    assert outcomes == {0, 1}
    assert not problems(caplog)


@pytest.mark.parametrize("quota_fail", [set(), {"L4"}])
@pytest.mark.parametrize("arrival", [-1, 0, 1, 2, 3, 5, 8])
async def test_another_request_is_served_whenever_the_first_one_leaves(quota_fail, arrival):
    for k in range(45):
        b, m = make()
        b.quota_fail = quota_fail
        first = asyncio.create_task(m.acquire())
        await ticks(k)
        if arrival < 0:
            second = asyncio.create_task(m.acquire())
            await ticks(-arrival)
            first.cancel()
        else:
            first.cancel()
            await ticks(arrival)
            second = asyncio.create_task(m.acquire())
        await within(asyncio.wait([first, second]))
        assert second in (await asyncio.wait([second]))[0]
        assert m.in_flight == len(leases(first, second)), k
        assert second.result() and queued(m) == 0, k
        assert m.state == RuntimeState.READY, k
        assert len(b.server) == 1, k


@pytest.mark.parametrize("leaving, tier, queue", [(0, "L4", 4), (3, "L4", 1)])
async def test_the_gpu_is_chosen_for_those_who_stay(leaving, tier, queue):
    b, m = make(burst_coalesce_seconds=0.3)
    requests = [asyncio.create_task(m.acquire()) for _ in range(4)]
    await ticks(5)
    if leaving:
        await cancelled(*requests[:leaving])
    assert (m.state, queued(m)) == (RuntimeState.COALESCING, queue)
    served = [await within(request, 3) for request in requests[leaving:]]
    assert [lease.tier_name for lease in served] == [tier] * len(served)
    assert (m.in_flight, b.n("create")) == (len(served), 1)


@pytest.mark.parametrize("stays, creates, state", [(False, 1, "stopped"), (True, 2, "ready")])
async def test_the_next_tier_is_only_tried_for_somebody(stays, creates, state, caplog):
    b, m = make()
    b.quota_fail = {"L4"}
    b.hold("create")
    requests = [asyncio.create_task(m.acquire()) for _ in range(2)]
    await within(b.reached["create"].wait())
    await cancelled(*requests[: 1 if stays else 2])
    b.gates["create"].set()
    await ticks(ENOUGH)
    assert (m.state.value, b.n("create"), len(b.server)) == (state, creates, int(stays))
    assert m.in_flight == int(stays)
    if stays:
        assert (await within(requests[1])).tier_name == "A100"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_a_gpu_that_nobody_uses_is_stopped_when_idle():
    b, m = make(idle_timeout_seconds=0.2)
    m.start_background_tasks()
    try:
        b.hold("bootstrap")
        request = asyncio.create_task(m.acquire())
        await within(b.reached["bootstrap"].wait())
        await cancelled(request)
        await asyncio.sleep(0.3)  # starting takes longer than the idle timeout
        assert (m.state, queued(m), b.n("stop")) == (RuntimeState.STARTING, 0, 0)
        b.gates["bootstrap"].set()
        await until(lambda: m.state == RuntimeState.READY, 1)
        await until(lambda: m.state == RuntimeState.STOPPED, 2)
        assert (b.server, b.n("stop")) == (set(), 1)
    finally:
        await m.shutdown(final=True)


async def test_leaving_during_a_shutdown_changes_nothing():
    for k in range(40):
        for leave_first in (True, False):
            b, m = make()
            request = asyncio.create_task(m.acquire())
            await ticks(k)
            if leave_first:
                request.cancel()
            stopping = asyncio.create_task(m.shutdown())
            if not leave_first:
                await ticks(1)
                request.cancel()
            await within(stopping)
            await asyncio.wait([request])
            await ticks(ENOUGH)
            assert m.state == RuntimeState.STOPPED, k
            assert b.server == set(), k
            assert not m._lock.locked(), k
            lease = await within(m.acquire())  # the manager is as good as new
            assert m.state == RuntimeState.READY, k
            await lease.release()


async def test_leases_outlive_the_begin_of_the_service_exit():
    b, m = make()
    for _ in range(2):
        await within(m.acquire())
    m.begin_drain()
    await ticks(ENOUGH)
    assert (m.state, m.in_flight, b.n("stop")) == (RuntimeState.READY, 2, 0)
    with pytest.raises(ColabDriverError):
        await within(m.acquire())


# --- Prewarm --------------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["usage", "create", "bootstrap", "tunnel"])
async def test_a_start_for_a_prewarm_ignores_who_leaves(step):
    b, m = make()
    b.hold(step)
    prewarm = asyncio.create_task(m.prewarm())
    await ticks(3)
    request = asyncio.create_task(m.acquire())
    await within(b.reached[step].wait())
    assert queued(m) == 2
    await cancelled(prewarm, request)
    assert queued(m) == 0
    b.gates[step].set()
    await ticks(ENOUGH)
    assert (m.state, b.n("create"), b.n("stop")) == (RuntimeState.READY, 1, 0)


async def test_only_the_start_for_a_prewarm_ignores_who_leaves():
    b, m = make()
    b.hold("usage")
    prewarm = asyncio.create_task(m.prewarm(agents=4, context=32768))
    await ticks(3)
    request = asyncio.create_task(m.acquire())
    await within(b.reached["usage"].wait())
    await cancelled(request, prewarm)
    assert (m.state, queued(m)) == (RuntimeState.STARTING, 0)
    b.gates["usage"].set()
    await ticks(ENOUGH)
    assert m.active_session is not None and m.active_session.tier.name == "A100"

    # That was about one start only: the next one belongs to a request again.
    await within(m.shutdown())
    creates = b.n("create")
    b.hold("usage")
    request = asyncio.create_task(m.acquire())
    await within(b.reached["usage"].wait())
    await cancelled(request)
    b.gates["usage"].set()
    await ticks(ENOUGH)
    assert (m.state, b.n("create")) == (RuntimeState.STOPPED, creates)


async def test_a_prewarm_that_joined_a_request_counts_like_one():
    b, m = make(burst_coalesce_seconds=0.3)
    request = asyncio.create_task(m.acquire())
    await ticks(3)
    prewarm = asyncio.create_task(m.prewarm())
    await ticks(3)
    assert queued(m) == 2
    await cancelled(request)
    assert (m.state, queued(m)) == (RuntimeState.COALESCING, 1)
    await cancelled(prewarm)
    assert m.state == RuntimeState.STOPPED
    await asyncio.sleep(0.4)
    assert b.calls == []


# --- The manager lock -----------------------------------------------------------------------


@pytest.mark.parametrize("turns", [0, 1, 2])
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_leaving_while_the_lock_is_handed_over(turns, cancel_first):
    b, m = make()
    held = await within(m.acquire())
    await m._lock.acquire()
    leaving, staying = [asyncio.create_task(m.acquire()) for _ in range(2)]
    await ticks(3)
    if cancel_first:
        leaving.cancel()
        await ticks(turns)
        m._lock.release()
    else:
        m._lock.release()
        await ticks(turns)
        leaving.cancel()
    await within(staying)
    await asyncio.wait([leaving])
    assert m.in_flight == 1 + len(leases(leaving, staying))
    assert not m._lock.locked()
    await held.release()


async def test_leaving_while_reopening_the_tunnel():
    b, m = make()
    held = await within(m.acquire())
    assert m.active_session is not None
    m.active_session.tunnel.process = SimpleNamespace(returncode=1)  # type: ignore[assignment]
    b.hold("reconnect")
    first = asyncio.create_task(m.acquire())
    await within(b.reached["reconnect"].wait())
    second = asyncio.create_task(m.acquire())
    await ticks(3)
    await cancelled(first)
    b.gates["reconnect"].set()
    await within(second)
    assert (m.in_flight, b.n("reconnect"), b.n("stop")) == (2, 2, 0)
    await held.release()


# --- HTTP -----------------------------------------------------------------------------------

shapes = pytest.mark.parametrize(
    "body, interval", [(QUIET_BODY, 5), (CHAT_BODY, 5), (CHAT_BODY, 0)], ids=["json", "sse", "sse0"]
)


@shapes
async def test_client_leaves_while_no_gpu_was_requested(body, interval, caplog):
    async with running(
        [SILENCE], warm=False, sse_keepalive_seconds=interval, burst_coalesce_seconds=0.5
    ) as env:
        call = env.call(body=body)
        await until(lambda: queued(env.manager) == 1)
        call.disconnect.set()
        await call.finish(1)
        assert (env.manager.state, queued(env.manager)) == (RuntimeState.STOPPED, 0)
        await asyncio.sleep(0.6)
        await env.assert_no_leak()
        assert (env.backend.calls, env.upstream.requests) == ([], [])
    assert not problems(caplog)


@shapes
async def test_client_leaves_while_the_model_works(body, interval, caplog):
    async with running([SILENCE], sse_keepalive_seconds=interval) as env:
        call = env.call(body=body)
        await until(lambda: env.upstream.requests)
        assert env.manager.in_flight == 1
        call.disconnect.set()
        await call.finish(1)
        await env.assert_no_leak()
        await until(lambda: env.upstream.closed_by_client == 1, 1)
    assert not problems(caplog)


async def test_prewarm_client_may_leave():
    async with running(warm=False) as env:
        call = env.call("/admin/prewarm", {})
        await within(env.backend.reached["bootstrap"].wait())
        call.disconnect.set()
        await asyncio.sleep(0.05)
        assert queued(env.manager) == 1
        env.backend.gates["bootstrap"].set()
        await call.finish(1)
        assert (call.status, env.manager.state) == (200, RuntimeState.READY)


@shapes
async def test_real_client_leaves(body, interval, caplog):
    async with running(
        [SILENCE], warm=False, sse_keepalive_seconds=interval, burst_coalesce_seconds=0.5
    ) as env:
        config = uvicorn.Config(env.app, port=0, lifespan="off", log_config=None)
        server = uvicorn.Server(config)
        serving = asyncio.create_task(server.serve())
        try:
            await until(lambda: server.started)
            url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}{CHAT}"
            async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
                request = asyncio.create_task(client.post(url, json=body))
                await until(lambda: queued(env.manager) == 1)
                await cancelled(request)
                await until(lambda: env.manager.state == RuntimeState.STOPPED, 1)
                assert (queued(env.manager), env.backend.calls) == (0, [])

                env.backend.gates["bootstrap"].set()
                request = asyncio.create_task(client.post(url, json=body))
                await until(lambda: env.upstream.requests)
                await cancelled(request)
                await until(lambda: env.manager.in_flight == 0, 1)
                await until(lambda: env.upstream.closed_by_client == 1, 1)
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 5)
    assert not problems(caplog)


@shapes
async def test_client_leaves_while_the_lease_is_granted(body, interval, caplog):
    async with running([SILENCE], sse_keepalive_seconds=interval) as env:
        acquire = env.manager.acquire
        for t in range(-6, 12):  # event loop turns from the lease to the leaving client
            granted, waiting = asyncio.Event(), asyncio.Event()

            async def acquire_later(*args: Any, **kwargs: Any) -> Any:
                waiting.set()
                await granted.wait()
                return await acquire(*args, **kwargs)

            env.manager.acquire = acquire_later
            call = env.call(body=body)
            await within(waiting.wait())
            if t < 0:
                call.disconnect.set()
                await ticks(-t)
            granted.set()
            await ticks(t)
            call.disconnect.set()
            await call.finish(1)
            await env.assert_no_leak()
    assert not problems(caplog)


@pytest.mark.parametrize("how", ["disconnect", "cancel"])
@shapes
async def test_client_leaves_while_the_answer_arrives(body, interval, how, caplog):
    """Also in the turn in which the answer is there but the response has not started yet."""
    answers: list[asyncio.Event] = []

    def steps(n: int, _: str) -> list[Any]:
        first = [HEAD, E1, SILENCE] if body is CHAT_BODY else [plain_response(200, b"{}")]
        return [answers[n], *first]

    async with running(steps, sse_keepalive_seconds=interval) as env:
        for t in range(25):
            answers.append(asyncio.Event())
            call = env.call(body=body)
            await until(lambda: len(env.upstream.requests) == t + 1)
            answers[t].set()
            await ticks(t)
            if how == "disconnect":
                call.disconnect.set()
            else:
                call.task.cancel()
            await asyncio.wait([call.task], timeout=1)
            assert call.task.done(), t
            assert call.task.cancelled() or call.task.exception() is None, t
            await env.assert_no_leak()
    assert not problems(caplog)


async def assert_released(env: Env, holder: asyncio.Task[ActiveLease]) -> None:
    """The request that held the lock has the only lease left."""
    env.backend.gates["reconnect"].set()
    lease = await within(holder)
    await until(lambda: env.manager.in_flight == 1, 1)
    await lease.release()
    assert env.manager.in_flight == 0


async def hold_lock(env: Env) -> asyncio.Task[ActiveLease]:
    env.manager.active_session.tunnel.process = SimpleNamespace(returncode=1)
    env.backend.hold("reconnect")
    holder = asyncio.create_task(env.manager.acquire())
    await within(env.backend.reached["reconnect"].wait())
    return holder


async def test_a_plain_answer_does_not_wait_for_the_lock():
    answer = asyncio.Event()
    async with running([answer, plain_response(200, b"{}")]) as env:
        call = env.call(body=QUIET_BODY)
        await until(lambda: env.upstream.requests)
        holder = await hold_lock(env)
        answer.set()
        await call.finish(1)
        assert (call.status, call.body) == (200, b"{}")
        await assert_released(env, holder)


@pytest.mark.parametrize("how", ["disconnect", "cancel"])
async def test_a_plain_request_leaves_while_the_lock_is_held(how):
    async with running([SILENCE]) as env:
        call = env.call(body=QUIET_BODY)
        await until(lambda: env.upstream.requests)
        holder = await hold_lock(env)
        await leave(call, how)
        assert env.manager.in_flight == 1
        await until(lambda: env.upstream.closed_by_client == 1, 1)
        await assert_released(env, holder)


@shapes
async def test_leaving_twice_still_releases_the_lease(body, interval):
    async with running([SILENCE], sse_keepalive_seconds=interval) as env:
        for t in range(8):  # event loop turns between the two
            call = env.call(body=body)
            await until(lambda: len(env.upstream.requests) == t + 1)
            call.disconnect.set()
            await ticks(t)
            call.task.cancel()
            await ticks(1)
            call.task.cancel()
            await asyncio.wait([call.task], timeout=1)
            await env.assert_no_leak()
            await until(lambda: env.upstream.closed_by_client == t + 1, 1)


async def test_plain_requests_that_stay_keep_their_errors(caplog):
    async with running(warm=False) as env:
        env.backend.gates["bootstrap"].set()
        env.backend.fail["bootstrap"] = ColabDriverError("no GPU")
        call = env.call(body=QUIET_BODY)
        await call.finish(1)
        assert (call.status, json.loads(call.body)) == (503, {"detail": "no GPU"})

        env.backend.fail["bootstrap"] = KeyError("secret")
        call = env.call(body=QUIET_BODY)
        with pytest.raises(KeyError):  # uvicorn logs it as well, but only if the client stays
            await call.finish(1)
        assert call.status == 500
        assert b"secret" not in call.body
    assert any(r.exc_info for r in caplog.records if r.name == "colab_serve.server")
