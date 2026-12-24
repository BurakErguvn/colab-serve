"""A dropped SSH tunnel: reopen it for a while, or else stop the session and start a new GPU."""

from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace
from typing import Any

import pytest

from colab_serve import scheduler
from colab_serve.colab_driver import AuthRequiredError, ColabDriverError, TunnelHandle
from colab_serve.scheduler import ColabRuntimeManager, RuntimeState
from tests.orphan_fakes import OrphanBackend
from tests.shutdown_fakes import LedgerBackend, make_settings, ticks
from tests.test_sse_keepalive import CHAT_BODY, KEEPALIVE, plain_response, running, until

ALWAYS = 10**6

ERRORS = [ColabDriverError, AuthRequiredError, OSError, RuntimeError, TimeoutError]
every_error = pytest.mark.parametrize(
    "error",
    [error("x") for error in ERRORS],
    ids=lambda error: type(error).__name__,
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)


@pytest.fixture
def retry(monkeypatch):
    def set_times(window: float, delay: float = 5.0) -> None:
        monkeypatch.setattr(scheduler, "TUNNEL_RETRY_WINDOW_SECONDS", window)
        monkeypatch.setattr(scheduler, "TUNNEL_RETRY_DELAY_SECONDS", delay)

    return set_times


async def within(awaitable: Any, seconds: float = 1) -> Any:
    return await asyncio.wait_for(awaitable, seconds)


async def with_gpu(
    backend: LedgerBackend | None = None, **settings: Any
) -> tuple[Any, ColabRuntimeManager, str]:
    """A manager whose GPU is ready and idle, and the name of that session."""
    b = backend or LedgerBackend()
    m = ColabRuntimeManager(make_settings(**settings), b)
    lease = await within(m.acquire())
    await lease.release()
    return b, m, lease.session_name


def drop_tunnel(b: LedgerBackend, m: ColabRuntimeManager, failures: int, error: Any = None) -> list:
    """Drop the tunnel and let that many attempts to reopen it fail; returns their start times."""
    assert m.active_session is not None
    m.active_session.tunnel.process = SimpleNamespace(returncode=1)  # type: ignore[assignment]
    started: list[float] = []

    async def open_tunnel(*args: Any, force: bool = False, **kwargs: Any) -> TunnelHandle:
        if force:
            started.append(time.monotonic())
        handle = await type(b).open_tunnel(b, *args, force=force, **kwargs)
        if force and len(started) <= failures:
            raise error or ColabDriverError("tunnel gone")
        return handle

    b.open_tunnel = open_tunnel  # type: ignore[method-assign]
    return started


def stop_reasons(m: ColabRuntimeManager) -> list[str]:
    return [entry["stop_reason"] for entry in m.get_status()["history"]]


def assert_consistent(m: ColabRuntimeManager, note: object = "") -> None:
    assert (m.state == RuntimeState.READY) == (m.active_session is not None), note


async def cancel(task: asyncio.Task[Any]) -> None:
    task.cancel()
    await asyncio.wait([task], timeout=1)
    assert task.cancelled()


async def assert_rejected(*tasks: Any) -> None:
    for task in tasks:
        with pytest.raises(ColabDriverError):
            await within(task)


# --- The tunnel can be reopened -------------------------------------------------------------


def test_retry_times():
    assert scheduler.TUNNEL_RETRY_WINDOW_SECONDS == 60
    assert scheduler.TUNNEL_RETRY_DELAY_SECONDS == 5


@every_error
async def test_gpu_is_kept_if_the_tunnel_reopens_in_time(retry, error):
    retry(5, 0.02)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, 3, error)
    *leases, status = await within(asyncio.gather(*(m.acquire() for _ in range(5)), m.prewarm()))
    assert {lease.session_name for lease in leases} == {name}
    assert status["active_session"]["session_name"] == name
    assert (len(attempts), b.n("create"), b.n("stop"), m.in_flight) == (4, 1, 0, 5)
    assert m.state == RuntimeState.READY
    await m.shutdown()


async def test_running_attempt_is_not_cut_off(retry):
    retry(0.1, 0.02)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, 0)
    b.hold("reconnect")
    request = asyncio.create_task(m.acquire())
    await asyncio.sleep(0.25)
    assert not request.done() and b.n("stop") == 0
    b.gates["reconnect"].set()
    assert (await within(request)).session_name == name
    assert len(attempts) == 1 and b.cancelled == []
    await m.shutdown()


async def test_idle_stop_waits_for_the_attempts(retry):
    retry(5, 0.3)
    b, m, name = await with_gpu(idle_timeout_seconds=0.15)
    attempts = drop_tunnel(b, m, 1)
    request = asyncio.create_task(m.acquire())
    await until(lambda: attempts)
    m.start_background_tasks()
    lease = await within(request)
    assert lease.session_name == name and b.n("stop") == 0
    await lease.release()
    await until(lambda: m.state == RuntimeState.STOPPED)
    assert stop_reasons(m) == ["idle_timeout"]
    await m.shutdown()


async def test_leaving_between_attempts_ends_them_until_the_next_request(retry):
    retry(60, 30)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, 1)
    request = asyncio.create_task(m.acquire())
    await until(lambda: attempts)
    await ticks(20)
    status = m.get_status()
    assert (status["state"], status["active_session"]["session_name"]) == ("ready", name)
    await cancel(request)
    await asyncio.sleep(0.05)
    assert (len(attempts), b.n("stop"), m.state) == (1, 0, RuntimeState.READY)
    assert (await within(m.acquire())).session_name == name
    assert len(attempts) == 2
    await m.shutdown()


# --- How long it is tried -------------------------------------------------------------------


async def test_attempts_are_spaced_and_end_with_the_window(retry):
    retry(0.5, 0.1)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS)
    assert (await within(m.acquire(), 2)).session_name != name
    assert 3 <= len(attempts) <= 6
    assert all(later - earlier >= 0.095 for earlier, later in zip(attempts, attempts[1:]))
    assert attempts[-1] - attempts[0] <= 0.5
    await m.shutdown()


async def test_no_wait_after_the_last_attempt(retry):
    retry(0.5, 0.6)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS)
    assert (await within(m.acquire(), 0.3)).session_name != name
    assert len(attempts) == 1
    await m.shutdown()


async def test_next_request_gets_only_the_rest_of_the_window(retry):
    retry(0.8, 0.05)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS)
    b.hold("stop")
    request = asyncio.create_task(m.acquire())
    await asyncio.sleep(0.5)
    await cancel(request)
    request = asyncio.create_task(m.acquire())
    await within(b.reached["stop"].wait(), 2)
    assert 0.65 < time.monotonic() - attempts[0] < 1.15
    b.gates["stop"].set()
    assert (await within(request)).session_name != name
    await m.shutdown()


async def test_request_after_the_window_gets_a_new_one(retry):
    retry(0.3, 0.05)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, 4)
    request = asyncio.create_task(m.acquire())
    await until(lambda: attempts)
    await cancel(request)
    await asyncio.sleep(0.35)
    assert (await within(m.acquire())).session_name == name
    assert b.n("stop") == 0
    await m.shutdown()


async def test_next_drop_gets_a_new_window(retry):
    retry(0.6, 0.05)
    b, m, name = await with_gpu()
    drop_tunnel(b, m, 1)
    await (await within(m.acquire())).release()
    await asyncio.sleep(0.4)
    drop_tunnel(b, m, 6)  # takes longer than the rest of the first window
    assert (await within(m.acquire())).session_name == name
    assert b.n("stop") == 0
    await m.shutdown()


# --- The tunnel stays closed ----------------------------------------------------------------


@every_error
async def test_request_gets_a_new_gpu(retry, error):
    retry(0)
    b, m, old = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS, error)
    lease = await within(m.acquire())
    assert lease.session_name != old
    assert b.server == {lease.session_name}
    assert (len(attempts), b.n("create"), b.n("stop"), m.in_flight) == (1, 2, 1, 1)
    assert b.calls.index(("stopped", old)) < b.calls.index(("create", lease.session_name))
    assert stop_reasons(m) == ["tunnel_lost"]
    assert (await within(m.acquire())).session_name == lease.session_name
    await m.shutdown()


async def test_failed_new_start_does_not_block_the_next_request(retry):
    retry(0)
    b, m, _ = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS)
    b.fail["create"] = ColabDriverError("offline")
    for _ in range(3):
        with pytest.raises(ColabDriverError, match="offline"):
            await within(m.acquire())
        assert (m.state, m.active_session, m.in_flight) == (RuntimeState.STOPPED, None, 0)
    del b.fail["create"]
    await within(m.acquire())
    assert len(attempts) == 1
    assert stop_reasons(m) == ["tunnel_lost"]
    await m.shutdown()


async def test_all_waiting_calls_share_the_new_gpu(retry):
    retry(0)
    b, m, old = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS)
    b.hold("stop")
    requests = [asyncio.create_task(m.acquire()) for _ in range(5)]
    prewarm = asyncio.create_task(m.prewarm())
    await within(b.reached["stop"].wait())
    await asyncio.sleep(0.05)
    status = m.get_status()
    assert (status["state"], status["active_session"]) == ("stopping", None)
    assert status["idle_remaining_seconds"] is None
    assert b.n("create") == 1
    b.gates["stop"].set()
    leases = await within(asyncio.gather(*requests))
    assert (await within(prewarm))["state"] == "ready"
    assert len({lease.session_name for lease in leases} | {old}) == 2
    assert (len(attempts), b.n("create"), b.n("stop"), m.in_flight) == (1, 2, 1, 5)
    await m.shutdown()


@pytest.mark.parametrize("step", ["stop", "usage"])
async def test_new_gpu_waits_for_the_stop_although_the_first_request_left(retry, step):
    retry(0)
    b, m, _ = await with_gpu()
    drop_tunnel(b, m, ALWAYS)
    b.hold(step)
    request = asyncio.create_task(m.acquire())
    await within(b.reached[step].wait())
    await cancel(request)
    await ticks(20)
    assert (m.state, m.active_session) == (RuntimeState.STOPPING, None)
    request = asyncio.create_task(m.acquire())
    await asyncio.sleep(0.05)
    assert b.n("create") == 1
    b.gates[step].set()
    assert b.server == {(await within(request)).session_name}
    assert b.n("stop") == 1 and stop_reasons(m) == ["tunnel_lost"]
    await m.shutdown()


async def test_no_new_gpu_if_everybody_has_left(retry):
    retry(0)
    b, m, _ = await with_gpu()
    drop_tunnel(b, m, ALWAYS)
    b.hold("stop")
    request = asyncio.create_task(m.acquire())
    await within(b.reached["stop"].wait())
    await cancel(request)
    b.gates["stop"].set()
    await until(lambda: m.state == RuntimeState.STOPPED, 1)
    await ticks(30)
    assert (b.n("create"), b.n("stop"), b.server) == (1, 1, set())
    assert stop_reasons(m) == ["tunnel_lost"]


async def test_leases_of_the_lost_session_count_until_they_are_released(retry):
    retry(0)
    b, m, _ = await with_gpu(idle_timeout_seconds=0.2)
    old = await within(m.acquire())
    drop_tunnel(b, m, ALWAYS)
    new = await within(m.acquire())
    assert m.in_flight == 2
    m.start_background_tasks()
    await old.release()
    await asyncio.sleep(0.35)
    assert (m.in_flight, m.state) == (1, RuntimeState.READY)
    await new.release()
    await until(lambda: m.state == RuntimeState.STOPPED)
    assert b.server == set()
    await m.shutdown()


async def test_session_that_would_not_stop_is_stopped_again_and_never_adopted(retry):
    retry(0)
    b, m, old = await with_gpu(OrphanBackend())
    attempts = drop_tunnel(b, m, 1)  # a later attempt would succeed
    b.failing_stops[old] = 1
    lease = await within(m.acquire())
    assert b.server == {lease.session_name}
    assert [name for op, name in b.calls if op == "stop"] == [old, old]
    assert len(attempts) == 1
    await m.shutdown()


async def test_error_while_stopping_does_not_block_the_new_gpu(retry, caplog):
    retry(0)
    b, m, old = await with_gpu()
    drop_tunnel(b, m, ALWAYS)
    b.fail["stop"] = OSError("no colab")
    assert (await within(m.acquire())).session_name != old
    assert any(r.levelname == "ERROR" and old in r.getMessage() for r in caplog.records)
    del b.fail["stop"]
    await m.shutdown()


# --- Shutdown -------------------------------------------------------------------------------


@pytest.mark.parametrize("drain", [False, True])
async def test_shutdown_between_attempts(retry, drain):
    retry(60, 30)
    b, m, name = await with_gpu()
    attempts = drop_tunnel(b, m, ALWAYS)
    requests = [asyncio.create_task(m.acquire())]
    await until(lambda: attempts)
    requests += [asyncio.create_task(m.acquire()), asyncio.create_task(m.prewarm())]
    await ticks(20)
    if drain:
        m.begin_drain()
        await assert_rejected(*requests)
        assert m.state == RuntimeState.READY and m.active_session is not None
        assert b.n("stop") == 0
    await within(m.shutdown(final=drain))
    if not drain:
        await assert_rejected(*requests)
    assert (b.server, m.state, m.active_session) == (set(), RuntimeState.STOPPED, None)
    assert (len(attempts), b.n("stop")) == (1, 1)
    assert "tunnel_lost" not in stop_reasons(m)


async def test_stop_that_outlasts_a_shutdown_leaves_the_new_session_alone(retry):
    retry(0)
    b, m, old = await with_gpu(shutdown_timeout_seconds=0.1)
    drop_tunnel(b, m, ALWAYS)
    b.hold("stop")
    request = asyncio.create_task(m.acquire())
    await within(b.reached["stop"].wait())
    await within(m.shutdown())
    await assert_rejected(request)
    late = b.gates.pop("stop")
    lease = await within(m.acquire())
    late.set()
    await ticks(30)
    assert m.state == RuntimeState.READY and m.active_session is not None
    assert b.server == {m.active_session.session_name} == {lease.session_name} != {old}
    assert stop_reasons(m) == ["tunnel_lost"]
    await m.shutdown()


@pytest.mark.parametrize("end", ["cancel", "shutdown", "drain"])
@pytest.mark.parametrize("window, failures", [(0, ALWAYS), (60, 2)], ids=["lost", "reopened"])
async def test_interruption_at_every_tick(retry, window, failures, end):
    retry(window, 0 if window else 5)

    async def begin() -> tuple[Any, ColabRuntimeManager, list, asyncio.Task[Any]]:
        b, m, _ = await with_gpu(shutdown_timeout_seconds=1)
        attempts = drop_tunnel(b, m, failures)
        return b, m, attempts, asyncio.create_task(m.acquire())

    b, m, _, request = await begin()
    length = 0
    while not request.done():
        await asyncio.sleep(0)
        assert_consistent(m, length)
        length += 1
        assert length < 2000
    await m.shutdown()

    for k in range(1, length + 3):
        note = f"k={k} of {length}"
        b, m, attempts, request = await begin()
        await ticks(k)
        if end == "cancel":
            request.cancel()
            for _ in range(40):
                await asyncio.sleep(0)
                assert_consistent(m, note)
            lease = await within(m.acquire())
            assert b.server == {lease.session_name}, note
            assert b.n("stop") == b.n("create") - 1 == (0 if window else 1), note
            assert stop_reasons(m) == ([] if window else ["tunnel_lost"]), note
            await m.shutdown()
            continue

        if end == "drain":
            m.begin_drain()
            for _ in range(10):
                assert_consistent(m, note)
                await asyncio.sleep(0)
        await within(m.shutdown(final=end == "drain"))
        tried = len(attempts)
        await asyncio.wait([request], timeout=1)
        assert request.done(), note
        assert isinstance(request.exception(), ColabDriverError | None), note
        await ticks(20)
        stops = [name for op, name in b.calls if op == "stop"]
        assert (b.server, m.state, m.active_session) == (set(), RuntimeState.STOPPED, None), note
        assert len(stops) == len(set(stops)) and len(attempts) == tried, note
        # A new session that was still starting has no entry.
        sessions = [entry["session_name"] for entry in m.get_status()["history"]]
        assert sessions[0] == stops[0] and len(sessions) == len(set(sessions)), note


# --- HTTP -----------------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
async def test_http_request_survives_a_short_outage(retry, stream):
    retry(5, 0.15)
    async with running([plain_response(200, b"{}")], sse_keepalive_seconds=0.05) as env:
        attempts = drop_tunnel(env.backend, env.manager, 2)
        call = env.call(body={**CHAT_BODY, "stream": stream})
        await call.finish()
        assert (call.status, call.plain) == (200, b"{}")
        assert call.signals >= 3 if stream else call.signals == 0
        assert (len(attempts), env.backend.n("create")) == (3, 1)
        await env.assert_no_leak()


@pytest.mark.parametrize("stream", [False, True])
async def test_http_request_gets_the_error_of_the_new_start(retry, stream):
    retry(0)
    async with running(sse_keepalive_seconds=5) as env:
        drop_tunnel(env.backend, env.manager, ALWAYS)
        env.backend.fail["create"] = ColabDriverError("offline")
        call = env.call(body={**CHAT_BODY, "stream": stream})
        await call.finish()
        assert call.status == 503 and b"offline" in call.body and KEEPALIVE not in call.body
        await env.assert_no_leak()
