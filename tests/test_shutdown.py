"""Shutdown of ColabRuntimeManager: no session may outlive it, whichever step it interrupts."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import ColabRuntimeManager, RuntimeState
from colab_serve.server import create_app
from tests.shutdown_fakes import LedgerBackend, make_settings, ticks


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)


def make(**overrides: Any) -> tuple[LedgerBackend, ColabRuntimeManager]:
    backend = LedgerBackend()
    return backend, ColabRuntimeManager(make_settings(**overrides), backend)


def assert_clean(b: LedgerBackend, m: ColabRuntimeManager, note: object = "") -> None:
    stops = [name for op, name in b.calls if op == "stop"]
    assert b.server == set(), note
    assert m.state == RuntimeState.STOPPED, note
    assert m.active_session is None, note
    assert len(stops) == len(set(stops)), note
    assert not [c for c in b.cancelled if c[0] in ("create", "stop")], note


async def within(seconds: float, awaitable: Any) -> Any:
    return await asyncio.wait_for(awaitable, seconds)


async def assert_rejected(task: Any, seconds: float = 1) -> None:
    with pytest.raises(ColabDriverError):
        await within(seconds, task)


def errors(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("colab_serve") and r.levelno >= logging.ERROR
    )


def drop_tunnel(m: ColabRuntimeManager) -> None:
    assert m.active_session is not None
    m.active_session.tunnel.process = SimpleNamespace(returncode=1)  # type: ignore[assignment]


request_kinds = pytest.mark.parametrize("kind", ["acquire", "prewarm"])


# --- Starts that a shutdown interrupts ------------------------------------------------------


@request_kinds
async def test_shutdown_waits_for_running_create(kind):
    b, m = make()
    b.hold("create")
    request = asyncio.create_task(getattr(m, kind)())
    await within(1, b.reached["create"].wait())
    stopping = asyncio.create_task(m.shutdown())
    await asyncio.sleep(0.02)
    assert not stopping.done()
    assert b.n("stop") == 0
    b.gates["create"].set()
    await within(1, stopping)
    assert_clean(b, m)
    assert b.n("stop") == 1
    await assert_rejected(request)


@request_kinds
@pytest.mark.parametrize("step", ["bootstrap", "tunnel"])
async def test_shutdown_abandons_bootstrap_and_tunnel(kind, step):
    b, m = make()
    b.hold(step)
    request = asyncio.create_task(getattr(m, kind)())
    await within(1, b.reached[step].wait())
    await within(1, m.shutdown())
    assert_clean(b, m)
    assert b.n("stop") == 1
    await assert_rejected(request)


async def test_shutdown_does_not_try_the_next_tier():
    b, m = make()
    b.quota_fail = {"A100"}
    b.hold("create")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["create"].wait())
    stopping = asyncio.create_task(m.shutdown())
    await ticks(5)
    b.gates["create"].set()
    await within(1, stopping)
    await assert_rejected(request)
    await ticks(30)
    assert b.n("create") == 1
    assert b.n("stop") == 0


async def test_shutdown_before_create_never_creates():
    b, m = make()
    b.hold("usage")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["usage"].wait())
    await within(1, m.shutdown())
    b.gates["usage"].set()
    await ticks(30)
    assert b.n("create") == 0
    await assert_rejected(request)


# --- Shutdown at every event loop tick ------------------------------------------------------


async def _two_requests() -> tuple[LedgerBackend, ColabRuntimeManager, list[asyncio.Task]]:
    b, m = make()
    return b, m, [asyncio.create_task(m.acquire()) for _ in range(2)]


async def _failing_bootstrap():
    b, m = make()
    b.fail["bootstrap"] = ColabDriverError("x")
    return b, m, [asyncio.create_task(m.acquire())]


async def _cold_prewarm():
    b, m = make()
    return b, m, [asyncio.create_task(m.prewarm())]


async def _prewarm_replaces_idle_session():
    b, m = make(preset="devstral-small")
    await (await m.acquire()).release()
    return b, m, [asyncio.create_task(m.prewarm(agents=4, context=32768))]


async def _prewarm_promotes_leased_session():
    b, m = make(preset="devstral-small")
    lease = await m.acquire()
    request = asyncio.create_task(m.prewarm(agents=4, context=32768))
    while m.state != RuntimeState.PROMOTING:
        await asyncio.sleep(0)
    await lease.release()
    return b, m, [request]


@pytest.mark.parametrize("end", ["shutdown", "final", "drain"])
@pytest.mark.parametrize("cancel", [False, True], ids=["", "cancelled"])
@pytest.mark.parametrize(
    "scenario",
    [
        _two_requests,
        _failing_bootstrap,
        _cold_prewarm,
        _prewarm_replaces_idle_session,
        _prewarm_promotes_leased_session,
    ],
)
async def test_shutdown_at_every_tick(scenario: Callable[[], Any], cancel: bool, end: str):
    b, m, requests = await within(2, scenario())
    length = 0
    while not all(t.done() for t in requests):
        await asyncio.sleep(0)
        length += 1
        assert length < 2000
    await asyncio.gather(*requests, return_exceptions=True)
    if scenario is not _failing_bootstrap:
        assert m.state == RuntimeState.READY
    await m.shutdown()

    for k in range(1, length + 11):
        note = f"k={k} of {length}"
        b, m, requests = await within(2, scenario())
        created_before = b.n("create")
        await ticks(k)
        if cancel:
            for request in requests:
                request.cancel()
        created = b.n("create")
        if end == "drain":
            m.begin_drain()
            await ticks(k % 7)
        await within(2, m.shutdown(final=end != "shutdown"))
        assert_clean(b, m, note)
        _, pending = await asyncio.wait(requests, timeout=1)
        assert not pending, note
        await ticks(5)
        assert_clean(b, m, note)
        assert b.n("create") == created, note  # nothing is created once the shutdown begins
        assert created - created_before <= 1, note
        assert not m._owned and not m._unrecorded, note
        await asyncio.gather(*requests, return_exceptions=True)


async def test_cancelled_shutdown_still_finishes():
    for k in range(1, 41):
        b, m = make()
        b.hold("bootstrap")
        request = asyncio.create_task(m.acquire())
        await within(1, b.reached["bootstrap"].wait())
        first = asyncio.create_task(m.shutdown())
        await ticks(k)
        first.cancel()
        await within(1, m.shutdown())
        assert_clean(b, m, k)
        assert b.n("stop") == 1, k
        await assert_rejected(request)


async def test_cancelled_shutdown_finishes_without_a_second_call():
    b, m = make()
    await (await m.acquire()).release()
    b.hold("stop")
    first = asyncio.create_task(m.shutdown(reason="r"))
    await within(1, b.reached["stop"].wait())
    first.cancel()
    b.gates["stop"].set()
    while m.state != RuntimeState.STOPPED:
        await asyncio.sleep(0)
    assert_clean(b, m)
    assert [h["stop_reason"] for h in m.get_status()["history"]] == ["r"]


async def test_shutdown_waits_for_idle_stop():
    b, m = make(idle_timeout_seconds=0.1)
    await (await m.acquire()).release()
    b.hold("stop")
    m.start_background_tasks()
    await within(2, b.reached["stop"].wait())
    stopping = asyncio.create_task(m.shutdown())
    await asyncio.sleep(0.05)
    assert not stopping.done()
    b.gates["stop"].set()
    await within(1, stopping)
    assert_clean(b, m)
    assert b.n("stop") == 1
    assert [h["stop_reason"] for h in m.get_status()["history"]] == ["idle_timeout"]


# --- Failures and requests ------------------------------------------------------------------


async def test_stop_failure_does_not_break_shutdown(caplog):
    b, m = make()
    lease = await m.acquire()
    await lease.release()
    b.fail["stop"] = OSError("boom")
    await within(1, m.shutdown())
    assert m.state == RuntimeState.STOPPED
    assert lease.session_name in errors(caplog)
    b.fail.clear()
    await (await within(1, m.acquire())).release()
    assert b.n("create") == 2
    await m.shutdown()


async def test_stop_failure_does_not_hide_the_start_failure():
    b, m = make()
    b.fail = {"stop": OSError("boom"), "bootstrap": ColabDriverError("first")}
    with pytest.raises(ColabDriverError, match="^first$"):
        await within(1, m.acquire())
    assert m.state == RuntimeState.STOPPED


async def test_idle_stop_recovers_when_colab_is_unusable():
    b, m = make(idle_timeout_seconds=0.1)
    await (await m.acquire()).release()
    b.fail = {"stop": OSError("boom"), "usage": OSError("boom")}
    m.start_background_tasks()
    while b.n("stop") == 0 or m.state != RuntimeState.STOPPED:
        await asyncio.sleep(0.01)
    b.fail.clear()
    await (await within(1, m.acquire())).release()
    await m.shutdown()


async def test_prewarm_survives_a_cancelled_request():
    b, m = make()
    b.hold("bootstrap")
    request = asyncio.create_task(m.prewarm())
    await within(1, b.reached["bootstrap"].wait())
    request.cancel()
    b.gates["bootstrap"].set()
    for _ in range(100):
        if m.state == RuntimeState.READY:
            break
        await asyncio.sleep(0.01)
    assert m.state == RuntimeState.READY
    assert b.n("create") == 1
    await m.shutdown()
    assert_clean(b, m)


async def test_prewarm_accepts_a_smaller_tier():
    b, m = make(preset="devstral-small")
    b.quota_fail = {"A100"}
    status = await within(1, m.prewarm(agents=4, context=32768))
    assert status["state"] == "ready"
    assert status["active_session"]["tier"] == "L4"
    assert b.n("create") == 2
    assert b.n("stop") == 0
    await m.shutdown()


async def test_requests_during_shutdown_are_rejected_and_later_ones_served():
    b, m = make()
    await (await m.acquire()).release()
    b.hold("stop")
    stopping = asyncio.create_task(m.shutdown())
    await within(1, b.reached["stop"].wait())
    requests = [asyncio.create_task(m.acquire()), asyncio.create_task(m.prewarm())]
    await ticks(5)
    b.gates["stop"].set()
    for request in requests:
        await assert_rejected(request)
    await within(1, stopping)
    assert b.n("create") == 1
    await (await within(1, m.acquire())).release()
    assert b.n("create") == 2
    await m.shutdown()


# --- Budget ---------------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["create", "stop"])
async def test_budget_leaves_remaining_work_running(step, caplog):
    b, m = make(shutdown_timeout_seconds=0.3)
    if step == "stop":
        await (await m.acquire()).release()
    b.hold(step)
    request = asyncio.create_task(m.acquire()) if step == "create" else None
    if request is not None:
        await within(1, b.reached[step].wait())
    began = time.monotonic()
    await within(2, m.shutdown())
    assert 0.25 <= time.monotonic() - began <= 0.8
    assert m.state == RuntimeState.STOPPED
    (name,) = b.server
    assert name in errors(caplog)
    if step == "stop":
        assert len(m.get_status()["history"]) == 1
    b.gates[step].set()
    await ticks(30)
    assert_clean(b, m)
    if request is not None:
        await assert_rejected(request)


async def test_late_create_is_stopped_next_to_a_new_session():
    b, m = make(shutdown_timeout_seconds=0.05)
    b.hold("create")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["create"].wait())
    late_gate = b.gates["create"]
    await within(1, m.shutdown())
    await assert_rejected(request)
    del b.gates["create"]
    lease = await within(1, m.acquire())
    late_gate.set()
    await ticks(30)
    assert b.server == {lease.session_name}
    await lease.release()
    await m.shutdown()
    assert_clean(b, m)


async def test_reconnecting_request_does_not_delay_shutdown():
    b, m = make(shutdown_timeout_seconds=0.3)
    await (await m.acquire()).release()
    drop_tunnel(m)
    b.hold("reconnect")
    reconnecting = asyncio.create_task(m.acquire())
    await within(1, b.reached["reconnect"].wait())
    waiting = [asyncio.create_task(m.acquire()), asyncio.create_task(m.prewarm())]
    await ticks(5)
    await within(0.8, m.shutdown())
    assert b.server == set()
    # Requests that only wait for the lock do not have to wait for the reconnect.
    await ticks(5)
    assert all(t.done() for t in waiting)
    for request in waiting:
        await assert_rejected(request)
    assert not reconnecting.done()
    b.gates["reconnect"].set()
    await assert_rejected(reconnecting)
    assert_clean(b, m)
    assert b.opened[-1].closed


async def test_request_stopping_a_lost_session_is_released_by_shutdown():
    b, m = make(shutdown_timeout_seconds=1)
    await (await m.acquire()).release()
    drop_tunnel(m)
    b.fail["reconnect"] = ColabDriverError("gone")
    b.hold("stop")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["stop"].wait())
    stopping = asyncio.create_task(m.shutdown())
    await assert_rejected(request)
    assert not stopping.done()
    b.gates["stop"].set()
    await within(1, stopping)
    assert_clean(b, m)
    assert [h["stop_reason"] for h in m.get_status()["history"]] == ["tunnel_lost"]


async def test_final_shutdown_cancels_remaining_work():
    b, m = make(shutdown_timeout_seconds=0.2)
    b.hold("create")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["create"].wait())
    await within(1.5, m.shutdown(final=True))
    (name,) = b.server
    assert ("create", name) in b.cancelled
    await assert_rejected(request)
    await assert_rejected(m.acquire())
    await assert_rejected(m.prewarm())
    assert b.n("create") == 1


@pytest.mark.parametrize("failure", ["slow", "error"])
async def test_usage_is_measured_last_and_bounded(failure):
    b, m = make(shutdown_timeout_seconds=5, shutdown_usage_timeout_seconds=0.1)
    await (await m.acquire()).release()
    b.calls.clear()
    if failure == "slow":
        b.hold("usage")
    else:
        b.fail["usage"] = ColabDriverError("u")
    await within(1, m.shutdown(reason="r"))
    operations = [op for op, _ in b.calls]
    assert operations.index("usage") > operations.index("stopped")
    last = m.get_status()["history"][-1]
    assert last["stop_reason"] == "r"
    assert last["cu_before"] == 100.0
    assert last["cu_after"] is None
    assert last["cu_delta"] is None


async def test_zero_usage_timeout_skips_the_measurement():
    b, m = make(shutdown_usage_timeout_seconds=0)
    await (await m.acquire()).release()
    b.calls.clear()
    await within(1, m.shutdown())
    assert b.n("usage") == 0
    assert len(m.get_status()["history"]) == 1


# --- begin_drain ----------------------------------------------------------------------------


@request_kinds
async def test_drain_releases_requests_and_stops_the_start(kind):
    b, m = make()
    b.hold("create")
    request = asyncio.create_task(getattr(m, kind)())
    await within(1, b.reached["create"].wait())
    m.begin_drain()
    m.begin_drain()
    await assert_rejected(request)
    await assert_rejected(m.acquire())
    await assert_rejected(m.prewarm())
    b.gates["create"].set()
    await ticks(30)
    assert b.server == set()
    assert b.n("stop") == 1
    await within(1, m.shutdown(final=True))
    assert_clean(b, m)
    assert b.n("create") == 1


async def test_drain_keeps_the_leased_session():
    b, m = make()
    lease = await m.acquire()
    m.begin_drain()
    await asyncio.sleep(0.05)
    assert b.n("stop") == 0
    assert m.active_session is not None
    await lease.release()
    await within(1, m.shutdown(final=True))
    assert_clean(b, m)
    assert b.n("stop") == 1


async def test_drain_aborts_a_waiting_promotion():
    b, m = make(preset="devstral-small")
    lease = await m.acquire()
    request = asyncio.create_task(m.prewarm(agents=4, context=32768))
    while m.state != RuntimeState.PROMOTING:
        await asyncio.sleep(0)
    m.begin_drain()
    await lease.release()
    await asyncio.sleep(0.05)
    assert b.n("create") == 1
    await assert_rejected(request)
    await within(1, m.shutdown(final=True))
    assert_clean(b, m)


async def test_drain_and_shutdown_share_one_deadline():
    b, m = make(shutdown_timeout_seconds=1.0)
    b.hold("create")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["create"].wait())
    began = time.monotonic()
    m.begin_drain()
    await asyncio.sleep(0.6)
    await within(2, m.shutdown(final=True))
    assert 0.9 <= time.monotonic() - began <= 1.4
    await assert_rejected(request)


# --- Server ---------------------------------------------------------------------------------


async def test_lifespan_stops_the_session_when_the_http_client_fails_to_close():
    b = LedgerBackend()
    app = create_app(make_settings(), b)

    async def broken_close() -> None:
        raise RuntimeError("close")

    with pytest.raises(RuntimeError, match="close"):
        async with app.router.lifespan_context(app):
            await app.state.manager.prewarm()
            app.state.http_client.aclose = broken_close
    assert b.server == set()
    assert b.n("stop") == 1
