"""ColabRuntimeManager and sessions left behind by a crash: adopt one, stop the others."""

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
from tests.orphan_fakes import OrphanBackend
from tests.shutdown_fakes import make_settings, ticks


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)


TIERS = make_settings(preset="devstral-small").gpu_tiers
L4, A100 = TIERS["L4"], TIERS["A100"]
started_or_not = pytest.mark.parametrize("started", [True, False])


def make(**overrides: Any) -> tuple[OrphanBackend, ColabRuntimeManager]:
    backend = OrphanBackend()
    settings = make_settings(preset="devstral-small", **overrides)
    return backend, ColabRuntimeManager(settings, backend)


async def within(seconds: float, awaitable: Any) -> Any:
    return await asyncio.wait_for(awaitable, seconds)


async def eventually(condition: Callable[[], bool], seconds: float = 2) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.005)


# --- Adopting -------------------------------------------------------------------------------


async def test_adopts_without_a_request_and_stops_when_idle():
    b, m = make(idle_timeout_seconds=0.3)
    b.add("o1", L4)
    m.start_background_tasks()
    await eventually(lambda: m.state == RuntimeState.READY)
    ready = time.monotonic()
    session = m.get_status()["active_session"]
    assert session["session_name"] == "o1"
    assert session["uptime_sec"] >= 99
    await eventually(lambda: m.state == RuntimeState.STOPPED)
    assert time.monotonic() - ready > 0.2  # not counted from the old start of the session
    assert b.server == set()
    assert (b.n("create"), b.n("reconnect")) == (0, 1)
    (entry,) = m.get_status()["history"]
    assert entry["stop_reason"] == "idle_timeout"
    assert entry["duration_sec"] >= 99
    assert entry["cu_before"] is None and entry["cu_delta"] is None
    await m.shutdown()


@pytest.mark.parametrize("kind", ["acquire", "prewarm"])
async def test_first_request_adopts(kind):
    b, m = make()
    b.add("o1", L4)
    await within(1, getattr(m, kind)())
    assert m.active_session is not None and m.active_session.session_name == "o1"
    assert (b.n("list"), b.n("create"), b.n("usage")) == (1, 0, 0)
    await m.shutdown()
    assert b.server == set()


@pytest.mark.parametrize("step", ["list", "reconnect"])
async def test_requests_wait_for_a_running_search_or_adoption(step):
    b, m = make()
    b.add("o1", L4)
    b.hold(step)
    m.start_background_tasks()
    await within(1, b.reached[step].wait())
    if step == "reconnect":
        assert m.state == RuntimeState.STARTING
    requests = [asyncio.create_task(c) for c in (m.acquire(), m.acquire(), m.prewarm())]
    await asyncio.sleep(0.05)
    assert not any(r.done() for r in requests)
    b.gates[step].set()
    first, second, status = await within(1, asyncio.gather(*requests))
    assert {first.session_name, second.session_name} == {"o1"}
    assert status["active_session"]["session_name"] == "o1"
    assert (b.n("list"), b.n("reconnect"), b.n("create")) == (1, 1, 0)
    await m.shutdown()


async def test_prewarm_replaces_an_adopted_gpu_that_is_too_small():
    b, m = make()
    b.add("o1", L4)
    status = await within(1, m.prewarm(agents=4, context=32768))
    assert status["active_session"]["tier"] == "A100"
    assert b.calls.count(("stop", "o1")) == 1
    assert b.n("create") == len(b.server) == 1
    await m.shutdown()


async def test_prewarm_keeps_an_adopted_gpu_that_is_large_enough():
    b, m = make()
    b.add("o1", A100)
    status = await within(1, m.prewarm(agents=4, context=32768))
    assert status["active_session"]["session_name"] == "o1"
    assert b.n("create") == 0
    await m.shutdown()


async def test_adopts_the_newest_and_stops_the_others_in_the_background():
    b, m = make()
    b.add("o1", L4, 1000)
    b.add("o2", L4, 2000)
    b.add("o3")
    b.add("o4", L4, 1500)
    b.hold("stop")
    lease = await within(1, m.acquire())
    assert lease.session_name == "o2"
    b.gates["stop"].set()
    await eventually(lambda: b.server == {"o2"})
    assert b.n("create") == 0
    await m.shutdown()


@started_or_not
async def test_failed_adoption_falls_back_to_a_new_session(started):
    b, m = make()
    b.add("o1", L4, 1000)
    b.add("o2", L4, 2000)
    b.fail["reconnect"] = ColabDriverError("x")
    b.hold("reconnect")
    if started:
        m.start_background_tasks()
        await within(1, b.reached["reconnect"].wait())
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["reconnect"].wait())
    await asyncio.sleep(0.02)
    b.gates["reconnect"].set()
    lease = await within(1, request)
    assert b.server == {lease.session_name}
    assert (b.n("reconnect"), b.n("stop"), b.n("create")) == (1, 2, 1)
    await m.shutdown()


async def test_failed_adoption_without_a_request_ends_stopped():
    b, m = make()
    b.add("o1", L4)
    b.fail["reconnect"] = OSError("x")
    m.start_background_tasks()
    await eventually(lambda: b.server == set())
    await eventually(lambda: m.state == RuntimeState.STOPPED)
    assert m.get_status()["history"] == []
    await m.shutdown()


# --- Stopping -------------------------------------------------------------------------------


async def test_mismatching_session_is_only_stopped():
    b, m = make()
    b.add("o1")
    b.hold("stop")
    m.start_background_tasks()
    await within(1, b.reached["stop"].wait())
    assert m.state == RuntimeState.STOPPED
    b.gates["stop"].set()
    await eventually(lambda: b.server == set())
    assert (b.n("stop"), b.n("reconnect"), b.n("create")) == (1, 0, 0)
    assert m.get_status()["history"] == []
    await m.shutdown()


@started_or_not
async def test_new_session_waits_for_the_stop_of_an_orphan(started):
    b, m = make()
    b.add("o1")
    b.hold("stop")
    if started:
        m.start_background_tasks()
        await within(1, b.reached["stop"].wait())
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["stop"].wait())
    await asyncio.sleep(0.05)
    assert b.n("create") == 0
    b.gates["stop"].set()
    lease = await within(1, request)
    assert b.server == {lease.session_name}
    assert b.n("stop") == 1
    await m.shutdown()


@started_or_not
async def test_new_session_waits_for_the_stops_after_a_failed_adoption(started):
    b, m = make()
    b.add("o1", L4)
    b.add("o2")
    b.fail["reconnect"] = ColabDriverError("x")
    b.hold("stop")
    if started:
        m.start_background_tasks()
    request = asyncio.create_task(m.acquire())
    await eventually(lambda: b.n("stop") == 2)
    await asyncio.sleep(0.05)
    assert b.n("create") == 0
    b.gates["stop"].set()
    lease = await within(1, request)
    assert b.server == {lease.session_name}
    assert (b.n("reconnect"), b.n("stop"), b.n("create")) == (1, 2, 1)
    await m.shutdown()


@pytest.mark.parametrize("tier", [None, A100])
async def test_promotion_looks_for_orphans_before_it_creates(tier):
    b, m = make()
    lease = await within(1, m.acquire())
    assert lease.tier_name == "L4"
    request = asyncio.create_task(m.prewarm(agents=4, context=32768))
    await eventually(lambda: m.state == RuntimeState.PROMOTING)
    b.add("o1", tier)
    await lease.release()
    status = await within(1, request)
    assert status["active_session"]["tier"] == "A100"
    assert b.server == {status["active_session"]["session_name"]}
    if tier is None:
        assert b.n("create") == 2
        creates = [i for i, call in enumerate(b.calls) if call[0] == "create"]
        assert b.calls.index(("stopped", "o1")) < creates[1]
    else:
        assert b.server == {"o1"}
        assert b.n("create") == 1
    await m.shutdown()


async def test_failed_stop_of_an_orphan_is_repeated_but_blocks_nothing():
    b, m = make(orphan_check_seconds=0.05, idle_timeout_seconds=0.3)
    b.add("o1")
    b.failing_stops["o1"] = 1
    lease = await within(1, m.acquire())
    assert b.n("create") == 1
    await lease.release()
    m.start_background_tasks()
    await eventually(lambda: b.server == set())
    assert b.calls.count(("stop", "o1")) == 2
    await m.shutdown()


async def test_session_that_would_not_stop_is_never_adopted():
    b, m = make(orphan_check_seconds=0.03, idle_timeout_seconds=0.1)
    lease = await within(1, m.acquire())
    b.failing_stops[lease.session_name] = 2
    await lease.release()
    m.start_background_tasks()
    await eventually(lambda: b.server == set())
    assert b.calls.count(("stop", lease.session_name)) == 3
    assert b.n("reconnect") == 0
    await m.shutdown()

    lease = await within(1, m.acquire())
    b.failing_stops[lease.session_name] = 1
    await m.shutdown()
    second = await within(1, m.acquire())
    assert b.server == {second.session_name}
    assert second.session_name != lease.session_name
    assert b.n("reconnect") == 0
    await m.shutdown()


async def test_session_found_again_while_its_failed_stop_ends_stays_owned():
    class Backend(OrphanBackend):
        async def stop_session(self, session_name: str, tunnel: Any = None) -> None:
            if self.n("stop") == 0:
                self._stopping = asyncio.current_task()
                self.calls.append(("stop", session_name))
                self.orphans[session_name] = self.known_sessions[session_name]
                m._begin_search()
                while m._owned[session_name].stop_task is self._stopping:
                    await asyncio.sleep(0)  # until the search has found the session again
                return
            await super().stop_session(session_name, tunnel)

    b = Backend()
    m = ColabRuntimeManager(make_settings(preset="devstral-small"), b)
    b.add("o1")
    b.hold("stop")
    m._begin_search()
    await within(1, b.reached["stop"].wait())
    await ticks(10)
    assert "o1" in m._owned
    stopping = asyncio.create_task(m.shutdown())
    await asyncio.sleep(0.05)
    assert not stopping.done()
    b.gates["stop"].set()
    await within(1, stopping)
    assert b.server == set()


async def test_lost_session_that_would_not_stop_is_stopped_later():
    b, m = make(orphan_check_seconds=0.03)
    lease = await within(1, m.acquire())
    name = lease.session_name
    await lease.release()
    assert m.active_session is not None
    m.active_session.tunnel.process = SimpleNamespace(returncode=1)  # type: ignore[assignment]
    b.fail["reconnect"] = ColabDriverError("x")
    b.failing_stops[name] = 1
    m.start_background_tasks()
    request = asyncio.create_task(m.acquire())
    await eventually(lambda: name not in b.server)
    assert b.calls.count(("stop", name)) == 2
    await m.shutdown()
    await asyncio.wait([request], timeout=1)
    request.exception()


# --- When to search -------------------------------------------------------------------------


async def test_no_search_next_to_an_active_session():
    b, m = make(orphan_check_seconds=0.02, idle_timeout_seconds=0.1)
    lease = await within(1, m.acquire())
    b.add("o1")
    searches = b.n("list")
    m.start_background_tasks()
    await asyncio.sleep(0.2)
    assert b.n("list") == searches
    assert b.server == {"o1", lease.session_name}
    await lease.release()
    await eventually(lambda: b.server == set())
    assert b.n("create") == 1
    await m.shutdown()


async def test_no_background_search_while_a_late_create_is_running():
    b, m = make(orphan_check_seconds=0.02, shutdown_timeout_seconds=0.1)
    b.hold("create")
    request = asyncio.create_task(m.acquire())
    await within(1, b.reached["create"].wait())
    await m.shutdown()
    with pytest.raises(ColabDriverError):
        await request
    searches = b.n("list")
    m.start_background_tasks()
    await asyncio.sleep(0.1)
    assert b.n("list") == searches
    b.gates["create"].set()
    await eventually(lambda: b.n("list") > searches)
    assert b.server == set()
    await m.shutdown()


async def test_interval_zero_searches_only_at_the_start():
    b, m = make(orphan_check_seconds=0)
    m.start_background_tasks()
    await eventually(lambda: b.n("list") == 1)
    m.start_background_tasks()
    await asyncio.sleep(0.05)
    assert b.n("list") == 1
    await m.shutdown()


async def test_second_start_does_not_add_a_second_loop():
    b, m = make(orphan_check_seconds=0.1)
    m.start_background_tasks()
    m.start_background_tasks()
    await asyncio.sleep(0.05)
    assert b.n("list") == 1
    await m.shutdown()


@pytest.mark.parametrize("error", [ColabDriverError("no net"), OSError("no net")])
async def test_failing_search_warns_once_and_blocks_nothing(error, caplog):
    b, m = make(orphan_check_seconds=0.02)
    b.fail["list"] = error
    m.start_background_tasks()
    await eventually(lambda: b.n("list") >= 4)
    warnings = [
        r for r in caplog.records if r.levelno >= logging.WARNING and "no net" in r.getMessage()
    ]
    assert len(warnings) == 1
    b.add("o1")
    del b.fail["list"]
    await eventually(lambda: b.server == set())
    b.fail["list"] = error
    lease = await within(1, m.acquire())
    assert b.server == {lease.session_name}
    await m.shutdown()


# --- Shutdown -------------------------------------------------------------------------------


async def test_after_a_shutdown_only_a_request_adopts():
    b, m = make()
    await m.shutdown()
    b.add("o1", L4)
    m.start_background_tasks()
    await eventually(lambda: b.server == set())
    assert b.n("reconnect") == 0
    await m.shutdown()
    b.add("o2", L4)
    assert (await within(1, m.acquire())).session_name == "o2"
    await m.shutdown()


@pytest.mark.parametrize("drain", [True, False])
async def test_shutdown_stops_the_session_that_is_being_adopted(drain):
    b, m = make()
    b.add("o1", L4)
    b.hold("reconnect")
    m.start_background_tasks()
    await within(1, b.reached["reconnect"].wait())
    request = asyncio.create_task(m.acquire())
    await ticks(5)
    if drain:
        m.begin_drain()
        await eventually(lambda: b.server == set())
    await within(1, m.shutdown(final=drain))
    with pytest.raises(ColabDriverError):
        await within(1, request)
    assert b.server == set()
    assert (b.n("stop"), b.n("create")) == (1, 0)
    assert m.state == RuntimeState.STOPPED


async def test_shutdown_aborts_the_search_and_waits_for_a_running_stop():
    b, m = make()
    b.add("o1")
    b.hold("list")
    m.start_background_tasks()
    await within(1, b.reached["list"].wait())
    await within(1, m.shutdown())
    b.gates["list"].set()
    await ticks(30)
    assert (b.n("stop"), b.n("create"), b.n("reconnect")) == (0, 0, 0)

    b.hold("stop")
    m.start_background_tasks()
    await within(1, b.reached["stop"].wait())
    stopping = asyncio.create_task(m.shutdown())
    await asyncio.sleep(0.05)
    assert not stopping.done()
    b.gates["stop"].set()
    await within(1, stopping)
    assert b.server == set()
    assert b.n("stop") == 1


async def test_request_after_a_shutdown_does_not_share_the_aborted_search():
    class SlowToAbort(OrphanBackend):
        async def list_sessions(self):
            try:
                return await super().list_sessions()
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)  # the real driver waits for the killed command
                raise

    b = SlowToAbort()
    m = ColabRuntimeManager(make_settings(preset="devstral-small"), b)
    b.add("o1", L4)
    b.hold("list")
    m.start_background_tasks()
    await within(1, b.reached["list"].wait())
    await m.shutdown()
    b.gates["list"].set()
    assert (await within(1, m.acquire())).session_name == "o1"
    assert b.n("create") == 0
    await m.shutdown()


@started_or_not
@pytest.mark.parametrize("tier", [L4, None])
@pytest.mark.parametrize("final", [True, False])
async def test_shutdown_at_every_tick(started, tier, final):
    def begin() -> tuple[OrphanBackend, ColabRuntimeManager, asyncio.Task[Any]]:
        b, m = make()
        b.add("o1", tier)
        if started:
            m.start_background_tasks()
        return b, m, asyncio.create_task(m.acquire())

    b, m, request = begin()
    total = 0
    while not request.done():
        await asyncio.sleep(0)
        total += 1
        assert total < 2000
    assert m.state == RuntimeState.READY
    await m.shutdown()

    for k in range(1, total + 10):
        b, m, request = begin()
        await ticks(k)
        await within(1, m.shutdown(final=final))
        assert b.server == set(b.orphans), k  # only a session that was never handed out
        await within(1, asyncio.wait([request]))
        await ticks(20)
        assert b.server == set(b.orphans), k
        assert m.state == RuntimeState.STOPPED, k
        assert m._owned == {}, k
        assert b.calls.count(("stop", "o1")) <= 1, k
        assert not [c for c in b.cancelled if c[0] in ("create", "stop")], k
