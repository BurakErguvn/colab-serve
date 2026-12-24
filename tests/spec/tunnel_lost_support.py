"""Helpers for the tests about a dropped tunnel that has to be reopened.

The tunnel of the active session is "lost" by giving it an exited process. The
next request then tries to reopen it; `lose` makes every attempt fail, `flaky`
only the first few.
"""

from __future__ import annotations

import asyncio
import time

from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.shutdown_support import DeadProcess, idle_session

ALWAYS = 10**6  # more failures than any test makes attempts


def retry(monkeypatch, window, delay=5.0):
    """Shorten how long, and how often, a dropped tunnel is tried again."""
    monkeypatch.setattr("colab_serve.scheduler.TUNNEL_RETRY_WINDOW_SECONDS", window)
    monkeypatch.setattr("colab_serve.scheduler.TUNNEL_RETRY_DELAY_SECONDS", delay)


def lose(b, m, exc=None):
    """Drop the tunnel; no attempt to reopen it succeeds."""
    m.active_session.tunnel.process = DeadProcess()
    b.fail["reconnect"] = exc or ColabDriverError("tunnel gone")


def flaky(b, m, n, exc=None):
    """Drop the tunnel; the first `n` attempts fail and `b.times` records when each began."""
    m.active_session.tunnel.process = DeadProcess()
    b.__dict__.pop("open_tunnel", None)  # a second drop replaces the first wrapper
    real, left = b.open_tunnel, [n]
    b.times = []

    async def open_tunnel(*args, force=False, **kwargs):
        if force:
            b.times.append(time.monotonic())
        handle = await real(*args, force=force, **kwargs)
        if force and left[0] > 0:
            left[0] -= 1
            raise exc or ColabDriverError("tunnel gone")
        return handle

    b.open_tunnel = open_tunnel


def time_stops(b):
    """Record in `b.stop_times` when each stop began."""
    real = b.stop_session
    b.stop_times = []

    async def stop_session(*args, **kwargs):
        b.stop_times.append(time.monotonic())
        await real(*args, **kwargs)

    b.stop_session = stop_session


async def with_session(env, **overrides):
    """(backend, manager, name) with one idle session whose tunnel still works."""
    b, m = env.new(**overrides)
    name = (await idle_session(m)).session_name
    return b, m, name


def lost(m) -> int:
    """How many sessions were closed because their tunnel was lost."""
    return [h["stop_reason"] for h in m.get_status()["history"]].count("tunnel_lost")


def consistent(m) -> bool:
    """The state is READY exactly when there is an active session."""
    return (m.state == RuntimeState.READY) == (m.active_session is not None)


async def turns(m, n, ctx=""):
    """Give the event loop `n` turns and check the state after each one."""
    for i in range(n):
        await asyncio.sleep(0)
        assert consistent(m), f"{ctx} turn {i}: {m.state} with {m.active_session!r}"


async def count_turns(m, task, limit) -> int:
    """Turns until `task` is done, at most `limit`; the state is checked after each one."""
    n = 0
    while not task.done() and n < limit:
        await asyncio.sleep(0)
        n += 1
        assert consistent(m), f"turn {n}: {m.state} with {m.active_session!r}"
    return n


async def get_lease(m, timeout: float = 1.0):
    return await asyncio.wait_for(m.acquire(), timeout)


async def release_result(task):
    """Release the lease of a finished request, if it got one."""
    if task.done() and not task.cancelled() and task.exception() is None:
        await asyncio.wait_for(task.result().release(), 1)
