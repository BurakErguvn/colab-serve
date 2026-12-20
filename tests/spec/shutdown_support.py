"""Shared fakes and helpers for the shutdown session-leak tests.

`LedgerBackend` models Colab's two separate records: `server` holds the
sessions that exist on the Colab side, `known` holds the sessions whose name the
CLI has stored. If `create_session` is interrupted the session stays on the
server and `stop_session` cannot find it. A leak is therefore a non-empty
`server` set, not merely a missing `stop_session` call.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter

import pytest

from colab_serve.colab_driver import (
    AuthInfo,
    BootstrapResult,
    ColabDriverError,
    QuotaUnavailableError,
    TunnelHandle,
    UsageSnapshot,
)
from colab_serve.config import Settings
from colab_serve.scheduler import ColabRuntimeManager, RuntimeState


def settings(**o):
    d = dict(preset="qwen4-35b-a3b", burst_coalesce_seconds=0, idle_timeout_seconds=60,
             promote_queue_threshold=3, drain_timeout_seconds=2, quota_cooldown_seconds=60)
    d.update(o)
    return Settings(_env_file=None, **d)


async def ticks(n):
    for _ in range(n):
        await asyncio.sleep(0)


class LedgerBackend:
    def __init__(self, ticks=2):
        self.ticks = ticks
        self.server, self.known = set(), set()
        self.calls = []        # (operation, session name); ("stopped", name) once a stop finishes
        self.cancelled = []    # operations that were cancelled
        self.gates, self.reached, self.fail = {}, {}, {}
        self.quota_fail = set()

    def hold(self, op):        # block the operation until gates[op].set() is called
        self.gates[op], self.reached[op] = asyncio.Event(), asyncio.Event()

    def n(self, op):
        return sum(1 for c in self.calls if c[0] == op)

    async def _step(self, op, name):
        self.calls.append((op, name))
        if op in self.reached:
            self.reached[op].set()
        try:
            if op in self.gates:
                await self.gates[op].wait()
            for _ in range(self.ticks):
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.cancelled.append((op, name))
            raise
        if op in self.fail:
            raise self.fail[op]

    async def check_auth(self):
        return AuthInfo(authenticated=True)

    async def get_usage(self):
        await self._step("usage", "")
        return UsageSnapshot(balance_cu=100.0)

    async def create_session(self, session_name, gpu, high_mem):
        if gpu in self.quota_fail:
            await self._step("create", session_name)
            raise QuotaUnavailableError(gpu)
        self.server.add(session_name)
        await self._step("create", session_name)
        self.known.add(session_name)

    async def bootstrap_server(self, session_name, tier):
        await self._step("bootstrap", session_name)
        return BootstrapResult(
            gpu_name=tier.colab_gpu, vram_mib=1, ram_mib=1, cuda_major=12, quant=tier.quant,
            parallel_slots=tier.parallel_slots, total_ctx=tier.total_ctx,
            offload_engram_cpu=False, download_sec=0.0, load_sec=0.0)

    async def open_tunnel(self, session_name, local_port, remote_port, force=False):
        await self._step("reconnect" if force else "tunnel", session_name)
        return TunnelHandle(local_port=local_port, remote_port=remote_port,
                            base_url="http://127.0.0.1:1")

    async def stop_session(self, session_name, tunnel=None):
        known = session_name in self.known
        await self._step("stop", session_name)
        if known:
            self.server.discard(session_name)
        self.calls.append(("stopped", session_name))

    async def list_sessions(self):
        return []


class DeadProcess:
    """Stand-in for a tunnel process that has already exited with code 1."""

    returncode = 1

    def terminate(self):
        pass

    def kill(self):
        pass

    def send_signal(self, sig):
        pass

    async def wait(self):
        return 1


def open_gates(b: LedgerBackend) -> None:
    for gate in b.gates.values():
        gate.set()


def assert_clean(b: LedgerBackend, m: ColabRuntimeManager, ctx: str = "") -> None:
    """The shutdown left nothing behind and did not interrupt create or stop."""
    where = f" [{ctx}]" if ctx else ""
    assert not b.server, f"sessions leaked on the server: {sorted(b.server)}{where}"
    assert m.state == RuntimeState.STOPPED, f"state is {m.state}{where}"
    assert m.active_session is None, f"active session still set{where}"
    stops = Counter(name for op, name in b.calls if op == "stop")
    twice = {name: count for name, count in stops.items() if count > 1}
    assert not twice, f"sessions stopped more than once: {twice}{where}"
    interrupted = [c for c in b.cancelled if c[0] in ("create", "stop")]
    assert not interrupted, f"create/stop was cancelled: {interrupted}{where}"


def error_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records
            if r.name.split(".")[0] == "colab_serve" and r.levelno >= logging.ERROR]


def error_text(caplog) -> str:
    return "\n".join(r.getMessage() for r in error_records(caplog))


async def settle(tasks, timeout: float = 1.0) -> list:
    """Wait for all tasks and return their results or exceptions."""
    return await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout)


async def expect_driver_error(task, timeout: float = 1.0) -> ColabDriverError:
    with pytest.raises(ColabDriverError) as info:
        await asyncio.wait_for(task, timeout)
    return info.value


async def eventually(condition, timeout: float = 1.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what} did not hold within {timeout}s")
        await asyncio.sleep(0.005)


async def lease_of(m, timeout: float = 2.0):
    """Acquire a lease with a bounded wait (setup helper)."""
    return await asyncio.wait_for(m.acquire(), timeout)


async def idle_session(m, timeout: float = 2.0):
    """Open a session and release the lease, leaving an idle active session."""
    lease = await lease_of(m, timeout)
    await asyncio.wait_for(lease.release(), timeout)
    return lease


def first_session(b: LedgerBackend) -> str:
    return next(name for op, name in b.calls if op == "create")


class Env:
    """Creates backend/manager pairs and cleans up tasks and managers afterwards."""

    def __init__(self):
        self.tasks: list[asyncio.Future] = []
        self.pairs: list[tuple[LedgerBackend, ColabRuntimeManager]] = []

    def new(self, **overrides):
        b = LedgerBackend()
        m = ColabRuntimeManager(settings(**overrides), b)
        self.pairs.append((b, m))
        return b, m

    def spawn(self, coro) -> asyncio.Future:
        task = asyncio.ensure_future(coro)
        self.tasks.append(task)
        return task

    async def close(self) -> None:
        for task in self.tasks:
            task.cancel()
        for b, _ in self.pairs:
            open_gates(b)
        if self.tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self.tasks, return_exceptions=True), 3)
            except (TimeoutError, asyncio.CancelledError):
                pass
        for _, m in self.pairs:
            try:
                await asyncio.wait_for(m.shutdown(final=True), 5)
            except BaseException:  # best effort cleanup only
                pass
