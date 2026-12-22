"""Scheduler fake and helpers for the orphaned-session tests.

`OrphanBackend` extends `LedgerBackend`: a search hands out each orphaned
session once, and hands it out again only after a stop of it has failed. Besides the
per operation gates, `hold("<operation>:<session>")` blocks one session only.
"""

from __future__ import annotations

import asyncio
import time

from colab_serve.colab_driver import BootstrapResult, OrphanedSession
from colab_serve.scheduler import ColabRuntimeManager
from tests.spec.shutdown_support import Env, LedgerBackend, settings


class OrphanBackend(LedgerBackend):
    def __init__(self, ticks=2):
        super().__init__(ticks)
        self.orphans = {}     # orphaned sessions not handed out yet
        self.records = {}     # every known record
        self.stop_fail = {}   # name -> number of stops that will fail

    def add_orphan(self, name, tier=None, started_at=None):   # tier=None: not suitable
        boot = None if tier is None else BootstrapResult(
            gpu_name="GPU-" + name, vram_mib=1, ram_mib=1, cuda_major=12, quant=tier.quant,
            parallel_slots=tier.parallel_slots, total_ctx=tier.total_ctx,
            offload_engram_cpu=False, download_sec=0.0, load_sec=0.0)
        self.server.add(name)
        self.known.add(name)
        self.records[name] = self.orphans[name] = OrphanedSession(
            session_name=name, tier=tier, bootstrap=boot,
            started_at=None if tier is None else (started_at or time.time() - 100))

    async def _step(self, op, name):
        await super()._step(op, name)
        gate = self.gates.get(f"{op}:{name}")
        if gate is not None:
            await gate.wait()

    async def bootstrap_server(self, session_name, tier):
        result = await super().bootstrap_server(session_name, tier)
        self.records[session_name] = OrphanedSession(
            session_name=session_name, tier=tier, bootstrap=result, started_at=time.time())
        return result

    async def list_sessions(self):
        await self._step("list", "")
        found, self.orphans = list(self.orphans.values()), {}
        return found

    async def stop_session(self, session_name, tunnel=None):
        if self.stop_fail.get(session_name, 0) > 0:
            self.stop_fail[session_name] -= 1
            await self._step("stop", session_name)
            self.orphans[session_name] = self.records[session_name]
            return            # like the real driver: no error, the session stays open
        await super().stop_session(session_name, tunnel)


class OrphanEnv(Env):
    """`Env` whose pairs use `OrphanBackend` and the `devstral-small` preset."""

    def new(self, **overrides):
        overrides.setdefault("preset", "devstral-small")
        b = OrphanBackend()
        m = ColabRuntimeManager(settings(**overrides), b)
        self.pairs.append((b, m))
        return b, m


def tier(name: str):
    return settings(preset="devstral-small").gpu_tiers[name]


async def start(m: ColabRuntimeManager) -> None:
    result = m.start_background_tasks()
    if asyncio.iscoroutine(result):
        await result


def status_field(m: ColabRuntimeManager, key: str):
    """Read a status value of the active session, wherever the status reports it."""
    status = m.get_status()
    active = status["active_session"] or {}
    return active[key] if key in active else status[key]
