"""Fakes for sessions that outlive a colab-serve process; extends those in shutdown_fakes.py."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from colab_serve.colab_driver import BootstrapResult, OrphanedSession, TunnelHandle
from colab_serve.config import GPUTierConfig
from tests.shutdown_fakes import FakeCommands, LedgerBackend


class OrphanBackend(LedgerBackend):
    """Hands every orphaned session out once, and again only after a stop of it has failed."""

    def __init__(self) -> None:
        super().__init__()
        self.orphans: dict[str, OrphanedSession] = {}  # not handed out yet
        self.known_sessions: dict[str, OrphanedSession] = {}
        self.failing_stops: dict[str, int] = {}

    def add(self, name: str, tier: GPUTierConfig | None = None, started_at: float = 0) -> None:
        """Add an orphaned session; without a tier it does not match the settings."""
        orphan = OrphanedSession(name)
        if tier is not None:
            orphan.tier = tier
            orphan.started_at = started_at or time.time() - 100
            orphan.bootstrap = BootstrapResult(
                gpu_name=f"GPU-{name}",
                vram_mib=1,
                ram_mib=1,
                cuda_major=12,
                quant=tier.quant,
                parallel_slots=tier.parallel_slots,
                total_ctx=tier.total_ctx,
                offload_engram_cpu=False,
                download_sec=0.0,
                load_sec=0.0,
            )
        self.server.add(name)
        self.known.add(name)
        self.orphans[name] = self.known_sessions[name] = orphan

    async def bootstrap_server(self, session_name: str, tier: GPUTierConfig) -> BootstrapResult:
        result = await super().bootstrap_server(session_name, tier)
        self.known_sessions[session_name] = OrphanedSession(
            session_name, tier, result, time.time()
        )
        return result

    async def list_sessions(self) -> list[OrphanedSession]:  # type: ignore[override]
        await self._step("list", "")
        found, self.orphans = list(self.orphans.values()), {}
        return found

    async def stop_session(self, session_name: str, tunnel: TunnelHandle | None = None) -> None:
        if self.failing_stops.get(session_name, 0) > 0:
            self.failing_stops[session_name] -= 1
            await self._step("stop", session_name)
            self.orphans[session_name] = self.known_sessions[session_name]
            return
        await super().stop_session(session_name, tunnel)


# A colab-serve process that dies without any cleanup, or lives until the test kills it.
OWNER = """
import asyncio, json, os, signal, sys
from colab_serve.colab_driver import ColabCLIBackend
from colab_serve.config import Settings
name, stage = sys.argv[2:]
async def main():
    settings = Settings(_env_file=None, **json.loads(sys.argv[1]))
    backend, tier = ColabCLIBackend(settings), settings.gpu_tiers["L4"]
    await backend.create_session(name, tier.colab_gpu, tier.high_mem)
    if stage != "created":
        await backend.bootstrap_server(name, tier)
    if stage == "alive":
        print("ready", flush=True)
        await asyncio.sleep(60)
    os.kill(os.getpid(), signal.SIGKILL)
asyncio.run(main())
"""


class OrphanCommands(FakeCommands):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.state = root / "state"
        self.options: dict[str, Any] = dict(
            preset="devstral-small",
            colab_binary=str(self.colab),
            ssh_identity_path=str(root / "no-key"),
            state_dir=str(self.state),
        )

    def fail(self, cmd: str, message: str) -> None:
        (self.root / f"fail_{cmd}").write_text(message)

    def repair(self, cmd: str) -> None:
        (self.root / f"fail_{cmd}").unlink()

    def run_owner(self, name: str, stage: str = "ready") -> subprocess.Popen[str]:
        """Let another process create the session; it is dead on return unless `alive`."""
        owner = subprocess.Popen(
            [sys.executable, "-c", OWNER, json.dumps(self.options), name, stage],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert owner.stdout is not None
        if stage == "alive":
            assert owner.stdout.readline() == "ready\n"
        else:
            assert owner.wait(20) == -signal.SIGKILL
            owner.stdout.close()
        return owner

    @property
    def records(self) -> list[Path]:
        return sorted(self.state.rglob("*.json"))
