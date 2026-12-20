"""Fakes shared by the shutdown tests: an in-memory Colab and fake `colab` / `ssh` commands."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any

from colab_serve.colab_driver import (
    AuthInfo,
    BootstrapResult,
    QuotaUnavailableError,
    TunnelHandle,
    UsageSnapshot,
)
from colab_serve.config import GPUTierConfig, Settings


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = dict(
        preset="qwen4-35b-a3b",
        burst_coalesce_seconds=0,
        idle_timeout_seconds=60,
        promote_queue_threshold=3,
        drain_timeout_seconds=2,
        quota_cooldown_seconds=60,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


async def ticks(n: int) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


class LedgerBackend:
    """Separates what Colab runs (`server`) from the sessions the CLI can name (`known`).

    A create that is cut short leaves a session in `server` that `stop_session` cannot find,
    which is how the real CLI behaves. A non-empty `server` is a leak.
    """

    def __init__(self, ticks: int = 2) -> None:
        self.ticks = ticks
        self.server: set[str] = set()
        self.known: set[str] = set()
        self.calls: list[tuple[str, str]] = []
        self.cancelled: list[tuple[str, str]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.reached: dict[str, asyncio.Event] = {}
        self.fail: dict[str, Exception] = {}
        self.quota_fail: set[str] = set()
        self.opened: list[TunnelHandle] = []

    def hold(self, op: str) -> None:
        self.gates[op], self.reached[op] = asyncio.Event(), asyncio.Event()

    def n(self, op: str) -> int:
        return sum(1 for call in self.calls if call[0] == op)

    async def _step(self, op: str, name: str) -> None:
        self.calls.append((op, name))
        if op in self.reached:
            self.reached[op].set()
        try:
            if op in self.gates:
                await self.gates[op].wait()
            await ticks(self.ticks)
        except asyncio.CancelledError:
            self.cancelled.append((op, name))
            raise
        if op in self.fail:
            raise self.fail[op]

    async def check_auth(self) -> AuthInfo:
        return AuthInfo(authenticated=True)

    async def get_usage(self) -> UsageSnapshot:
        await self._step("usage", "")
        return UsageSnapshot(balance_cu=100.0)

    async def create_session(self, session_name: str, gpu: str, high_mem: bool) -> None:
        if gpu in self.quota_fail:
            await self._step("create", session_name)
            raise QuotaUnavailableError(gpu)
        self.server.add(session_name)
        await self._step("create", session_name)
        self.known.add(session_name)

    async def bootstrap_server(self, session_name: str, tier: GPUTierConfig) -> BootstrapResult:
        await self._step("bootstrap", session_name)
        return BootstrapResult(
            gpu_name=tier.colab_gpu,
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

    async def open_tunnel(
        self, session_name: str, local_port: int, remote_port: int, force: bool = False
    ) -> TunnelHandle:
        await self._step("reconnect" if force else "tunnel", session_name)
        handle = RecordingTunnel(local_port, remote_port, "http://127.0.0.1:1")
        self.opened.append(handle)
        return handle

    async def stop_session(self, session_name: str, tunnel: TunnelHandle | None = None) -> None:
        known = session_name in self.known
        await self._step("stop", session_name)
        if known:
            self.server.discard(session_name)
        self.calls.append(("stopped", session_name))

    async def list_sessions(self) -> list[str]:
        return []


class RecordingTunnel(TunnelHandle):
    closed = False

    async def close(self) -> None:
        self.closed = True


FAKE_COLAB = """#!{py}
import json, os, sys, time
from pathlib import Path
D = Path({d!r})
a = sys.argv[1:]
cmd = next(x for x in a if x in ("new", "stop", "usage", "upload", "ssh"))
name = a[a.index("-s") + 1] if "-s" in a else ""
def log(event):
    with open(D / "calls.jsonl", "a") as f:
        f.write(json.dumps(dict(event=event, cmd=cmd, pid=os.getpid())) + "\\n")
if cmd == "new":
    (D / "server" / name).touch()
log("start")
while (D / ("hold_" + cmd)).exists():
    time.sleep(0.01)
if cmd == "new":
    (D / "known" / name).touch()
if cmd == "stop":
    if not (D / "known" / name).exists():
        print("[colab] Session not found.", file=sys.stderr)
        sys.exit(1)
    (D / "known" / name).unlink()
    (D / "server" / name).unlink()
if cmd == "ssh":
    print("BOOTSTRAP_OK:{{}}")
if cmd == "usage":
    print("Balance: 100.0")
"""

FAKE_SSH = """#!{py}
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
D = Path({d!r})
port = int(sys.argv[sys.argv.index("-L") + 1].split(":")[1])
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        while not (D / "stream_stop").exists():
            self.wfile.write(b"data: x\\n\\n")
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b"data: [DONE]\\n\\n")
def log():
    with open(D / "calls.jsonl", "a") as f:
        f.write(json.dumps(dict(event="start", cmd="tunnel", pid=os.getpid())) + "\\n")
if (D / "hold_tunnel").exists():
    log()
    while (D / "hold_tunnel").exists():
        time.sleep(0.01)
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
log()
server.serve_forever()
"""


class FakeCommands:
    """Directory holding the fake commands, their recorded calls and the sessions they opened."""

    def __init__(self, root: Path) -> None:
        self.root = root
        for name in ("server", "known", "bin", "cwd"):
            (root / name).mkdir()
        self.colab = root / "colab"
        self.ssh_dir = root / "bin"
        for path, source in ((self.colab, FAKE_COLAB), (self.ssh_dir / "ssh", FAKE_SSH)):
            path.write_text(source.format(py=sys.executable, d=str(root)))
            path.chmod(0o755)

    def hold(self, cmd: str) -> None:
        (self.root / f"hold_{cmd}").touch()

    def let_go(self, cmd: str) -> None:
        (self.root / f"hold_{cmd}").unlink()

    @property
    def leaked(self) -> list[str]:
        return os.listdir(self.root / "server")

    def pids(self, cmd: str | None = None) -> list[int]:
        calls = self.root / "calls.jsonl"
        if not calls.exists():
            return []
        # The last line may still be being written.
        lines = calls.read_text().split("\n")[:-1]
        entries = [json.loads(line) for line in lines]
        return [e["pid"] for e in entries if cmd is None or e["cmd"] == cmd]

    async def started(self, cmd: str) -> int:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if pids := self.pids(cmd):
                return pids[-1]
            await asyncio.sleep(0.01)
        raise AssertionError(f"`{cmd}` did not start")

    def kill_all(self) -> None:
        for pid in set(self.pids()):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
