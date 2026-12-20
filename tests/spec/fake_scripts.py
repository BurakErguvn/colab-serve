"""Fake `colab` and `ssh` executables plus process helpers for shutdown tests.

This module deliberately does not import `colab_serve`, so the scripts and
helpers can be exercised on their own.

Both scripts share one working directory:

* `server/<name>`: sessions that exist on the (fake) Colab server.
* `known/<name>`: sessions whose name the CLI has stored locally.
* `hold_<command>`: while present, that command blocks.
* `calls.jsonl`: one JSON line per start/end event, including the pid.
* `stream_stop`: ends the streaming reply of the fake model server.

A session leaks when `server/` is not empty after shutdown.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import stat
import sys
import time
from pathlib import Path

# The templates are raw strings on purpose: they contain "\n" escapes that must
# reach the generated script unchanged.

COLAB_TEMPLATE = r'''#!{py}
import json, os, sys, time
from pathlib import Path
D = Path({d!r})
a = sys.argv[1:]
cmd = next(x for x in a if x in ("new", "stop", "usage", "upload", "ssh", "sessions", "whoami"))
name = a[a.index("-s") + 1] if "-s" in a else ""
def log(event):
    with open(D / "calls.jsonl", "a") as f:
        f.write(json.dumps(dict(event=event, cmd=cmd, pid=os.getpid(), argv=a)) + "\n")
if cmd == "new":
    (D / "server" / name).touch()
log("start")
while (D / ("hold_" + cmd)).exists():
    time.sleep(0.01)
if cmd == "new":
    (D / "known" / name).touch()
    print("[colab] Session READY.")
if cmd == "stop":
    if not (D / "known" / name).exists():
        print("[colab] Session not found.", file=sys.stderr)
        log("end")
        sys.exit(1)
    (D / "known" / name).unlink()
    (D / "server" / name).unlink()
if cmd == "ssh":
    print("BOOTSTRAP_OK:{{}}")
if cmd == "usage":
    print("Balance: 100.0")
log("end")
'''

SSH_TEMPLATE = r'''#!{py}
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
            self.wfile.write(b"data: x\n\n")
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b"data: [DONE]\n\n")
def log(event):
    with open(D / "calls.jsonl", "a") as f:
        f.write(json.dumps(dict(event=event, cmd="tunnel", pid=os.getpid(), argv=sys.argv[1:])) + "\n")
if (D / "hold_tunnel").exists():
    log("start")
    while (D / "hold_tunnel").exists():
        time.sleep(0.01)
server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
log("start")
server.serve_forever()
'''

SHIM_TEMPLATE = "#!/bin/sh\necho \"unexpected external command: $0\" >&2\nexit 127\n"


def _write_executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP
               | stat.S_IROTH | stat.S_IXOTH)
    path.chmod(0o755)
    return path


def render_colab(workdir: Path) -> Path:
    """Create the shared work directory and the fake `colab` script inside it."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "server").mkdir(exist_ok=True)
    (workdir / "known").mkdir(exist_ok=True)
    return _write_executable(
        workdir / "colab", COLAB_TEMPLATE.format(py=sys.executable, d=str(workdir)))


def render_ssh(workdir: Path, bindir: Path) -> Path:
    """Create the fake `ssh` script in `bindir` (to be put at the front of PATH)."""
    return _write_executable(
        bindir / "ssh", SSH_TEMPLATE.format(py=sys.executable, d=str(workdir)))


def render_shims(bindir: Path, names: tuple[str, ...]) -> None:
    """Create executables that only fail, so no real tool is ever reached."""
    for name in names:
        _write_executable(bindir / name, SHIM_TEMPLATE)


def hold(workdir: Path, cmd: str) -> None:
    (workdir / f"hold_{cmd}").touch()


def release(workdir: Path, cmd: str) -> None:
    (workdir / f"hold_{cmd}").unlink(missing_ok=True)


def leftover_sessions(workdir: Path) -> list[str]:
    return sorted(p.name for p in (workdir / "server").iterdir())


def read_calls(workdir: Path) -> list[dict]:
    path = workdir / "calls.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line that is still being written
    return records


def logged_pids(workdir: Path) -> set[int]:
    return {r["pid"] for r in read_calls(workdir)}


def has_end_record(workdir: Path, pid: int) -> bool:
    return any(r["pid"] == pid and r["event"] == "end" for r in read_calls(workdir))


def session_name_of(record: dict) -> str:
    argv = record["argv"]
    return argv[argv.index("-s") + 1]


async def wait_record(workdir: Path, cmd: str, *, timeout: float = 10.0,
                      nth: int = 0) -> dict:
    """Wait until the nth `start` record of `cmd` has been written and return it."""
    deadline = time.monotonic() + timeout
    while True:
        starts = [r for r in read_calls(workdir)
                  if r["cmd"] == cmd and r["event"] == "start"]
        if len(starts) > nth:
            return starts[nth]
        if time.monotonic() > deadline:
            raise AssertionError(f"no start record for {cmd!r} within {timeout}s")
        await asyncio.sleep(0.01)


def start_pids(workdir: Path, cmd: str) -> list[int]:
    return [r["pid"] for r in read_calls(workdir)
            if r["cmd"] == cmd and r["event"] == "start"]


def is_reaped(pid: int) -> bool:
    """True when the pid no longer exists at all (dead and collected)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def is_alive(pid: int) -> bool:
    """True for a running process; a zombie counts as dead."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat_text.rsplit(")", 1)[1].split()[0] != "Z"


def kill_logged(workdir: Path) -> None:
    """SIGKILL every process that wrote a record; used in `finally` blocks."""
    for pid in logged_pids(workdir):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
