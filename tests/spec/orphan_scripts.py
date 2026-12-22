"""Fake `colab` executable and the stand-in for a service process that dies.

This module does not import `colab_serve` itself (only the `OWNER` subprocess
does), so the fake script can be exercised on its own. The working directory has
the same layout as the one in `fake_scripts`:

* `server/<name>`: sessions that exist on the (fake) Colab server.
* `known/<name>`: sessions whose name the CLI has stored locally. A session in
  `server/` but not in `known/` is listed as `[?]`.
* `hold_<command>`: while present, that command blocks.
* `fail_<command>`: while present, that command prints it to stderr and exits 1.
* `sessions_output`: while present, `sessions` prints exactly this text.
* `calls.jsonl`: one JSON line per started command, including the pid.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

from tests.spec.fake_scripts import kill_logged

# A raw string on purpose: the "\n" escapes must reach the script unchanged.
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
log("start")
while (D / ("hold_" + cmd)).exists():
    time.sleep(0.01)
if (D / ("fail_" + cmd)).exists():
    print((D / ("fail_" + cmd)).read_text(), file=sys.stderr)
    sys.exit(1)
if cmd == "new":
    (D / "server" / name).touch()
    (D / "known" / name).touch()
    print("[colab] Session READY.")
if cmd == "sessions":
    if (D / "sessions_output").exists():
        print((D / "sessions_output").read_text())
        sys.exit(0)
    names = sorted(p.name for p in (D / "server").iterdir())
    if not names:
        print("[colab] No active sessions found on server.")
    for n in names:
        shown = n if (D / "known" / n).exists() else "?"
        print(f"[{{shown}}] gpu-l4-s-{{n}} | Hardware: L4 | Shape: Standard | Variant: GPU")
if cmd == "stop":
    if not (D / "known" / name).exists():
        print(f"[colab] Session '{{name}}' not found.", file=sys.stderr)
        sys.exit(1)
    (D / "known" / name).unlink()
    (D / "server" / name).unlink()
    print("[colab] Session terminated.")
if cmd == "ssh":
    print("BOOTSTRAP_OK:" + json.dumps(dict(
        gpu_name="Fake L4", vram_mib=23034, parallel_slots=3, total_ctx=99000)))
if cmd == "usage":
    print("Balance: 100.0")
'''

# Plays a service that opens a session and then dies without any cleanup
# (`created`: before the setup, `ready`: after it) or stays alive (`alive`).
OWNER = '''
import asyncio, json, os, signal, sys
from colab_serve.colab_driver import ColabCLIBackend
from colab_serve.config import Settings
options, name, tier, stage = json.loads(sys.argv[1]), *sys.argv[2:5]
async def main():
    s = Settings(_env_file=None, **options)
    b, t = ColabCLIBackend(s), s.gpu_tiers[tier]
    await b.create_session(name, t.colab_gpu, t.high_mem)
    if stage != "created":
        await b.bootstrap_server(name, t)
    if stage == "alive":
        print("ready", flush=True)
        await asyncio.sleep(60)
    os.kill(os.getpid(), signal.SIGKILL)
asyncio.run(main())
'''

OWNER_TIMEOUT = 30


def render_colab(workdir: Path) -> Path:
    """Create the shared work directory and the fake `colab` script inside it."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "server").mkdir(exist_ok=True)
    (workdir / "known").mkdir(exist_ok=True)
    script = workdir / "colab"
    script.write_text(COLAB_TEMPLATE.format(py=sys.executable, d=str(workdir)))
    script.chmod(0o755)
    return script


def driver_options(workdir: Path, tmp_path: Path) -> dict:
    """Settings for a CLI backend that only touches the test's own folders."""
    return dict(
        preset="devstral-small",
        colab_binary=str(workdir / "colab"),
        ssh_identity_path=str(tmp_path / "missing-identity"),
        state_dir=str(tmp_path / "state"),
    )


def owner(options: dict, name: str, tier: str = "L4",
          stage: str = "ready") -> subprocess.Popen:
    """Run another service process that opens `name`; see `OWNER` for the stages."""
    proc = subprocess.Popen(
        [sys.executable, "-c", OWNER, json.dumps(options), name, tier, stage],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    try:
        if stage == "alive":
            readable, _, _ = select.select([proc.stdout], [], [], OWNER_TIMEOUT)
            line = proc.stdout.readline() if readable else ""
            assert line.strip() == "ready", f"owner of {name!r} did not become ready"
        else:
            proc.wait(timeout=OWNER_TIMEOUT)
            assert proc.returncode == -signal.SIGKILL, (
                f"owner of {name!r} exited with {proc.returncode}")
            proc.stdout.close()
    except BaseException:
        end_process(proc)
        raise
    return proc


def end_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)
    if proc.stdout is not None:
        proc.stdout.close()


def kill_leftovers(workdir: Path) -> None:
    """Kill every logged process and unblock any that has not logged yet."""
    kill_logged(workdir)
    for path in workdir.glob("hold_*"):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
