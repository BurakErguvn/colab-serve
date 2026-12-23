"""The fake `colab` installation and the stand-in for a service process that dies.

This module does not import `colab_serve` itself (only the `OWNER` subprocess
does). The installation and its working directory come from `api_fakes`:

* `server/<name>`: machines that exist on the (fake) Colab API.
* `hold_<command>`: while present, that command or API request blocks.
* `fail_<command>`: while present, that command or API request fails with its text.
* `calls.jsonl`: one JSON line per started command or API request, including the pid.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

from tests.spec.api_fakes import render_api
from tests.spec.fake_scripts import kill_logged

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
    """Create the shared work directory and the fake `colab` installation inside it."""
    return render_api(workdir)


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
