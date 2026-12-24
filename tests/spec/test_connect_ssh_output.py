"""What `open_tunnel` reports when `ssh` does not produce a tunnel.

The real backend runs against a fake `colab` installation and a fake `ssh` shell script.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
from pathlib import Path

import pytest

from tests.spec.fake_scripts import free_port, is_alive, kill_logged, render_colab, start_pids
from tests.spec.shutdown_support import expect_driver_error
from tests.spec.test_shutdown_driver import LOOPS, make_backend, run_in_loop


def install_ssh(monkeypatch, tmp_path: Path, body: str) -> Path:
    """Put an `ssh` on PATH that records its start and then runs the shell commands `body`."""
    workdir = tmp_path / "fake"
    render_colab(workdir)
    (workdir / "server" / "s1").touch()
    bindir = tmp_path / "sshbin"
    bindir.mkdir()
    log = shlex.quote(str(workdir / "calls.jsonl"))
    script = bindir / "ssh"
    script.write_text(
        "#!/bin/sh\n"
        'printf \'{"event": "start", "cmd": "tunnel", "pid": %d, "argv": []}\\n\' "$$"'
        f" >> {log}\n"
        f"{body}\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return workdir


def kill_children(listing: Path) -> None:
    if listing.exists():
        for pid in listing.read_text().split():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# --------------------------------------------------------------------------- AC-10

BOOM = "printf 'boom\\n' >&2\n"
# A helper process of ssh that keeps the error output open after ssh itself has ended.
CHILD = "sleep 10 </dev/null >/dev/null &\nprintf '%s\\n' \"$!\" >> {children}\n"
EXIT = "exit 255"
HANG = "exec sleep 60"

# (commands before the end, how it ends, text expected in the error)
CASES = [
    pytest.param(BOOM, EXIT, "boom", id="output-exit"),
    pytest.param(BOOM, HANG, "boom", id="output-hang"),
    pytest.param(BOOM + CHILD, EXIT, "boom", id="output-exit-child"),
    pytest.param(BOOM + CHILD, HANG, "boom", id="output-hang-child"),
    pytest.param("", EXIT, "no output", id="silent-exit"),
    pytest.param("", HANG, "no output", id="silent-hang"),
]


@pytest.mark.parametrize("loop_name", LOOPS)
@pytest.mark.parametrize("before,end,expected", CASES)
def test_ac10_the_error_carries_what_ssh_wrote(
        tmp_path, monkeypatch, loop_name, before, end, expected):
    """The error output of ssh is in the error, whether ssh exits early or never gets ready."""
    monkeypatch.setattr("colab_serve.colab_driver.TUNNEL_READY_TIMEOUT_SECONDS", 1)
    children = tmp_path / "children"
    before = before.replace("{children}", shlex.quote(str(children)))
    workdir = install_ssh(monkeypatch, tmp_path, before + end)

    async def body():
        backend = make_backend(workdir)
        try:
            error = await expect_driver_error(
                backend.open_tunnel("s1", free_port(), 18080), 5)
            pids = start_pids(workdir, "tunnel")
            assert pids, "ssh was not started"
            for pid in pids:
                assert not is_alive(pid), f"ssh process {pid} is still running"
            text = str(error)
            assert expected in text, text
            if end == EXIT:
                assert "SSH tunnel exited prematurely (code=255)" in text, text
            else:
                assert "SSH tunnel did not become ready" in text, text
        finally:
            kill_children(children)
            await asyncio.sleep(0.05)  # let the loop see the pipes close

    try:
        run_in_loop(loop_name, body)
    finally:
        kill_children(children)
        kill_logged(workdir)


# --------------------------------------------------------------------------- AC-11

@pytest.mark.parametrize("padding", range(1900, 2055, 7))
async def test_ac11_the_output_is_redacted_and_then_shortened(tmp_path, monkeypatch, padding):
    """Secrets are removed from the whole output before only its end is kept."""
    url = ("https://8080-x-a.us-west4.prod.r.colab.dev/"
           "?colab-runtime-proxy-token=TOKEN-SECRET-7&a=1 ")
    output = tmp_path / "output"
    output.write_text("first" + "x" * 5000 + url + "y" * padding + "last")
    workdir = install_ssh(
        monkeypatch, tmp_path, f"cat {shlex.quote(str(output))} >&2\nexit 255")
    backend = make_backend(workdir)
    try:
        error = await expect_driver_error(
            backend.open_tunnel("s1", free_port(), 18080), 5)
    finally:
        kill_logged(workdir)

    text = str(error)
    assert "last" in text, text
    assert "first" not in text, "the output was not shortened"
    assert "SECRET" not in text, text
    assert "colab.dev" not in text, text
    assert len(text) < 2300, len(text)
