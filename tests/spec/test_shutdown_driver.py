"""CLI backend behaviour with fake `colab` and `ssh` executables.

Child processes must die when their awaiting task is cancelled, but must ignore
the service's own SIGTERM/SIGINT so that a shutdown cannot interrupt a session
creation, a stop, or an open tunnel.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import signal
from pathlib import Path

import pytest

from colab_serve.colab_driver import ColabCLIBackend, TunnelHandle
from colab_serve.config import Settings
from tests.spec.fake_scripts import (
    free_port,
    has_end_record,
    hold,
    is_alive,
    is_reaped,
    kill_logged,
    leftover_sessions,
    release,
    render_colab,
    render_ssh,
    start_pids,
    wait_record,
)
from tests.spec.shutdown_support import settings

LOOPS = ["asyncio"] + (["uvloop"] if importlib.util.find_spec("uvloop") else [])


def make_backend(workdir: Path) -> ColabCLIBackend:
    return ColabCLIBackend(Settings(
        _env_file=None,
        colab_binary=str(workdir / "colab"),
        ssh_identity_path=str(workdir.parent / "missing-identity"),
    ))


def run_in_loop(loop_name: str, body):
    if loop_name == "uvloop":
        import uvloop
        factory = uvloop.new_event_loop
    else:
        factory = asyncio.SelectorEventLoop
    with asyncio.Runner(loop_factory=factory) as runner:
        return runner.run(body())


def use_fake_ssh(monkeypatch, workdir: Path, bindir: Path) -> None:
    render_ssh(workdir, bindir)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")


def tunnel_is_alive(handle) -> bool:
    value = handle.is_alive
    return value() if callable(value) else value


# -------------------------------------------------------------------------- AC-19

@pytest.mark.parametrize("cmd", ["new", "stop", "usage", "upload", "ssh"])
async def test_ac19_cancelling_a_colab_call_kills_and_collects_the_process(tmp_path, cmd):
    """A cancelled colab call kills its child process, collects it, then raises CancelledError."""
    workdir = tmp_path / "fake"
    render_colab(workdir)
    backend = make_backend(workdir)
    tier = settings().gpu_tiers["A100"]
    calls = {
        "new": lambda: backend.create_session("s1", "L4", False),
        "stop": lambda: backend.stop_session("s1"),
        "usage": lambda: backend.get_usage(),
        "upload": lambda: backend.bootstrap_server("s1", tier),
        "ssh": lambda: backend.bootstrap_server("s1", tier),
    }
    hold(workdir, cmd)
    try:
        task = asyncio.ensure_future(calls[cmd]())
        await wait_record(workdir, cmd)
        task.cancel()
        done, pending = await asyncio.wait([task], timeout=2)
        assert not pending, "the call did not finish within 2s after cancellation"
        assert task.cancelled(), "the call did not end with CancelledError"
        pids = start_pids(workdir, cmd)
        assert pids
        for pid in pids:
            assert is_reaped(pid), f"process {pid} was not killed and collected"
    finally:
        kill_logged(workdir)


# -------------------------------------------------------------------------- AC-20

async def test_ac20_cancelling_open_tunnel_kills_the_ssh_process(tmp_path, monkeypatch):
    """A cancelled open_tunnel kills its ssh process and collects it."""
    workdir = tmp_path / "fake"
    render_colab(workdir)
    use_fake_ssh(monkeypatch, workdir, tmp_path / "sshbin")
    backend = make_backend(workdir)
    (workdir / "server" / "s1").touch()
    hold(workdir, "tunnel")
    try:
        task = asyncio.ensure_future(backend.open_tunnel("s1", free_port(), 18080))
        await wait_record(workdir, "tunnel")
        task.cancel()
        done, pending = await asyncio.wait([task], timeout=2)
        assert not pending, "open_tunnel did not finish within 2s after cancellation"
        assert task.cancelled(), "open_tunnel did not end with CancelledError"
        pids = start_pids(workdir, "tunnel")
        assert pids
        for pid in pids:
            assert is_reaped(pid), f"ssh process {pid} was not killed and collected"
    finally:
        kill_logged(workdir)


# -------------------------------------------------------------------------- AC-21

@pytest.mark.parametrize("loop_name", LOOPS)
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
@pytest.mark.parametrize("cmd", ["new", "stop"])
def test_ac21_service_signals_do_not_interrupt_new_or_stop(tmp_path, loop_name, sig, cmd):
    """colab new and colab stop keep running when they receive SIGTERM or SIGINT."""
    workdir = tmp_path / "fake"
    render_colab(workdir)

    async def body():
        backend = make_backend(workdir)
        if cmd == "stop":
            await asyncio.wait_for(backend.create_session("s1", "L4", False), 10)
        hold(workdir, cmd)
        if cmd == "new":
            task = asyncio.ensure_future(backend.create_session("s1", "L4", False))
        else:
            task = asyncio.ensure_future(backend.stop_session("s1"))
        record = await wait_record(workdir, cmd)
        pid = record["pid"]
        os.kill(pid, sig)
        await asyncio.sleep(0.2)
        assert not task.done(), "the call ended after the signal"
        assert is_alive(pid), "the process died from the signal"
        assert not has_end_record(workdir, pid)
        release(workdir, cmd)
        await asyncio.wait_for(task, 5)
        assert has_end_record(workdir, pid), "the original process did not finish its work"
        if cmd == "stop":
            assert leftover_sessions(workdir) == []

    try:
        run_in_loop(loop_name, body)
    finally:
        kill_logged(workdir)


# -------------------------------------------------------------------------- AC-28

@pytest.mark.parametrize("loop_name", LOOPS)
def test_ac28_tunnel_survives_signals_and_close_still_ends_it(tmp_path, monkeypatch, loop_name):
    """The tunnel ignores SIGTERM and SIGINT, yet close() ends it promptly."""
    workdir = tmp_path / "fake"
    render_colab(workdir)
    use_fake_ssh(monkeypatch, workdir, tmp_path / "sshbin")
    (workdir / "server" / "s1").touch()
    port = free_port()

    async def body():
        backend = make_backend(workdir)
        handle = await asyncio.wait_for(backend.open_tunnel("s1", port, 18080), 10)
        record = await wait_record(workdir, "tunnel")
        pid = record["pid"]
        os.kill(pid, signal.SIGTERM)
        os.kill(pid, signal.SIGINT)
        await asyncio.sleep(0.2)
        assert is_alive(pid), "the tunnel process died from the signals"
        assert tunnel_is_alive(handle)
        await asyncio.wait_for(handle.close(), 2)
        assert not is_alive(pid), "close() did not end the tunnel process"

    try:
        run_in_loop(loop_name, body)
    finally:
        kill_logged(workdir)


# -------------------------------------------------------------------------- AC-22

async def test_ac22_stop_runs_even_if_closing_the_tunnel_fails(tmp_path):
    """A tunnel whose close() raises must not stop stop_session from running colab stop."""
    workdir = tmp_path / "fake"
    render_colab(workdir)
    backend = make_backend(workdir)

    class FailingTunnel(TunnelHandle):
        async def close(self):
            raise RuntimeError("close failed")

    try:
        await asyncio.wait_for(backend.create_session("s1", "L4", False), 10)
        assert leftover_sessions(workdir) == ["s1"]
        tunnel = FailingTunnel(local_port=1, remote_port=2, base_url="http://127.0.0.1:1")
        await asyncio.wait_for(backend.stop_session("s1", tunnel), 10)
        assert leftover_sessions(workdir) == []
    finally:
        kill_logged(workdir)
