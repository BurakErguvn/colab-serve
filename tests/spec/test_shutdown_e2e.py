"""End-to-end shutdown of a real server process against fake `colab` and `ssh`.

The server runs as a separate process, exactly as a service manager runs it.
The service manager's SIGTERM is reproduced by signalling the server and the
relevant child process explicitly, by pid. Durations are measured from the
moment of the signal.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.spec.api_fakes import PROJECT
from tests.spec.fake_scripts import (
    free_port,
    has_end_record,
    hold,
    is_alive,
    kill_logged,
    leftover_sessions,
    release,
    render_colab,
    render_ssh,
    session_name_of,
    start_pids,
    wait_record,
)

CHAT_PAYLOAD = {"model": "m", "stream": True,
                "messages": [{"role": "user", "content": "hi"}]}


class ServerProcess:
    def __init__(self, tmp_path: Path, graceful: int, total: int):
        self.workdir = tmp_path / "fake"
        colab = render_colab(self.workdir)
        sshdir = tmp_path / "sshbin"
        render_ssh(self.workdir, sshdir)
        cwd = tmp_path / "serve-cwd"
        cwd.mkdir()
        home = tmp_path / "serve-home"
        home.mkdir()
        self.port = free_port()
        tunnel_port = free_port()
        while tunnel_port == self.port:
            tunnel_port = free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith("COLAB_SERVE_")}
        env.update({
            "PATH": f"{sshdir}{os.pathsep}{os.environ.get('PATH', '')}",
            "HOME": str(home),
            "PYTHONUNBUFFERED": "1",
            "COLAB_SERVE_COLAB_BINARY": str(colab),
            "COLAB_SERVE_GOOGLE_CLOUD_PROJECT": PROJECT,
            "COLAB_SERVE_SSH_IDENTITY_PATH": str(tmp_path / "missing-identity"),
            "COLAB_SERVE_LOCAL_TUNNEL_PORT": str(tunnel_port),
            "COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS": str(graceful),
            "COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS": str(total),
        })
        self.log_path = tmp_path / "server.log"
        self._log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "colab_serve.cli", "serve", "--port", str(self.port)],
            cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def output(self) -> str:
        return self.log_path.read_text(errors="replace")

    async def wait_ready(self, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient() as client:
            while True:
                if self.proc.poll() is not None:
                    pytest.fail(f"server exited early ({self.proc.returncode}):\n{self.output()}")
                try:
                    if (await client.get(f"{self.url}/health", timeout=1)).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    pytest.fail(f"server not ready within {timeout}s:\n{self.output()}")
                await asyncio.sleep(0.1)

    async def wait_exit(self, deadline: float) -> None:
        """Wait until the server has exited, at the latest at the monotonic `deadline`."""
        while self.proc.poll() is None:
            if time.monotonic() > deadline:
                pytest.fail(f"server still running at the deadline:\n{self.output()}")
            await asyncio.sleep(0.02)
        assert self.proc.returncode in (0, -signal.SIGTERM), self.proc.returncode

    def cleanup(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        kill_logged(self.workdir)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self._log.close()


async def wait_dead(pid: int, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while is_alive(pid):
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.02)
    return True


async def prewarm_then_signal(server: ServerProcess, client: httpx.AsyncClient):
    """Start a prewarm held in `colab new`, then deliver SIGTERM to `colab new` and the server."""
    request = asyncio.ensure_future(client.post(f"{server.url}/admin/prewarm", json={}))
    record = await wait_record(server.workdir, "new", timeout=20)
    signalled = time.monotonic()
    os.kill(record["pid"], signal.SIGTERM)
    os.kill(server.proc.pid, signal.SIGTERM)
    return request, record, signalled


# -------------------------------------------------------------------------- AC-23

async def test_ac23_signal_during_create_waits_for_it_and_stops_the_session(tmp_path):
    """A signalled server finishes the running create, stops that session, and exits in time."""
    server = ServerProcess(tmp_path, graceful=1, total=10)
    try:
        hold(server.workdir, "new")
        await server.wait_ready()
        async with httpx.AsyncClient(timeout=None) as client:
            request, record, signalled = await prewarm_then_signal(server, client)
            response = await asyncio.wait_for(request, 1.0)
            assert response.status_code == 503
            assert (server.workdir / "hold_new").exists(), "create was released too early"
            await asyncio.sleep(max(0.0, 1.5 - (time.monotonic() - signalled)))
            assert is_alive(record["pid"]), "the create process died from the signal"
            assert server.proc.poll() is None, "the server exited before the create finished"
            release(server.workdir, "new")
            await server.wait_exit(signalled + 6)
        assert has_end_record(server.workdir, record["pid"]), "the create did not finish"
        assert leftover_sessions(server.workdir) == []
    finally:
        server.cleanup()


# -------------------------------------------------------------------------- AC-24

async def test_ac24_unfinished_create_is_reported_and_killed_when_the_budget_ends(tmp_path):
    """When the budget ends mid-create, the server exits, kills `colab new` and logs the name."""
    server = ServerProcess(tmp_path, graceful=1, total=2)
    try:
        hold(server.workdir, "new")  # never released
        await server.wait_ready()
        async with httpx.AsyncClient(timeout=None) as client:
            request, record, signalled = await prewarm_then_signal(server, client)
            response = await asyncio.wait_for(request, 1.0)
            assert response.status_code == 503
            assert (server.workdir / "hold_new").exists()
            await server.wait_exit(signalled + 6)
        assert await wait_dead(record["pid"], 1.0), "`colab new` is still running"
        name = session_name_of(record)
        lines = [line for line in server.output().splitlines()
                 if "ERROR" in line and name in line]
        assert lines, f"no ERROR line names session {name!r}:\n{server.output()}"
    finally:
        server.cleanup()


# -------------------------------------------------------------------------- AC-29 / AC-30

async def start_stream_and_signal(server: ServerProcess, client: httpx.AsyncClient):
    """Open a streaming reply, read its first chunk, then SIGTERM the tunnel and the server."""
    stream = client.stream("POST", f"{server.url}/v1/chat/completions", json=CHAT_PAYLOAD)
    response = await asyncio.wait_for(stream.__aenter__(), 60)
    assert response.status_code == 200, response.status_code
    lines = response.aiter_lines()
    await asyncio.wait_for(anext(lines), 60)
    record = await wait_record(server.workdir, "tunnel", timeout=5)
    signalled = time.monotonic()
    os.kill(record["pid"], signal.SIGTERM)
    os.kill(server.proc.pid, signal.SIGTERM)
    state = {"done": False, "error": None, "end": None}

    async def consume():
        try:
            async for line in lines:
                if "[DONE]" in line:
                    state["done"] = True
        except httpx.HTTPError as exc:
            state["error"] = exc
        finally:
            state["end"] = time.monotonic()
            await stream.__aexit__(None, None, None)

    return asyncio.ensure_future(consume()), state, signalled


async def test_ac29_short_reply_completes_during_shutdown(tmp_path):
    """A reply that ends within the grace period is delivered in full before the server exits."""
    server = ServerProcess(tmp_path, graceful=3, total=13)
    try:
        await server.wait_ready()
        async with httpx.AsyncClient(timeout=None) as client:
            consumer, state, signalled = await start_stream_and_signal(server, client)
            await asyncio.sleep(1)
            (server.workdir / "stream_stop").touch()
            await asyncio.wait_for(consumer, 5)
            assert state["error"] is None, state["error"]
            assert state["done"], "the stream ended without [DONE]"
            await server.wait_exit(signalled + 6)
        assert leftover_sessions(server.workdir) == []
    finally:
        server.cleanup()


async def test_ac30_long_reply_is_cut_when_the_grace_period_ends(tmp_path):
    """A reply that never ends is cut after the grace period, and the session is still stopped."""
    server = ServerProcess(tmp_path, graceful=3, total=13)
    try:
        await server.wait_ready()
        async with httpx.AsyncClient(timeout=None) as client:
            consumer, state, signalled = await start_stream_and_signal(server, client)
            await asyncio.wait_for(consumer, 8)
            cut_after = state["end"] - signalled
            assert 2.5 <= cut_after <= 5.0, f"stream was cut after {cut_after:.2f}s"
            assert state["error"] is not None or not state["done"]
            await server.wait_exit(signalled + 9)
        assert leftover_sessions(server.workdir) == []
        for pid in start_pids(server.workdir, "tunnel"):
            assert await wait_dead(pid, 1.0), f"tunnel process {pid} is still running"
    finally:
        server.cleanup()
