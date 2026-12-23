"""A real server process is killed and started again, against fake `colab` and `ssh`."""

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
    hold,
    is_alive,
    leftover_sessions,
    release,
    render_ssh,
    start_pids,
    wait_record,
)
from tests.spec.orphan_scripts import kill_leftovers, render_colab

CHAT_PAYLOAD = {"model": "m", "stream": True,
                "messages": [{"role": "user", "content": "hi"}]}


class Service:
    """The `serve` command, startable several times with one environment and port."""

    def __init__(self, tmp_path: Path):
        self.workdir = tmp_path / "fake"
        colab = render_colab(self.workdir)
        sshdir = tmp_path / "sshbin"
        render_ssh(self.workdir, sshdir)
        self.cwd = tmp_path / "serve-cwd"
        self.cwd.mkdir()
        home = tmp_path / "serve-home"
        home.mkdir()
        self.port = free_port()
        self.tunnel_port = free_port()
        while self.tunnel_port == self.port:
            self.tunnel_port = free_port()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("COLAB_SERVE_")}
        self.env.update({
            "PATH": f"{sshdir}{os.pathsep}{os.environ.get('PATH', '')}",
            "HOME": str(home),
            "PYTHONUNBUFFERED": "1",
            "COLAB_SERVE_COLAB_BINARY": str(colab),
            "COLAB_SERVE_GOOGLE_CLOUD_PROJECT": PROJECT,
            "COLAB_SERVE_SSH_IDENTITY_PATH": str(tmp_path / "missing-identity"),
            "COLAB_SERVE_LOCAL_TUNNEL_PORT": str(self.tunnel_port),
            "COLAB_SERVE_PRESET": "devstral-small",
            "COLAB_SERVE_STATE_DIR": str(tmp_path / "state"),
            "COLAB_SERVE_BURST_COALESCE_SECONDS": "0",
            "COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS": "1",
            "COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS": "12",
        })
        self.log_path = tmp_path / "server.log"
        self.processes: list[subprocess.Popen] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def proc(self) -> subprocess.Popen:
        return self.processes[-1]

    def output(self) -> str:
        return self.log_path.read_text(errors="replace")

    def start(self) -> None:
        with open(self.log_path, "ab") as log:
            self.processes.append(subprocess.Popen(
                [sys.executable, "-m", "colab_serve.cli", "serve", "--port", str(self.port)],
                cwd=self.cwd, env=self.env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True))

    def crash(self) -> None:
        """SIGKILL only the server process; its children stay alive."""
        self.proc.kill()
        self.proc.wait(timeout=10)

    async def health(self, deadline: float, state: str | None = None) -> str:
        """Poll /health until it answers (with `state`, if given) or the deadline passes."""
        seen = None
        async with httpx.AsyncClient(trust_env=False) as client:
            while True:
                if self.proc.poll() is not None:
                    pytest.fail(f"server exited ({self.proc.returncode}):\n{self.output()}")
                try:
                    response = await client.get(f"{self.url}/health", timeout=1)
                    if response.status_code == 200:
                        seen = response.json()["runtime_state"]
                        if state is None or seen == state:
                            return seen
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    pytest.fail(f"/health: wanted {state!r}, last {seen!r}:\n{self.output()}")
                await asyncio.sleep(0.05)

    async def terminate(self, timeout: float) -> None:
        self.proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while self.proc.poll() is None:
            if time.monotonic() > deadline:
                pytest.fail(f"server did not exit within {timeout}s:\n{self.output()}")
            await asyncio.sleep(0.02)

    def cleanup(self) -> None:
        for proc in self.processes:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        kill_leftovers(self.workdir)
        for proc in self.processes:
            proc.wait(timeout=5)


async def chat_ends_with_done(service: Service) -> None:
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.post(
            f"{service.url}/v1/chat/completions", json=CHAT_PAYLOAD, timeout=15)
    assert response.status_code == 200, response.text
    assert "data: [DONE]" in response.text


# --------------------------------------------------------------------------- AC-27

async def test_ac27_a_restarted_server_takes_over_after_a_crash(tmp_path):
    """After a crash the new process reuses the running GPU, past the old tunnel's port."""
    service = Service(tmp_path)
    try:
        service.start()
        await service.health(time.monotonic() + 30)
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(f"{service.url}/admin/prewarm", json={}, timeout=30)
        assert response.status_code == 200, response.text
        old_tunnel = start_pids(service.workdir, "tunnel")[0]
        service.crash()
        assert is_alive(old_tunnel), "the old tunnel should outlive the crashed server"
        async with httpx.AsyncClient(trust_env=False) as client:
            answer = await client.get(
                f"http://127.0.0.1:{service.tunnel_port}/health", timeout=5)
        assert answer.status_code == 200, "the old tunnel should still hold the port"

        restarted = time.monotonic()
        service.start()
        await service.health(restarted + 10, state="ready")
        assert len(start_pids(service.workdir, "new")) == 1
        new_tunnels = [p for p in start_pids(service.workdir, "tunnel") if p != old_tunnel]
        assert len(new_tunnels) == 1 and is_alive(new_tunnels[0]), "no tunnel of its own"
        (service.workdir / "stream_stop").touch()
        await chat_ends_with_done(service)
        os.kill(old_tunnel, signal.SIGKILL)
        await chat_ends_with_done(service)
        assert len(start_pids(service.workdir, "new")) == 1

        await service.terminate(15)
        assert leftover_sessions(service.workdir) == []
    finally:
        service.cleanup()


# --------------------------------------------------------------------------- AC-28

async def test_ac28_a_half_opened_session_is_stopped_after_a_restart(tmp_path):
    """A session whose setup was cut short is stopped in the background, without a request."""
    service = Service(tmp_path)
    try:
        hold(service.workdir, "ssh")
        service.start()
        await service.health(time.monotonic() + 30)
        async with httpx.AsyncClient(trust_env=False) as client:
            request = asyncio.ensure_future(
                client.post(f"{service.url}/admin/prewarm", json={}, timeout=None))
            try:
                await wait_record(service.workdir, "ssh", timeout=20)
                service.crash()
                await asyncio.wait([request], timeout=5)
            finally:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
        assert len(leftover_sessions(service.workdir)) == 1

        hold(service.workdir, "sessions")
        searches = len(start_pids(service.workdir, "sessions"))
        restarted = time.monotonic()
        service.start()
        assert await service.health(restarted + 10) == "stopped"
        await wait_record(service.workdir, "sessions", nth=searches, timeout=10)
        assert len(leftover_sessions(service.workdir)) == 1
        release(service.workdir, "sessions")
        deadline = time.monotonic() + 10
        while leftover_sessions(service.workdir):
            assert time.monotonic() < deadline, f"session not stopped:\n{service.output()}"
            await asyncio.sleep(0.05)
        await service.health(time.monotonic() + 5, state="stopped")
        assert start_pids(service.workdir, "tunnel") == []
    finally:
        service.cleanup()
