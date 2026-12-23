"""Shutdown with real processes: the Colab driver, the CLI and the whole service.

Every test uses fake `colab` and `ssh` commands; no Colab session is ever opened.
"""

from __future__ import annotations

import asyncio
import os
import plistlib
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Coroutine

import httpx
import pytest
import uvicorn

import colab_serve.cli as cli
import colab_serve.colab_driver as colab_driver
from colab_serve.colab_driver import ColabCLIBackend, ColabDriverError, TunnelHandle
from colab_serve.scheduler import ColabRuntimeManager
from colab_serve.service import render_launchd_plist, render_systemd_unit
from tests.api_fakes import PROJECT
from tests.shutdown_fakes import FakeCommands, free_port, is_alive, make_settings

try:
    import uvloop
except ImportError:
    uvloop = None


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", PROJECT)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    commands = FakeCommands(tmp_path)
    monkeypatch.setenv("PATH", f"{commands.ssh_dir}{os.pathsep}{os.environ['PATH']}")
    yield commands
    commands.kill_all()


@pytest.fixture(params=["asyncio", "uvloop"])
def run(request):
    """Run a coroutine on the given event loop; the service itself uses uvloop."""
    if request.param == "uvloop" and uvloop is None:
        pytest.skip("uvloop is not installed")
    factory = uvloop.new_event_loop if request.param == "uvloop" else None

    def _run(coro: Coroutine[Any, Any, Any]) -> Any:
        with asyncio.Runner(loop_factory=factory) as runner:
            return runner.run(asyncio.wait_for(coro, 20))

    return _run


def make_backend(fake: FakeCommands) -> ColabCLIBackend:
    return ColabCLIBackend(
        make_settings(colab_binary=str(fake.colab), ssh_identity_path=str(fake.root / "no-key"))
    )


# --- Driver ---------------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["new", "stop", "usage", "upload", "ssh", "tunnel"])
def test_cancelled_command_is_killed(fake, run, command):
    async def scenario() -> None:
        backend = make_backend(fake)
        fake.hold(command)
        if command == "tunnel":
            fake.add_vm("s1")
        tier = make_settings().gpu_tiers["A100"]
        call = {
            "new": lambda: backend.create_session("s1", "L4", False),
            "stop": lambda: backend.stop_session("s1"),
            "usage": backend.get_usage,
            "upload": lambda: backend.bootstrap_server("s1", tier),
            "ssh": lambda: backend.bootstrap_server("s1", tier),
            "tunnel": lambda: backend.open_tunnel("s1", free_port(), 18080),
        }[command]
        task = asyncio.ensure_future(call())
        pid = await fake.started(command)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert not is_alive(pid)

    run(scenario())


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_create_and_stop_survive_the_service_signal(fake, run, signum):
    async def scenario() -> None:
        backend = make_backend(fake)
        for command, call in (
            ("new", lambda: backend.create_session("s1", "L4", False)),
            ("stop", lambda: backend.stop_session("s1")),
        ):
            fake.hold(command)
            task = asyncio.ensure_future(call())
            pid = await fake.started(command)
            os.kill(pid, signum)
            await asyncio.sleep(0.2)
            assert is_alive(pid)
            fake.let_go(command)
            await task
        assert fake.leaked == []

    run(scenario())


def test_tunnel_survives_the_service_signal_and_closes_at_once(fake, run):
    async def scenario() -> None:
        fake.add_vm("s1")
        handle = await make_backend(fake).open_tunnel("s1", free_port(), 18080)
        pid = await fake.started("tunnel")
        os.kill(pid, signal.SIGTERM)
        os.kill(pid, signal.SIGINT)
        await asyncio.sleep(0.2)
        assert is_alive(pid)
        await asyncio.wait_for(handle.close(), 2)
        assert not is_alive(pid)

    run(scenario())


@pytest.mark.parametrize("during", ["close", "open_timeout"])
def test_cancelled_tunnel_close_reaps_the_process(fake, run, monkeypatch, during):
    # This `ssh` ignores SIGHUP, so close() is still waiting for it when it is cancelled.
    (fake.ssh_dir / "ssh").write_text(
        "#!/bin/sh\ntrap '' HUP\n"
        f"""echo '{{"event": "start", "cmd": "tunnel", "pid": '$$'}}' >> '{fake.root}/calls.jsonl'\n"""
        "exec sleep 60\n"
    )
    skipped = 0.0
    deadline_set = False

    def monotonic() -> float:
        # The first call sets the deadline of open_tunnel. It must not see the skipped time, and
        # the process may report its start before that call.
        nonlocal deadline_set
        if not deadline_set:
            deadline_set = True
            return time.monotonic()
        return time.monotonic() + skipped

    clock = SimpleNamespace(time=time.time, monotonic=monotonic)
    monkeypatch.setattr(colab_driver, "time", clock)
    original_close = TunnelHandle.close

    async def scenario() -> None:
        nonlocal skipped
        closing = asyncio.Event()

        async def close(self: TunnelHandle) -> None:
            closing.set()
            await original_close(self)

        monkeypatch.setattr(TunnelHandle, "close", close)
        if during == "open_timeout":
            fake.add_vm("s1")
            opening = make_backend(fake).open_tunnel("s1", free_port(), 18080)
            task = asyncio.ensure_future(opening)
            pid = await fake.started("tunnel")
            skipped = 31.0
        else:
            process = await asyncio.create_subprocess_exec("ssh")
            pid = await fake.started("tunnel")
            task = asyncio.ensure_future(TunnelHandle(1, 1, "", process).close())
        await asyncio.wait_for(closing.wait(), 5)
        await asyncio.sleep(0.05)
        assert is_alive(pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert not is_alive(pid)

    run(scenario())


def test_final_shutdown_kills_a_stop_that_starts_in_the_extra_second(fake, run):
    class LateBackend(ColabCLIBackend):
        async def create_session(self, session_name: str, gpu: str, high_mem: bool) -> None:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                pass  # `colab new` finished just before it would have been killed

    async def scenario() -> None:
        settings = make_settings(
            colab_binary=str(fake.colab),
            shutdown_timeout_seconds=0.3,
            shutdown_usage_timeout_seconds=0,
        )
        manager = ColabRuntimeManager(settings, LateBackend(settings))
        fake.hold("stop")
        request = asyncio.ensure_future(manager.acquire())
        while not manager._owned:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        began = time.monotonic()
        await manager.shutdown(final=True)
        elapsed = time.monotonic() - began
        (pid,) = fake.pids("stop")
        assert not is_alive(pid)
        assert elapsed <= 0.3 + 1.0 + 0.1
        with pytest.raises(ColabDriverError):
            await request

    run(scenario())


def test_stop_session_runs_after_a_tunnel_failure(fake, run):
    class BrokenTunnel(TunnelHandle):
        async def close(self) -> None:
            raise OSError("boom")

    async def scenario() -> None:
        backend = make_backend(fake)
        await backend.create_session("s1", "L4", False)
        await backend.stop_session("s1", BrokenTunnel(1, 1, "http://127.0.0.1:1"))
        assert fake.leaked == []

    run(scenario())


async def test_missing_colab_still_raises_file_not_found(tmp_path):
    backend = ColabCLIBackend(make_settings(colab_binary=str(tmp_path / "missing")))
    with pytest.raises(FileNotFoundError):
        await backend.create_session("s1", "L4", False)
    with pytest.raises(FileNotFoundError):
        await backend.stop_session("s1")


# --- CLI and service files ------------------------------------------------------------------


@pytest.mark.parametrize("graceful, total, expected", [(30, 20, 10), (7, 50, 7), (30, 4, 0)])
def test_serve_limits_the_wait_for_open_responses(
    tmp_path, monkeypatch, graceful, total, expected
):
    seen: list[int | None] = []

    def fake_run(self: uvicorn.Server, sockets: Any = None) -> None:
        seen.append(self.config.timeout_graceful_shutdown)
        self.started = True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS", str(graceful))
    monkeypatch.setenv("COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS", str(total))
    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    assert cli.main(["serve"]) == 0
    assert seen == [expected]


def test_serve_reports_a_failed_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets=None: None)
    assert cli.main(["serve"]) != 0


def test_stop_command_outwaits_the_shutdown_budget(tmp_path, monkeypatch):
    seen: list[float] = []

    def fake_post(url: str, *, timeout: float, **_: Any) -> None:
        seen.append(timeout)
        raise httpx.ConnectError("offline")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS", "50")
    monkeypatch.setattr("colab_serve.cli.httpx.post", fake_post)
    assert cli.main(["stop"]) == 1
    assert seen[0] >= 60


def test_budgets_fit_the_service_manager_timeout():
    s = make_settings()
    assert (s.graceful_shutdown_seconds, s.shutdown_timeout_seconds) == (30, 40.0)
    assert s.shutdown_usage_timeout_seconds == 5.0
    unit = render_systemd_unit(["x"], Path("/w"), "/bin")
    stop_timeout = int(re.search(r"^TimeoutStopSec=(\d+)$", unit, re.M)[1])
    assert stop_timeout == 45
    plist = plistlib.loads(render_launchd_plist(["x"], Path("/w"), "/bin", Path("/l")))
    assert plist["ExitTimeOut"] == stop_timeout
    assert s.shutdown_timeout_seconds + 5 <= stop_timeout
    assert s.graceful_shutdown_seconds + 10 <= s.shutdown_timeout_seconds


# --- The whole service ----------------------------------------------------------------------


class Service:
    def __init__(self, fake: FakeCommands, graceful: int, total: int) -> None:
        self.fake = fake
        self.url = f"http://127.0.0.1:{(port := free_port())}"
        self.log = fake.root / "service.log"
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(fake.root),
            "COLAB_SERVE_COLAB_BINARY": str(fake.colab),
            "COLAB_SERVE_GOOGLE_CLOUD_PROJECT": PROJECT,
            "COLAB_SERVE_SSH_IDENTITY_PATH": str(fake.root / "no-key"),
            "COLAB_SERVE_LOCAL_TUNNEL_PORT": str(free_port()),
            "COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS": str(graceful),
            "COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS": str(total),
        }
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "colab_serve.cli", "serve", "--port", str(port)],
                cwd=fake.root / "cwd",
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    async def ready(self, client: httpx.AsyncClient) -> None:
        for _ in range(400):
            assert self.process.poll() is None, self.log.read_text()
            try:
                if (await client.get(f"{self.url}/health")).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.05)
        raise AssertionError("service did not start")

    def signal_like_systemd(self, child: int) -> float:
        """systemd signals the whole control group, so the child gets the signal as well."""
        os.kill(child, signal.SIGTERM)
        self.process.send_signal(signal.SIGTERM)
        return time.monotonic()

    async def exited_within(self, began: float, seconds: float) -> None:
        code = await asyncio.to_thread(
            self.process.wait, timeout=max(0.1, began + seconds - time.monotonic())
        )
        assert code in (0, -signal.SIGTERM), self.log.read_text()


@pytest.fixture
def service(fake):
    started: list[Service] = []

    def _start(graceful: int, total: int) -> Service:
        started.append(Service(fake, graceful, total))
        return started[-1]

    yield _start
    for s in started:
        s.process.kill()
        s.process.wait()


@pytest.mark.parametrize("allocation_finishes", [True, False])
async def test_service_stopped_while_allocating(fake, service, allocation_finishes):
    s = service(graceful=1, total=10 if allocation_finishes else 2)
    fake.hold("new")
    async with httpx.AsyncClient(timeout=20) as client:
        await s.ready(client)
        request = asyncio.create_task(client.post(f"{s.url}/admin/prewarm", json={}))
        pid = await fake.started("new")
        began = s.signal_like_systemd(pid)
        response = await asyncio.wait_for(request, 1)
        assert response.status_code == 503
        if allocation_finishes:
            await asyncio.sleep(1.5)
            assert is_alive(pid) and s.process.poll() is None
            fake.let_go("new")
        await s.exited_within(began, 6)
    assert not is_alive(pid)
    if allocation_finishes:
        assert fake.pids("new", "end") == [pid]
        assert fake.leaked == []
    else:
        (name,) = fake.leaked
        assert any("ERROR" in line and name in line for line in s.log.read_text().splitlines())


@pytest.mark.parametrize("response_finishes", [True, False])
async def test_service_stopped_while_streaming(fake, service, response_finishes):
    s = service(graceful=3, total=13)
    body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    received = b""
    async with httpx.AsyncClient(timeout=20) as client:
        await s.ready(client)
        async with client.stream("POST", f"{s.url}/v1/chat/completions", json=body) as response:
            chunks = response.aiter_raw()
            received += await anext(chunks)
            pid = await fake.started("tunnel")
            began = s.signal_like_systemd(pid)
            if response_finishes:
                await asyncio.sleep(1)
                (fake.root / "stream_stop").touch()
                async for chunk in chunks:
                    received += chunk
                assert b"[DONE]" in received
            else:
                try:
                    async for chunk in chunks:
                        received += chunk
                except httpx.HTTPError:
                    pass
                assert b"[DONE]" not in received
                assert 2.5 <= time.monotonic() - began <= 5
        await s.exited_within(began, 6 if response_finishes else 9)
    assert fake.leaked == []
    assert not is_alive(pid)


async def test_service_start_failure_has_a_nonzero_exit_code(fake, service):
    first = service(graceful=1, total=10)
    async with httpx.AsyncClient() as client:
        await first.ready(client)
    port = first.url.rsplit(":", 1)[1]
    second = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "colab_serve.cli", "serve", "--port", port],
        cwd=fake.root / "cwd",
        env={"PATH": os.environ["PATH"], "COLAB_SERVE_COLAB_BINARY": str(fake.colab)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=20,
    )
    assert second.returncode not in (0, None)
