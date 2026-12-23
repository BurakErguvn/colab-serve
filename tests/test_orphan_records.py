"""Session records with real processes: which sessions are ours, and which are still managed.

Every test uses fake `colab` and `ssh` commands; no Colab session is ever opened.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import colab_serve.colab_driver as colab_driver
import colab_serve.session_records as session_records
from colab_serve.colab_driver import (
    AuthRequiredError,
    ColabCLIBackend,
    ColabDriverError,
    QuotaUnavailableError,
)
from colab_serve.config import Settings
from tests.api_fakes import PROJECT
from tests.orphan_fakes import OrphanCommands
from tests.shutdown_fakes import free_port, is_alive


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", PROJECT)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    commands = OrphanCommands(tmp_path)
    monkeypatch.setenv("PATH", f"{commands.ssh_dir}{os.pathsep}{os.environ['PATH']}")
    yield commands
    commands.kill_all()


def make_backend(fake: OrphanCommands, **overrides: Any) -> ColabCLIBackend:
    return ColabCLIBackend(Settings(_env_file=None, **{**fake.options, **overrides}))


async def found(backend: ColabCLIBackend) -> list[str]:
    return [orphan.session_name for orphan in await backend.list_sessions()]


# --- Which sessions are orphaned ------------------------------------------------------------


async def test_session_of_a_dead_process_is_returned_once(fake):
    before = time.time()
    fake.run_owner("s1")
    backend = make_backend(fake)
    (orphan,) = await backend.list_sessions()
    assert orphan.session_name == "s1"
    assert orphan.tier is not None and orphan.tier.name == "L4"
    assert orphan.bootstrap is not None
    assert (orphan.bootstrap.gpu_name, orphan.bootstrap.parallel_slots) == ("Fake L4", 3)
    assert orphan.started_at is not None and before < orphan.started_at < time.time()
    assert await backend.list_sessions() == []


async def test_sessions_of_others_are_left_alone(fake):
    owner = fake.run_owner("alive", "alive")
    fake.run_owner("dead")
    fake.run_owner("unnamed")
    sessions_file = Path(os.environ["HOME"]) / ".config" / "colab-cli" / "sessions.json"
    sessions = json.loads(sessions_file.read_text())
    del sessions["unnamed"]  # `colab sessions` does this if the old API does not know the VM
    assert "dead" in sessions
    sessions_file.write_text(json.dumps(sessions))
    fake.add_vm("cserve-l4-abcdef")  # looks like ours, but has no record
    backend = make_backend(fake)
    await backend.create_session("mine", "L4", False)
    try:
        assert await found(backend) == ["dead", "unnamed"]
        assert await found(make_backend(fake)) == []
        owner.kill()
        owner.wait()
        assert await found(backend) == ["alive"]
    finally:
        owner.kill()
        owner.communicate()
    assert fake.pids("stop") == []


async def test_two_processes_never_get_the_same_session(fake):
    names = {f"s{i}" for i in range(4)}
    for name in names:
        fake.run_owner(name)
    script = (
        "import asyncio, json, sys\n"
        "from colab_serve.colab_driver import ColabCLIBackend\n"
        "from colab_serve.config import Settings\n"
        "backend = ColabCLIBackend(Settings(_env_file=None, **json.loads(sys.argv[1])))\n"
        "found = asyncio.run(backend.list_sessions())\n"
        "print(json.dumps([o.session_name for o in found]), flush=True)\n"
        "sys.stdin.read()\n"
    )
    fake.hold("sessions")
    searches = [
        subprocess.Popen(
            [sys.executable, "-c", script, json.dumps(fake.options)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    try:
        while len(fake.pids("sessions")) < 3:
            await asyncio.sleep(0.01)
        fake.let_go("sessions")
        results = [json.loads(s.stdout.readline()) for s in searches]  # type: ignore[union-attr]
    finally:
        for search in searches:
            search.kill()
            search.communicate()
    assert sorted(sum(results, [])) == sorted(names)


async def test_record_deleted_while_it_is_being_locked_is_not_returned(fake, monkeypatch):
    fake.run_owner("s1")
    (path,) = fake.records
    original = session_records.fcntl.flock

    def flock(fd: int, operation: int) -> None:
        path.unlink(missing_ok=True)  # its owner has just stopped the session
        original(fd, operation)

    monkeypatch.setattr(session_records.fcntl, "flock", flock)
    assert await make_backend(fake).list_sessions() == []


async def test_cancelled_search_leaves_the_sessions_to_the_next_one(fake, monkeypatch):
    fake.run_owner("s1")
    backend = make_backend(fake)
    entered, proceed = threading.Event(), threading.Event()
    original = backend._records._claim

    def slow_claim(*args: Any) -> None:
        original(*args)
        entered.set()
        proceed.wait(5)

    monkeypatch.setattr(backend._records, "_claim", slow_claim)
    search = asyncio.create_task(backend.list_sessions())
    assert await asyncio.to_thread(entered.wait, 5)
    search.cancel()
    await asyncio.sleep(0.02)
    proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await search
    assert await found(backend) == ["s1"]


async def test_blocked_disk_does_not_block_the_event_loop(fake, monkeypatch):
    backend = make_backend(fake)
    original = os.fsync

    def slow_fsync(fd: int) -> None:
        time.sleep(0.3)
        original(fd)

    monkeypatch.setattr(os, "fsync", slow_fsync)
    longest, last = 0.0, time.monotonic()
    task = asyncio.create_task(backend.create_session("s1", "L4", False))
    while not task.done():
        await asyncio.sleep(0.005)
        longest, last = max(longest, time.monotonic() - last), time.monotonic()
    await task
    assert longest < 0.2


# --- Whether an orphaned session can be reused ----------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"preset": "gpt-oss-20b"},
        {"default_quant": "Q8_0"},
        {
            "hf_repo": "a/b",
            "model_id": "devstral-small",
            "upstream_model_alias": "devstral-small",
        },
        {"remote_port": 19999},
    ],
)
async def test_session_with_other_settings_does_not_match(fake, overrides):
    fake.run_owner("s1")
    (orphan,) = await make_backend(fake, **overrides).list_sessions()
    assert orphan.session_name == "s1"
    assert (orphan.tier, orphan.bootstrap, orphan.started_at) == (None, None, None)


async def test_session_with_another_vm_script_does_not_match(fake, monkeypatch):
    fake.run_owner("s1")
    script = colab_driver.render_bootstrap_script()
    monkeypatch.setattr(colab_driver, "render_bootstrap_script", lambda: script + "# new\n")
    (orphan,) = await make_backend(fake).list_sessions()
    assert orphan.tier is None


@pytest.mark.parametrize("change", [{"colab_gpu": "A100"}, {"high_mem": True}])
async def test_session_on_another_machine_type_does_not_match(fake, change):
    fake.run_owner("s1")
    tiers = make_backend(fake)._settings.gpu_tiers
    changed = tiers["L4"].model_copy(update=change)
    assert changed != tiers["L4"]
    (orphan,) = await make_backend(fake, gpu_tiers={**tiers, "L4": changed}).list_sessions()
    assert (orphan.session_name, orphan.tier) == ("s1", None)


async def test_settings_that_do_not_reach_the_model_server_are_ignored(fake):
    fake.run_owner("s1")
    backend = make_backend(
        fake, hf_token="t", idle_timeout_seconds=5, session_prefix="x", local_tunnel_port=1234
    )
    (orphan,) = await backend.list_sessions()
    assert orphan.tier is not None


async def test_unfinished_session_does_not_match(fake):
    fake.run_owner("s1", "created")
    (orphan,) = await make_backend(fake).list_sessions()
    assert (orphan.session_name, orphan.tier) == ("s1", None)


def _without(key: str) -> Any:
    return lambda record: {k: v for k, v in record.items() if k != key}


@pytest.mark.parametrize(
    "damage",
    [
        '{"a',
        "",
        "\xff\x00",
        "[]",
        "null",
        "[" * 200_000,
        _without("tier"),
        _without("digest"),
        _without("bootstrap"),
        lambda r: {**r, "tier": ["L4"]},
        lambda r: {**r, "started_at": None},
        lambda r: {**r, "started_at": float("nan")},
        lambda r: {**r, "started_at": 10**400},
        lambda r: {**r, "bootstrap": {**r["bootstrap"], "parallel_slots": "many"}},
        lambda r: {**r, "bootstrap": _without("total_ctx")(r["bootstrap"])},
    ],
)
async def test_damaged_record_does_not_match_but_is_still_ours(fake, damage):
    fake.run_owner("s1")
    (path,) = fake.records
    text = damage if isinstance(damage, str) else json.dumps(damage(json.loads(path.read_text())))
    path.write_text(text, encoding="latin-1")
    backend = make_backend(fake)
    (orphan,) = await backend.list_sessions()
    assert (orphan.session_name, orphan.tier) == ("s1", None)
    await backend.stop_session("s1")
    assert fake.leaked == [] and fake.records == []


# --- The life of a record -------------------------------------------------------------------


async def test_failed_stop_gives_the_session_back(fake):
    fake.run_owner("s1")
    backend = make_backend(fake)
    assert await found(backend) == ["s1"]
    fake.fail("stop", "Traceback: 503 Not Found")
    await backend.stop_session("s1")
    assert await found(backend) == ["s1"]
    fake.repair("stop")
    await backend.stop_session("s1")
    assert await found(backend) == []
    assert fake.records == []


async def test_cancelled_stop_and_create_give_the_session_back(fake):
    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    fake.hold("stop")
    stopping = asyncio.create_task(backend.stop_session("s1"))
    await fake.started("stop")
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert await found(backend) == ["s1"]

    fake.hold("new")
    creating = asyncio.create_task(backend.create_session("s2", "L4", False))
    while len(fake.pids("new")) < 2:
        await asyncio.sleep(0.01)
    creating.cancel()
    with pytest.raises(asyncio.CancelledError):
        await creating
    # `colab new` may have finished just before it was killed.
    fake.add_vm("s2")
    assert await found(backend) == ["s2"]


async def test_stop_cancelled_while_closing_the_tunnel_gives_the_session_back(fake):
    class SlowTunnel(colab_driver.TunnelHandle):
        async def close(self) -> None:
            await asyncio.sleep(60)

    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    stopping = asyncio.create_task(backend.stop_session("s1", SlowTunnel(1, 1, "")))
    await asyncio.sleep(0.05)
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert await found(backend) == ["s1"]


async def test_no_record_remains_for_a_session_that_does_not_exist(fake):
    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    (fake.root / "server" / "s1").unlink()
    await backend.stop_session("s1")
    assert len(fake.pids("stop")) == 1
    assert fake.records == []

    fake.fail("new", "quota")
    with pytest.raises(QuotaUnavailableError):
        await backend.create_session("s2", "L4", False)
    (fake.root / "signed_out").touch()
    with pytest.raises(AuthRequiredError):
        await backend.create_session("s3", "L4", False)
    with pytest.raises(FileNotFoundError):
        missing = make_backend(fake, colab_binary=str(fake.root / "missing"))
        await missing.create_session("s4", "L4", False)
    assert fake.records == []


async def test_record_is_private(fake):
    fake.options["hf_token"] = "hf_SECRET"
    fake.run_owner("s1")
    (path,) = fake.records
    assert path.stat().st_mode & 0o777 == 0o600
    assert "s1" in path.name
    content = path.read_text()
    assert "Fake L4" in content and "hf_SECRET" not in content


async def test_unusable_state_directory_only_warns(fake, caplog):
    (fake.root / "file").touch()
    backend = make_backend(fake, state_dir=str(fake.root / "file" / "state"))
    await backend.create_session("s1", "L4", False)
    assert [r.levelname for r in caplog.records if "s1" in r.getMessage()] == ["WARNING"]
    await backend.bootstrap_server("s1", backend._settings.gpu_tiers["L4"])
    assert await backend.list_sessions() == []
    await backend.stop_session("s1")
    assert fake.leaked == []


# --- Answers of the Colab API ---------------------------------------------------------------


async def test_no_active_sessions(fake):
    assert await make_backend(fake).list_sessions() == []


@pytest.mark.parametrize(
    "body",
    [
        "",
        "<html>",
        [],
        {"runtimes": 5},
        {"runtimes": None},
        {"runtimes": ["runtimes/s1"]},
        {"runtimes": [{}]},
        {"runtimes": [{"name": "s1"}]},
    ],
)
async def test_unknown_output_is_an_error(fake, body):
    fake.run_owner("s1")
    (fake.root / "fault_list").write_text(json.dumps({"http": 200, "body": body}))
    with pytest.raises(ColabDriverError):
        await make_backend(fake).list_sessions()


async def test_failing_command_is_an_error(fake):
    fake.fail("sessions", "no net")
    with pytest.raises(ColabDriverError, match="503") as caught:
        await make_backend(fake).list_sessions()
    assert "no net" not in str(caught.value)


async def test_unknown_runtime_is_reported_once_and_left_alone(fake, caplog):
    caplog.set_level(logging.INFO)
    fake.add_vm("nb1")
    (fake.root / "server" / "cpu1").write_text(
        json.dumps({"variant": "VARIANT_CPU", "accelerator": "NONE"})
    )
    backend = make_backend(fake)
    assert await backend.list_sessions() == []
    assert await backend.list_sessions() == []
    (message,) = [r.getMessage() for r in caplog.records if "nb1" in r.getMessage()]
    assert "https://colab.research.google.com" in message
    assert "cpu1" not in caplog.text
    assert fake.pids("stop") == []


# --- Tunnel port ----------------------------------------------------------------------------


async def test_tunnel_avoids_a_port_that_is_in_use(fake):
    class Impostor(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Impostor)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.add_vm("s1")
    try:
        backend = make_backend(fake)
        handle = await backend.open_tunnel("s1", server.server_port, 18080, force=True)
        assert handle.local_port != server.server_port
        assert handle.base_url == f"http://127.0.0.1:{handle.local_port}"
        async with httpx.AsyncClient() as client:
            assert (await client.get(f"{handle.base_url}/health")).text == "ok"
        await handle.close()
        port = free_port()
        handle = await backend.open_tunnel("s1", port, 18080)
        assert handle.local_port == port
        await handle.close()
    finally:
        server.shutdown()
        server.server_close()


async def test_listener_on_all_addresses_is_noticed_where_bind_allows_it(fake, monkeypatch):
    class BsdSocket(socket.socket):
        def bind(self, address: Any) -> None:
            try:
                super().bind(address)
            except OSError:
                pass  # macOS lets 127.0.0.1 be bound next to a listener on 0.0.0.0

    fake.add_vm("s1")
    with socket.create_server(("0.0.0.0", 0)) as listener:
        port = listener.getsockname()[1]
        monkeypatch.setattr(
            colab_driver, "socket", SimpleNamespace(**{**vars(socket), "socket": BsdSocket})
        )
        handle = await make_backend(fake).open_tunnel("s1", port, 18080)
        assert handle.local_port != port
        await handle.close()


async def test_recently_closed_connections_do_not_make_a_port_look_used():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port)) as client:
            listener.accept()[0].close()  # closing first leaves TIME_WAIT on this port
            assert client.recv(1) == b""
    with socket.socket() as plain, pytest.raises(OSError):
        plain.bind(("127.0.0.1", port))
    assert await colab_driver._usable_local_port(port) == port


async def test_listener_that_does_not_accept_counts_as_used_without_blocking():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(0)
        port = listener.getsockname()[1]
        fillers = [socket.socket() for _ in range(4)]
        try:
            for filler in fillers:
                filler.setblocking(False)
                filler.connect_ex(("127.0.0.1", port))
            check = asyncio.create_task(colab_driver._accepts_connections(port))
            longest, last = 0.0, time.monotonic()
            while not check.done():
                await asyncio.sleep(0.005)
                longest, last = max(longest, time.monotonic() - last), time.monotonic()
            assert await check
            assert longest < 0.2
        finally:
            for filler in fillers:
                filler.close()


# --- The whole service ----------------------------------------------------------------------


@pytest.fixture
def start_service(fake):
    port, tunnel_port = free_port(), free_port()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(fake.root),
        "COLAB_SERVE_PRESET": "devstral-small",
        "COLAB_SERVE_COLAB_BINARY": str(fake.colab),
        "COLAB_SERVE_GOOGLE_CLOUD_PROJECT": PROJECT,
        "COLAB_SERVE_SSH_IDENTITY_PATH": str(fake.root / "no-key"),
        "COLAB_SERVE_STATE_DIR": str(fake.state),
        "COLAB_SERVE_LOCAL_TUNNEL_PORT": str(tunnel_port),
        "COLAB_SERVE_BURST_COALESCE_SECONDS": "0",
        "COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS": "1",
        "COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS": "12",
    }
    services: list[subprocess.Popen[bytes]] = []

    async def _start(client: httpx.AsyncClient) -> subprocess.Popen[bytes]:
        with open(fake.root / "service.log", "a") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "colab_serve.cli", "serve", "--port", str(port)],
                cwd=fake.root / "cwd",
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        services.append(process)
        for _ in range(400):
            assert process.poll() is None, (fake.root / "service.log").read_text()
            try:
                if (await client.get("/health")).status_code == 200:
                    return process
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.05)
        raise AssertionError("service did not start")

    _start.url = f"http://127.0.0.1:{port}"  # type: ignore[attr-defined]
    yield _start
    for process in services:
        process.kill()
        process.wait()


async def runtime_state(client: httpx.AsyncClient) -> str:
    return (await client.get("/health")).json()["runtime_state"]


async def test_crashed_service_reconnects_after_the_restart(fake, start_service):
    body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    (fake.root / "stream_stop").touch()
    async with httpx.AsyncClient(base_url=start_service.url, timeout=20) as client:
        first = await start_service(client)
        assert (await client.post("/admin/prewarm", json={})).status_code == 200
        first.kill()
        first.wait()
        old_tunnel = fake.pids("tunnel")[-1]
        assert is_alive(old_tunnel)

        second = await start_service(client)
        deadline = time.monotonic() + 10
        while await runtime_state(client) != "ready":
            assert time.monotonic() < deadline
            await asyncio.sleep(0.05)
        assert "[DONE]" in (await client.post("/v1/chat/completions", json=body)).text
        os.kill(old_tunnel, signal.SIGKILL)
        assert "[DONE]" in (await client.post("/v1/chat/completions", json=body)).text
        assert len(fake.pids("new")) == 1

        second.terminate()
        assert await asyncio.to_thread(second.wait, 15) in (0, -signal.SIGTERM)
    assert fake.leaked == [] and fake.records == []


async def test_service_that_crashed_while_starting_a_gpu_stops_it(fake, start_service):
    async with httpx.AsyncClient(base_url=start_service.url, timeout=20) as client:
        first = await start_service(client)
        fake.hold("ssh")
        request = asyncio.create_task(client.post("/admin/prewarm", json={}))
        await fake.started("ssh")
        first.kill()
        first.wait()
        with pytest.raises(httpx.TransportError):
            await request

        fake.hold("sessions")
        await start_service(client)  # does not wait for the search
        assert await runtime_state(client) == "stopped"
        assert len(fake.leaked) == 1
        fake.let_go("sessions")
        deadline = time.monotonic() + 10
        while fake.leaked:
            assert time.monotonic() < deadline
            await asyncio.sleep(0.05)
        assert await runtime_state(client) == "stopped"
    assert fake.pids("tunnel") == []
