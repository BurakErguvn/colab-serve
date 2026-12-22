"""Session records, listing and tunnel ports of the CLI backend, with fake tools.

A session is ours only if this program recorded it and no living process holds
that record.
"""

from __future__ import annotations

import asyncio
import logging
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

import colab_serve.colab_driver as driver_module
from colab_serve.colab_driver import (
    ColabCLIBackend,
    ColabDriverError,
    OrphanedSession,
    QuotaUnavailableError,
)
from colab_serve.config import Settings
from tests.spec.fake_scripts import (
    free_port,
    hold,
    leftover_sessions,
    read_calls,
    release,
    render_ssh,
    wait_record,
)
from tests.spec.orphan_scripts import (
    driver_options,
    end_process,
    kill_leftovers,
    owner,
    render_colab,
)


class Rig:
    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.workdir = tmp_path / "fake"
        render_colab(self.workdir)
        self.state = tmp_path / "state"
        self.options = driver_options(self.workdir, tmp_path)
        self.owners = []

    def settings(self, **changes) -> Settings:
        return Settings(_env_file=None, **{**self.options, **changes})

    def backend(self, **changes) -> ColabCLIBackend:
        return ColabCLIBackend(self.settings(**changes))

    def owner(self, name: str, stage: str = "ready", **changes):
        proc = owner({**self.options, **changes}, name, stage=stage)
        self.owners.append(proc)
        return proc

    def files(self) -> list[Path]:
        return [p for p in self.state.rglob("*") if p.is_file()]

    def stops(self) -> list[dict]:
        return [r for r in read_calls(self.workdir) if r["cmd"] == "stop"]

    def close(self) -> None:
        for proc in self.owners:
            end_process(proc)
        kill_leftovers(self.workdir)


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    yield r
    r.close()


async def listed(backend) -> list[OrphanedSession]:
    return await asyncio.wait_for(backend.list_sessions(), 30)


async def names(backend) -> list[str]:
    return [s.session_name for s in await listed(backend)]


async def create(backend, name: str) -> None:
    await asyncio.wait_for(backend.create_session(name, "L4", False), 15)


async def stop(backend, name: str) -> None:
    await asyncio.wait_for(backend.stop_session(name), 15)


# --------------------------------------------------------------------------- AC-18

async def test_ac18_the_default_state_folder_is_under_the_home_folder(rig, tmp_path):
    """The default record folder expands to the user's home folder."""
    home = Path(os.environ["HOME"])
    assert home.is_relative_to(tmp_path), "the test must not use the real home folder"
    options = {k: v for k, v in rig.options.items() if k != "state_dir"}
    backend = ColabCLIBackend(Settings(_env_file=None, **options))
    await create(backend, "s1")
    folder = home / ".local" / "state" / "colab-serve"
    assert [p for p in folder.rglob("*") if p.is_file() and "s1" in p.name]
    await stop(backend, "s1")


# --------------------------------------------------------------------------- AC-19

async def test_ac19_a_dead_owners_session_is_recovered_from_its_record(rig):
    """A finished session of a dead process is returned once, with its recorded details."""
    before = time.time()
    rig.owner("s1")
    backend = rig.backend()
    found = await listed(backend)
    after = time.time()
    assert len(found) == 1
    session = found[0]
    assert isinstance(session, OrphanedSession)
    assert session.session_name == "s1"
    assert session.tier.name == "L4"
    assert session.bootstrap.gpu_name == "Fake L4"
    assert session.bootstrap.parallel_slots == 3
    assert session.bootstrap.total_ctx == 99000
    assert before <= session.started_at <= after
    assert await listed(backend) == []


async def test_ac19_the_record_exists_before_colab_new_finishes(rig):
    """The session is recorded before `colab new` runs, so a half opened one is not lost."""
    backend = rig.backend()
    hold(rig.workdir, "new")
    task = asyncio.ensure_future(backend.create_session("s1", "L4", False))
    try:
        await wait_record(rig.workdir, "new")
        assert [p for p in rig.files() if "s1" in p.name]
        release(rig.workdir, "new")
        await asyncio.wait_for(task, 15)
    finally:
        task.cancel()
        await asyncio.wait([task], timeout=5)


# --------------------------------------------------------------------------- AC-20

async def test_ac20_only_our_own_dead_sessions_are_returned(rig):
    """Sessions that are manual, unnamed, or held by a living process are left alone."""
    alive = rig.owner("alive1", stage="alive")
    rig.owner("dead1")
    (rig.workdir / "server" / "cserve-l4-abcdef").touch()
    (rig.workdir / "known" / "cserve-l4-abcdef").touch()
    rig.owner("lost1")
    (rig.workdir / "known" / "lost1").unlink()
    backend = rig.backend()
    await create(backend, "mine")

    assert await names(backend) == ["dead1"]
    assert await names(rig.backend()) == []
    end_process(alive)
    assert await names(backend) == ["alive1"]
    assert rig.stops() == []


# --------------------------------------------------------------------------- AC-21

def assert_unsuitable(found: list[OrphanedSession]) -> None:
    assert [s.session_name for s in found] == ["s1"]
    assert found[0].tier is None
    assert found[0].bootstrap is None
    assert found[0].started_at is None


@pytest.mark.parametrize("changes", [
    dict(preset="gpt-oss-20b"),
    dict(default_quant="Q8_0"),
    dict(hf_repo="a/b", model_id="devstral-small", upstream_model_alias="devstral-small"),
    dict(remote_port=19999),
], ids=["preset", "quant", "repo", "port"])
async def test_ac21_changed_model_settings_make_the_session_unsuitable(rig, changes):
    """A session opened with other server settings is returned without details."""
    rig.owner("s1")
    assert_unsuitable(await listed(rig.backend(**changes)))


async def test_ac21_a_changed_server_script_makes_the_session_unsuitable(rig, monkeypatch):
    """A session opened by another version of the server script is returned without details."""
    rig.owner("s1")
    original = driver_module.render_bootstrap_script
    monkeypatch.setattr(driver_module, "render_bootstrap_script",
                        lambda: original() + "\n# changed\n")
    assert_unsuitable(await listed(rig.backend()))


async def test_ac21_an_unfinished_setup_is_unsuitable(rig):
    """A session whose owner died before the setup finished is returned without details."""
    rig.owner("s1", stage="created")
    assert_unsuitable(await listed(rig.backend()))


async def test_ac21_an_unreadable_record_is_unsuitable(rig):
    """A damaged record still marks the session as ours, but without details."""
    rig.owner("s1")
    records = [p for p in rig.files() if "s1" in p.name]
    assert records
    for path in records:
        path.write_text('{"a')
    assert_unsuitable(await listed(rig.backend()))


def tier_table(rig) -> dict:
    """The configured GPU tiers in the form the `gpu_tiers` setting accepts."""
    return {name: t.model_dump() for name, t in rig.settings().gpu_tiers.items()}


@pytest.mark.parametrize("field,value", [("high_mem", True), ("colab_gpu", "T4")])
async def test_ac21_another_machine_for_the_tier_makes_the_session_unsuitable(rig, field, value):
    """The same tier name pointing at another machine no longer matches the session."""
    rig.owner("s1")
    table = tier_table(rig)
    assert table["L4"][field] != value
    table["L4"][field] = value
    assert_unsuitable(await listed(rig.backend(gpu_tiers=table)))


async def test_ac21_the_same_tier_table_given_explicitly_keeps_the_session_suitable(rig):
    """Spelling out the unchanged GPU tiers does not change what would be opened."""
    rig.owner("s1")
    found = await listed(rig.backend(gpu_tiers=tier_table(rig)))
    assert [s.session_name for s in found] == ["s1"]
    assert found[0].tier.name == "L4"
    assert found[0].bootstrap is not None
    assert found[0].started_at is not None


async def test_ac21_unrelated_settings_keep_the_session_suitable(rig):
    """Token, idle time, name prefix and local port do not change what runs on the VM."""
    rig.owner("s1")
    found = await listed(rig.backend(
        hf_token="hf_other", idle_timeout_seconds=5, session_prefix="other",
        local_tunnel_port=free_port()))
    assert [s.session_name for s in found] == ["s1"]
    assert found[0].tier.name == "L4"
    assert found[0].bootstrap is not None
    assert found[0].started_at is not None


# --------------------------------------------------------------------------- AC-22

async def test_ac22_a_failed_stop_keeps_the_record_until_a_stop_succeeds(rig):
    """A stop that fails leaves the session orphaned; a successful one removes the record."""
    rig.owner("s1")
    backend = rig.backend()
    assert await names(backend) == ["s1"]
    (rig.workdir / "fail_stop").write_text("Traceback: 503 Not Found")
    await stop(backend, "s1")
    found = await listed(backend)
    assert [s.session_name for s in found] == ["s1"]
    assert found[0].tier.name == "L4"
    (rig.workdir / "fail_stop").unlink()
    await stop(backend, "s1")
    assert await listed(backend) == []
    assert rig.files() == []


async def test_ac22_a_cancelled_stop_keeps_the_record(rig):
    """A cancelled stop leaves the session orphaned."""
    rig.owner("s1")
    backend = rig.backend()
    assert await names(backend) == ["s1"]
    hold(rig.workdir, "stop")
    task = asyncio.ensure_future(backend.stop_session("s1"))
    await wait_record(rig.workdir, "stop")
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=5)
    assert done
    release(rig.workdir, "stop")
    assert await names(backend) == ["s1"]


async def test_ac22_a_session_the_cli_does_not_know_loses_its_record(rig):
    """A "not found" answer from `colab stop` removes the record."""
    backend = rig.backend()
    await create(backend, "s2")
    assert rig.files()
    (rig.workdir / "known" / "s2").unlink()
    await stop(backend, "s2")
    assert rig.files() == []


async def test_ac22_a_failed_colab_new_leaves_no_record(rig):
    """A `colab new` that exits with an error leaves no record behind."""
    (rig.workdir / "fail_new").write_text("quota")
    backend = rig.backend()
    with pytest.raises(QuotaUnavailableError):
        await create(backend, "s2")
    assert rig.files() == []


# --------------------------------------------------------------------------- AC-23

PRUNED = "[colab] Pruned 1 stale local session(s).\n"


async def test_ac23_the_real_listing_format_is_read(rig):
    """Session lines are parsed and notice lines around them are skipped."""
    rig.owner("s1")
    backend = rig.backend()
    (rig.workdir / "sessions_output").write_text(
        "\n[colab] Notice: hi\n" + PRUNED
        + "[s1] gpu-a100-s-kkb | Hardware: A100 | Shape: High-RAM | Variant: GPU\n")
    assert await names(backend) == ["s1"]


async def test_ac23_an_empty_server_gives_an_empty_list(rig):
    """The "no active sessions" message is a valid empty answer."""
    (rig.workdir / "sessions_output").write_text(
        PRUNED + "[colab] No active sessions found on server.\n")
    assert await listed(rig.backend()) == []


@pytest.mark.parametrize("output", ["", "s1 gpu RUNNING\n"], ids=["empty", "unknown_format"])
async def test_ac23_unreadable_output_is_an_error(rig, output):
    """Output that cannot be understood is not treated as "no sessions"."""
    (rig.workdir / "sessions_output").write_text(output)
    with pytest.raises(ColabDriverError):
        await listed(rig.backend())


async def test_ac23_a_failing_listing_command_is_an_error(rig):
    """A `colab sessions` that exits with an error raises."""
    (rig.workdir / "fail_sessions").write_text("boom")
    with pytest.raises(ColabDriverError):
        await listed(rig.backend())


# --------------------------------------------------------------------------- AC-24

async def test_ac24_an_unnamed_gpu_session_is_reported_once_and_not_stopped(rig, caplog):
    """The user is told once how to stop an unnamed GPU session; CPU ones are ignored."""
    caplog.set_level(logging.DEBUG)
    (rig.workdir / "sessions_output").write_text(
        "[?] gpu-x1 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
        "[?] m-cpu1 | Hardware: CPU | Shape: Standard | Variant: DEFAULT\n")
    backend = rig.backend()
    assert await listed(backend) == []
    assert await listed(backend) == []
    messages = [r for r in caplog.records
                if r.name.split(".")[0] == "colab_serve" and r.levelno >= logging.INFO]
    about_gpu = [r for r in messages if "gpu-x1" in r.getMessage()]
    assert len(about_gpu) == 1, [r.getMessage() for r in about_gpu]
    assert about_gpu[0].levelno == logging.INFO
    assert "colab stop -s gpu-x1" in about_gpu[0].getMessage()
    assert not [r for r in messages if "m-cpu1" in r.getMessage()]
    assert rig.stops() == []


# --------------------------------------------------------------------------- AC-25

async def test_ac25_records_are_private_and_hold_no_token(rig):
    """Record files are readable by the owner only and never contain the token."""
    rig.owner("s1", hf_token="hf_SECRET")
    files = rig.files()
    assert files
    for path in files:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name
        assert b"hf_SECRET" not in path.read_bytes(), path.name


async def test_ac25_an_unwritable_state_folder_does_not_break_the_session(rig, caplog):
    """When records cannot be written the session still opens and stops, with a warning."""
    blocker = rig.tmp_path / "blocker"
    blocker.write_text("x")
    backend = rig.backend(state_dir=str(blocker / "state"))
    tier = rig.settings().gpu_tiers["L4"]
    await create(backend, "s1")
    await asyncio.wait_for(backend.bootstrap_server("s1", tier), 30)
    assert await listed(backend) == []
    await stop(backend, "s1")
    assert leftover_sessions(rig.workdir) == []
    assert [r for r in caplog.records
            if r.name.split(".")[0] == "colab_serve" and r.levelno == logging.WARNING]


# --------------------------------------------------------------------------- AC-26

class EmptyHealth(BaseHTTPRequestHandler):
    """Another program on the port that also answers /health with 200."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


async def open_and_check(rig, name: str, port: int, record: int):
    backend = rig.backend()
    handle = await asyncio.wait_for(
        backend.open_tunnel(name, port, 18080, force=True), 20)
    try:
        assert urlsplit(handle.base_url).port == handle.local_port
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.get(f"{handle.base_url}/health", timeout=5)
        assert response.text == "ok", "the answer did not come from the new tunnel"
        argv = (await wait_record(rig.workdir, "tunnel", nth=record))["argv"]
        assert argv[argv.index("-L") + 1].split(":")[1] == str(handle.local_port)
        return handle.local_port
    finally:
        await asyncio.wait_for(handle.close(), 10)


async def test_ac26_a_busy_local_port_is_not_used(rig, monkeypatch):
    """If another process listens on the wanted port, the tunnel takes a free one."""
    bindir = rig.tmp_path / "sshbin"
    render_ssh(rig.workdir, bindir)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    server = ThreadingHTTPServer(("127.0.0.1", 0), EmptyHealth)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        busy = server.server_address[1]
        assert await open_and_check(rig, "s1", busy, record=0) != busy
        wanted = free_port()
        assert await open_and_check(rig, "s2", wanted, record=1) == wanted
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
