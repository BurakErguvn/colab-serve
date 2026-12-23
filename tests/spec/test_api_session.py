"""Tunnel, stop and listing of API machines, with an `ssh` that checks the record first."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone

import pytest

from colab_serve.colab_driver import ColabDriverError, TunnelHandle
from tests.spec.api_support import (
    COLAB_URL,
    WAIT,
    ops,
    our_records,
    requests_of,
    servers,
    session_entries,
    session_file,
    tunnels,
)
from tests.spec.fake_scripts import free_port


async def tunnel_entry(rig, backend, force: bool = False) -> dict:
    """Open a tunnel, close it, and return the record `ssh` saw when it started."""
    handle = await asyncio.wait_for(
        backend.open_tunnel("s1", free_port(), 18080, force=force), 20)
    await asyncio.wait_for(handle.close(), WAIT)
    return tunnels(rig.workdir)[-1]["entry"]


async def listed_names(backend) -> list[str]:
    found = await asyncio.wait_for(backend.list_sessions(), WAIT)
    return sorted(s.session_name for s in found)


async def stop(backend, name: str = "s1", tunnel=None) -> None:
    await asyncio.wait_for(backend.stop_session(name, tunnel), WAIT)


# --------------------------------------------------------------------------- AC-19

def delete_session_file() -> None:
    session_file().unlink()


def expire_record() -> None:
    entries = session_entries()
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    entries["s1"]["token_expires_at"] = past.isoformat()
    session_file().write_text(json.dumps(entries))


@pytest.mark.parametrize("preparation", [
    None, delete_session_file, expire_record, "short-lived-tokens",
], ids=["fresh", "record-deleted", "record-expired", "short-lived-tokens"])
async def test_ac19_every_tunnel_starts_with_a_fresh_token(checked_rig, preparation):
    """Each open fetches new connection details, whatever happened to the record."""
    rig = checked_rig
    if preparation == "short-lived-tokens":
        rig.write("token_ttl", "60")
    backend = rig.backend()
    await rig.create(backend)
    created = session_entries()["s1"]["token"]
    if callable(preparation):
        preparation()

    first = await tunnel_entry(rig, backend)
    assert first["token"] != created
    second = await tunnel_entry(rig, backend, force=True)
    assert second["token"] not in (created, first["token"])


# --------------------------------------------------------------------------- AC-20

@pytest.mark.parametrize("break_it", [
    lambda rig: rig.drop_server("s1"),
    lambda rig: rig.fault("get", http=500),
    lambda rig: rig.fault("get", **{"raise": "x"}),
], ids=["machine-gone", "500", "network"])
async def test_ac20_a_failed_refresh_never_starts_ssh(checked_rig, break_it):
    """Without fresh details `ssh` is not started, as it could create a CPU machine."""
    rig = checked_rig
    backend = rig.backend()
    await rig.create(backend)
    break_it(rig)
    with pytest.raises(ColabDriverError):
        await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 10)
    assert not (rig.workdir / "tunnels.jsonl").exists()
    assert rig.calls("tunnel") == []
    assert rig.calls("legacy_new") == []


# --------------------------------------------------------------------------- AC-21

def assert_gone(rig) -> None:
    assert servers(rig.workdir) == []
    assert rig.state_files() == []
    assert "s1" not in session_entries()


async def test_ac21_stop_deletes_the_machine_and_both_records(rig):
    """A stop sends DELETE with allowMissing and removes our record and the tool's."""
    backend = rig.backend()
    await rig.create(backend)
    await stop(backend)
    (request,) = requests_of(rig.workdir, "delete")
    assert request["name"] == "s1"
    assert str(request["query"].get("allowMissing")).lower() == "true"
    assert_gone(rig)


async def test_ac21_the_tunnel_is_closed_before_the_delete(rig):
    """The open tunnel is closed first, then the machine is deleted."""
    backend = rig.backend()
    await rig.create(backend)
    deletes_at_close = []

    class Recording(TunnelHandle):
        async def close(self):
            deletes_at_close.append(ops(rig.workdir, "delete"))

    await stop(backend, tunnel=Recording(
        local_port=1, remote_port=2, base_url="http://127.0.0.1:1"))
    assert deletes_at_close == [0]
    assert ops(rig.workdir, "delete") == 1


@pytest.mark.parametrize("break_it", [
    lambda rig: rig.drop_server("s1"),
    lambda rig: rig.fault("delete", http=404, after=True),
], ids=["machine-already-gone", "404"])
async def test_ac21_a_machine_that_is_already_gone_counts_as_stopped(rig, break_it):
    """200 and 404 both mean that there is no machine any more."""
    backend = rig.backend()
    await rig.create(backend)
    break_it(rig)
    await stop(backend)
    assert_gone(rig)


@pytest.mark.parametrize("fault", [{"http": 500}, {"raise": "x"}], ids=["500", "network"])
async def test_ac21_a_failed_delete_warns_and_keeps_the_record(rig, caplog, fault):
    """A failed stop raises nothing, and the session can still be found and stopped."""
    backend = rig.backend()
    await rig.create(backend)
    rig.fault("delete", **fault)
    caplog.clear()
    await stop(backend)
    assert our_records(caplog, logging.WARNING)
    assert rig.state_files()
    assert await listed_names(backend) == ["s1"]


# --------------------------------------------------------------------------- AC-22

async def test_ac22_no_machines_gives_an_empty_list(rig):
    """An answer without a `runtimes` field is an empty list."""
    assert await listed_names(rig.backend()) == []


async def test_ac22_our_dead_sessions_are_found_by_their_names(rig):
    """A session is found even if the tool forgot it; a manual one is not ours."""
    rig.owner("dead1")
    rig.owner("lost1")
    (rig.workdir / "known" / "lost1").unlink()
    entries = session_entries()
    del entries["lost1"]
    session_file().write_text(json.dumps(entries))
    rig.add_server("cserve-l4-abcdef")

    assert await listed_names(rig.backend()) == ["dead1", "lost1"]


@pytest.mark.parametrize("fault", [
    {"http": 500},
    {"http": 200, "body": "<html>"},
    {"http": 200, "body": {"runtimes": 5}},
    {"raise": "x"},
], ids=["500", "not-json", "wrong-shape", "network"])
async def test_ac22_a_failed_or_unreadable_listing_is_an_error(rig, fault):
    """A listing that cannot be trusted is not treated as "no machines"."""
    rig.fault("list", **fault)
    with pytest.raises(ColabDriverError):
        await asyncio.wait_for(rig.backend().list_sessions(), WAIT)


# --------------------------------------------------------------------------- AC-23

async def test_ac23_a_machine_we_did_not_create_is_reported_once_and_left_alone(rig, caplog):
    """An unknown GPU machine gets one INFO line with the Colab address; CPU ones none."""
    caplog.set_level(logging.DEBUG)
    rig.add_server("nb1")
    rig.add_server("cpu1", variant="VARIANT_CPU", accelerator="NONE")
    backend = rig.backend()
    assert await listed_names(backend) == []
    assert await listed_names(backend) == []
    messages = our_records(caplog, logging.INFO)
    about = [r for r in messages if "nb1" in r.getMessage()]
    assert len(about) == 1, [r.getMessage() for r in about]
    assert about[0].levelno == logging.INFO
    assert COLAB_URL in about[0].getMessage()
    assert not [r for r in messages if "cpu1" in r.getMessage()]
    assert ops(rig.workdir, "delete") == 0
    assert servers(rig.workdir) == ["cpu1", "nb1"]


# --------------------------------------------------------------------------- AC-24

async def test_ac24_no_command_uses_the_old_api(checked_rig):
    """A whole session never runs `colab new`, `colab stop -s` or `colab sessions`."""
    rig = checked_rig
    backend = rig.backend()
    await rig.create(backend)
    await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier()), 30)
    handle = await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 20)
    await asyncio.wait_for(backend.list_sessions(), WAIT)
    await asyncio.wait_for(backend.get_usage(), WAIT)
    await stop(backend, tunnel=handle)

    commands = {r["cmd"] for r in rig.calls()}
    assert not {c for c in commands if c.startswith("legacy_")}
    assert {"new", "upload", "ssh", "tunnel", "sessions", "usage", "stop"} <= commands
