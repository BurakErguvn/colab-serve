"""Which Google Cloud project the Colab API requests name, and what happens without one."""

from __future__ import annotations

import asyncio
import logging

import pytest

import colab_serve.cli as cli
from colab_serve.colab_driver import ColabDriverError, QuotaUnavailableError
from colab_serve.config import Settings
from tests.spec.api_support import (
    PROJECT_ENV,
    SETUP_TEXTS,
    WAIT,
    ops,
    our_records,
    read_api,
    session_entries,
)
from tests.spec.fake_scripts import free_port

UNUSABLE = {
    "unset": None,
    "empty": "",
    "blank": "  ",
    "display-name": "My Project",
    "newline": "a\nb",
}


def use_project(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(PROJECT_ENV, raising=False)
    else:
        monkeypatch.setenv(PROJECT_ENV, value)


# --------------------------------------------------------------------------- AC-1

@pytest.mark.parametrize("value,sent", [
    ("  my-proj-1 ", "my-proj-1"),
    ("example.com:proj", "example.com:proj"),
], ids=["surrounding-spaces", "domain-scoped"])
async def test_ac1_the_configured_project_is_sent_with_the_requests(
        rig, monkeypatch, value, sent):
    """The project is read without surrounding spaces; `domain:project` ids are accepted."""
    use_project(monkeypatch, value)
    await rig.create(rig.backend())
    requests = read_api(rig.workdir)
    assert requests
    assert {r["headers"].get("x-goog-user-project") for r in requests} == {sent}


def test_ac1_only_the_colab_serve_variable_names_a_project(monkeypatch):
    """`GOOGLE_CLOUD_PROJECT` of other work is never picked up."""
    monkeypatch.delenv(PROJECT_ENV)
    assert Settings(_env_file=None).google_cloud_project is None
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "another-project")
    assert Settings(_env_file=None).google_cloud_project is None


# --------------------------------------------------------------------------- AC-2

@pytest.mark.parametrize("value", UNUSABLE.values(), ids=UNUSABLE.keys())
async def test_ac2_without_a_usable_project_nothing_is_started(
        checked_rig, monkeypatch, caplog, value):
    """Create, list and tunnel explain the setup; no process, request or record is made."""
    rig = checked_rig
    use_project(monkeypatch, value)
    backend = rig.backend()
    operations = [
        lambda: backend.create_session("s1", "L4", False),
        lambda: backend.list_sessions(),
        lambda: backend.open_tunnel("s1", free_port(), 18080),
    ]
    for operation in operations:
        with pytest.raises(ColabDriverError) as info:
            await asyncio.wait_for(operation(), WAIT)
        assert not isinstance(info.value, QuotaUnavailableError)
        message = str(info.value)
        for text in SETUP_TEXTS:
            assert text in message
        if value and value.strip():
            assert value not in message, "an invalid value is repeated"

    caplog.clear()
    await asyncio.wait_for(backend.stop_session("s1"), WAIT)
    assert [r for r in our_records(caplog, logging.WARNING) if r.levelno == logging.WARNING]

    assert not (rig.workdir / "api.jsonl").exists()
    assert not (rig.workdir / "calls.jsonl").exists()
    assert not (rig.workdir / "tunnels.jsonl").exists()
    assert rig.state_files() == []


async def test_ac2_stop_without_a_project_keeps_the_record(rig, monkeypatch, caplog):
    """A stop that cannot reach the API leaves the record of the session in place."""
    rig.owner("s1")
    records = sorted(rig.state_files())
    assert records
    requests = len(read_api(rig.workdir))
    monkeypatch.delenv(PROJECT_ENV)

    await asyncio.wait_for(rig.backend().stop_session("s1"), WAIT)

    assert sorted(rig.state_files()) == records
    assert "s1" in session_entries()
    assert len(read_api(rig.workdir)) == requests
    assert ops(rig.workdir, "delete") == 0
    assert our_records(caplog, logging.WARNING)


async def test_ac2_a_missing_colab_tool_is_reported_first(rig, monkeypatch, tmp_path):
    """Without the `colab` tool the usual FileNotFoundError comes before the project message."""
    monkeypatch.delenv(PROJECT_ENV)
    with pytest.raises(FileNotFoundError):
        backend = rig.backend(colab_binary=str(tmp_path / "no-such-colab"))
        await asyncio.wait_for(backend.create_session("s1", "L4", False), WAIT)


def test_ac2_an_invalid_project_does_not_break_other_commands(monkeypatch):
    """Settings load with an invalid project, so commands that need no GPU still work."""
    monkeypatch.setenv(PROJECT_ENV, "My Project")
    Settings(_env_file=None)
    assert cli.main(["presets"]) == 0
