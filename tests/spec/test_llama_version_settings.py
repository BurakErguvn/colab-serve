"""The llama.cpp version setting, what it changes and where the running version shows up."""

from __future__ import annotations

import asyncio
import logging
import os
import plistlib
import re
import shlex
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import uvicorn
from dotenv import dotenv_values

from colab_serve import cli
from colab_serve.colab_driver import BootstrapResult
from colab_serve.config import MODEL_FIELDS, Settings
from colab_serve.scheduler import ColabRuntimeManager
from colab_serve.server import create_app
from colab_serve.service import launchd_plist_path, systemd_unit_path
from tests.spec.orphan_scripts import owner
from tests.spec.shutdown_support import LedgerBackend, idle_session, settings

SETTING = "COLAB_SERVE_LLAMA_CPP_VERSION"
PLATFORMS = ["linux", "darwin"]
BAD_VALUES = ["latest", "13689", "B13689", "v1.2.0", "b", "b13689; reboot", "b\uff11"]
PRESET_FLAGS = [(), ("--preset", "glm-4.7-flash")]


class ServerStarted(Exception):
    pass


@pytest.fixture
def no_outside(monkeypatch):
    """No server is started, no request leaves and no service manager is called."""
    started = []

    def create_app_stub(*args, **kwargs):
        given = kwargs["settings"] if "settings" in kwargs else args[0]
        started.append(given)
        raise ServerStarted(given)

    def answer(url, *args, **kwargs):
        return httpx.Response(200, json={}, request=httpx.Request("GET", url))

    def refuse(self, request):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(cli, "create_app", create_app_stub)
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets=None: started.append(self))
    monkeypatch.setattr(httpx, "get", answer)
    monkeypatch.setattr(httpx, "post", answer)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(subprocess, "run",
                        lambda command, *a, **k: subprocess.CompletedProcess(command, 0, "", ""))
    return started


def served(*argv: str) -> Settings:
    """The settings that `serve` would start with."""
    with pytest.raises(ServerStarted) as info:
        cli.main(list(argv or ["serve"]))
    return info.value.args[0]


def words(line: str) -> list[str]:
    return [w.replace("%%", "%").replace("$$", "$") for w in shlex.split(line)]


def installed_service(platform: str) -> tuple[dict[str, str], list[str]]:
    """The environment and the command line of the installed service process."""
    if platform == "darwin":
        data = plistlib.loads(launchd_plist_path().read_bytes())
        environment = dict(data.get("EnvironmentVariables", {}))
        command = data["ProgramArguments"]
    else:
        lines = [x.partition("=") for x in systemd_unit_path().read_text().splitlines()]
        environment = {}
        for key, _, value in lines:
            if key == "Environment":
                environment.update(w.split("=", 1) for w in words(value))
        for key, _, value in lines:
            if key == "EnvironmentFile":
                environment.update(dotenv_values(value.removeprefix("-")))
        (start,) = [value for key, _, value in lines if key == "ExecStart"]
        command = words(start)
    before = command[:command.index(sys.executable)]
    environment.update(w.split("=", 1) for w in before if re.match(r"[A-Z_]+=", w))
    return environment, command[command.index("serve"):]


def service_settings(monkeypatch, platform: str, *flags: str) -> Settings:
    """Install the service and return the settings that it would run with."""
    monkeypatch.setattr(sys, "platform", platform)
    assert cli.main(["service", "install", *flags]) == 0
    environment, argv = installed_service(platform)
    with monkeypatch.context() as context:
        for name in list(os.environ):
            if name.startswith("COLAB_SERVE_"):
                context.delenv(name)
        for name, value in environment.items():
            if name.startswith("COLAB_SERVE_"):
                context.setenv(name, value)
        return served(*argv)


def write_dotenv(value: str) -> None:
    Path(".env").write_text(f"{SETTING}={value}\n")


# --------------------------------------------------------------------------- AC-8

@pytest.mark.parametrize("value", BAD_VALUES)
def test_ac8_settings_refuse_a_wrong_format(monkeypatch, value):
    """Only `b` followed by the digits 0-9 is a version; the error shows name, value and example."""
    monkeypatch.setenv(SETTING, value)
    with pytest.raises(ValueError) as info:
        Settings(_env_file=None)
    for text in (SETTING, value, "b13689"):
        assert text in str(info.value), str(info.value)


@pytest.mark.parametrize("value", BAD_VALUES)
@pytest.mark.parametrize("command", [
    ("serve", None), ("plan", None), ("install", "linux"), ("install", "darwin"),
], ids=["serve", "plan", "install-linux", "install-darwin"])
def test_ac8_commands_that_need_the_model_exit_with_1(
        no_outside, monkeypatch, capsys, command, value):
    """A wrong value stops the command before a server or a service exists."""
    name, platform = command
    argv = [name]
    if name == "install":
        monkeypatch.setattr(sys, "platform", platform)
        argv = ["service", "install"]
    monkeypatch.setenv(SETTING, value)

    assert cli.main(argv) == 1

    error = capsys.readouterr().err
    for text in (SETTING, value, "b13689"):
        assert text in error, error
    assert no_outside == []
    assert not systemd_unit_path().exists()
    assert not launchd_plist_path().exists()


@pytest.mark.parametrize("value", BAD_VALUES)
@pytest.mark.parametrize("command", ["status", "stop"])
def test_ac8_status_and_stop_still_work(no_outside, monkeypatch, capsys, command, value):
    """Commands that do not need the model ignore a wrong value."""
    monkeypatch.setenv(SETTING, value)

    assert cli.main([command]) == 0

    output = capsys.readouterr()
    assert output.err == ""
    assert "llama_cpp" not in (output.out + output.err).lower()


@pytest.mark.parametrize("value,expected", [
    (" b13000 ", "b13000"), ("", None), (" ", None), (None, None),
], ids=["spaces-around", "empty", "blank", "unset"])
def test_ac8_surrounding_space_is_dropped_and_blank_means_newest(monkeypatch, value, expected):
    """The value is trimmed; an empty or missing one means the newest release."""
    if value is not None:
        monkeypatch.setenv(SETTING, value)
    assert Settings(_env_file=None).llama_cpp_version == expected


# --------------------------------------------------------------------------- AC-9

def test_ac9_the_version_is_one_of_the_model_fields():
    """The setting follows the same source rules as the other model settings."""
    assert "llama_cpp_version" in MODEL_FIELDS


@pytest.mark.parametrize("flags", PRESET_FLAGS, ids=["no-flag", "preset"])
@pytest.mark.parametrize("source", ["environment", "dotenv", "linux", "darwin"])
def test_ac9_every_source_reaches_serve(no_outside, monkeypatch, source, flags):
    """The environment, `.env` and the installed service all deliver the value."""
    if source == "dotenv":
        write_dotenv("b13000")
    else:
        monkeypatch.setenv(SETTING, "b13000")

    if source in PLATFORMS:
        result = service_settings(monkeypatch, source, *flags)
    else:
        result = served("serve", *flags)

    assert result.llama_cpp_version == "b13000"


@pytest.mark.parametrize("given,expected", [("b13000", "b13000"), ("", None)],
                         ids=["set", "empty"])
@pytest.mark.parametrize("source", ["serve", "linux", "darwin"])
def test_ac9_the_environment_wins_over_dotenv(
        no_outside, monkeypatch, source, given, expected):
    """A variable, even an empty one, hides the value in `.env`."""
    write_dotenv("b13001")
    monkeypatch.setenv(SETTING, given)

    if source in PLATFORMS:
        result = service_settings(monkeypatch, source)
    else:
        result = served("serve")

    assert result.llama_cpp_version == expected


# --------------------------------------------------------------------------- AC-10

def versioned(version: str | None) -> dict:
    return {} if version is None else {"llama_cpp_version": version}


@pytest.mark.parametrize("opened,now,suitable", [
    (None, None, True),
    ("b13000", "b13000", True),
    (None, "b13000", False),
    ("b13000", None, False),
    ("b13000", "b13001", False),
], ids=["unset", "same", "added", "removed", "changed"])
async def test_ac10_the_version_reaches_the_vm_and_a_change_drops_the_session(
        rig, opened, now, suitable):
    """The VM gets the variable only if set; a session of another setting is not taken over."""
    rig.owners.append(owner({**rig.options, **versioned(opened)}, "s1"))

    calls = rig.calls("ssh")
    assert calls, "the setup did not run `colab ssh`"
    command = " ".join(arg for call in calls for arg in call["argv"])
    if opened is None:
        assert "LLAMA_CPP_VERSION" not in command
    else:
        assert f"LLAMA_CPP_VERSION={opened}" in command

    found = await asyncio.wait_for(rig.backend(**versioned(now)).list_sessions(), 30)

    assert [s.session_name for s in found] == ["s1"]
    if suitable:
        assert found[0].tier is not None
        assert found[0].bootstrap is not None
    else:
        assert found[0].tier is None
        assert found[0].bootstrap is None


# --------------------------------------------------------------------------- AC-12

class VersionBackend(LedgerBackend):
    """A backend whose setup reports that llama.cpp b11982 was installed."""

    async def bootstrap_server(self, session_name, tier):
        await self._step("bootstrap", session_name)
        return BootstrapResult(
            gpu_name=tier.colab_gpu, vram_mib=1, ram_mib=1, cuda_major=12, quant=tier.quant,
            parallel_slots=tier.parallel_slots, total_ctx=tier.total_ctx,
            offload_engram_cpu=False, download_sec=0.0, load_sec=0.0,
            llama_cpp_version="b11982")


@pytest.mark.parametrize("setting", [None, "b13000"], ids=["no-setting", "other-setting"])
async def test_ac12_status_log_and_history_show_the_installed_version(env, caplog, setting):
    """The version that runs is shown, not the one in the settings."""
    caplog.set_level(logging.DEBUG, logger="colab_serve")
    b = VersionBackend()
    given = {} if setting is None else {"llama_cpp_version": setting}
    m = ColabRuntimeManager(settings(**given), b)
    env.pairs.append((b, m))

    await idle_session(m)

    assert m.get_status()["active_session"]["llama_cpp_version"] == "b11982"
    ready = [r.getMessage() for r in caplog.records
             if r.name.split(".")[0] == "colab_serve" and "READY" in r.getMessage()]
    assert any("b11982" in line for line in ready), ready
    await asyncio.wait_for(m.shutdown(), 5)
    assert m.get_status()["history"][0]["llama_cpp_version"] == "b11982"


async def test_ac12_admin_status_shows_the_installed_version():
    """`/admin/status` reports the version of the active session."""
    app = create_app(settings(), VersionBackend())
    async with asyncio.timeout(15):
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                assert (await client.post("/admin/prewarm", json={})).status_code == 200
                status = (await client.get("/admin/status")).json()

    assert status["active_session"]["llama_cpp_version"] == "b11982"


def report_version(rig, version: str) -> None:
    """Make the setup of the fake `colab` report an installed llama.cpp version."""
    text = rig.colab.read_text()
    assert "total_ctx=99000" in text
    rig.colab.write_text(text.replace(
        "total_ctx=99000", f'total_ctx=99000, llama_cpp_version="{version}"'))


@pytest.mark.parametrize("reported", [None, "b11982"], ids=["absent", "reported"])
async def test_ac12_the_driver_passes_on_what_the_setup_reports(rig, reported):
    """The result has the reported version, and none when the line has no such field."""
    if reported:
        report_version(rig, reported)
    backend = rig.backend(llama_cpp_version="b13000")
    await rig.create(backend)

    result = await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier("L4")), 30)

    assert result.llama_cpp_version == reported


async def test_ac12_a_recovered_session_keeps_its_installed_version(rig):
    """A session taken over after a restart still shows what was installed on it."""
    report_version(rig, "b11982")
    rig.owner("s1")

    (found,) = await asyncio.wait_for(rig.backend().list_sessions(), 30)

    assert found.bootstrap.llama_cpp_version == "b11982"
