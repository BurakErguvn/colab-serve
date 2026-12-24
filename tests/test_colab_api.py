"""GPUs through the official Colab API: the bridge, the driver around it and the commands.

The API and the `colab` command are fakes (see api_fakes.py); no Colab VM is ever started.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import logging
import os
import plistlib
import re
import signal
import stat
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

import colab_serve.cli as cli
from colab_serve.colab_driver import (
    AuthRequiredError,
    ColabCLIBackend,
    ColabDriverError,
    QuotaUnavailableError,
)
from colab_serve.config import Settings
from colab_serve.scheduler import ColabRuntimeManager
from colab_serve.service import render_launchd_plist, render_systemd_unit
from tests.api_fakes import PROJECT, render_checked_ssh
from tests.orphan_fakes import OrphanCommands
from tests.shutdown_fakes import LedgerBackend, free_port, is_alive, make_settings

VARIABLE = "COLAB_SERVE_GOOGLE_CLOUD_PROJECT"
ENABLE_API = "https://console.cloud.google.com/apis/library/colaboratory.googleapis.com"
SETUP_TEXTS = (VARIABLE, "https://console.cloud.google.com/projectcreate", ENABLE_API)
SECRETS = ("OAUTH-SECRET", "TOKEN-SECRET", "colab.dev", PROJECT)
FORBIDDEN = {
    "error": {
        "code": 403,
        "status": "PERMISSION_DENIED",
        "message": "Colab API has not been used in project 123456789 before",
        "details": [
            {"reason": "SERVICE_DISABLED", "metadata": {"consumer": "projects/123456789"}}
        ],
    }
}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_") and name != VARIABLE:
            monkeypatch.delenv(name)


class ApiCommands(OrphanCommands):
    def put(self, name: str, content: Any = "") -> None:
        text = content if isinstance(content, str) else json.dumps(content)
        (self.root / name).write_text(text)

    def remove(self, name: str) -> None:
        (self.root / name).unlink(missing_ok=True)

    def lines(self, file: str) -> list[dict[str, Any]]:
        path = self.root / file
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    @property
    def api(self) -> list[dict[str, Any]]:
        return self.lines("api.jsonl")

    def ops(self, op: str) -> int:
        return sum(call["op"] == op for call in self.api)

    async def polled(self) -> int:
        deadline = time.monotonic() + 10
        while not self.ops("poll"):
            assert time.monotonic() < deadline
            await asyncio.sleep(0.01)
        return self.api[-1]["pid"]

    @property
    def sessions_file(self) -> Path:
        return Path(os.environ["HOME"]) / ".config" / "colab-cli" / "sessions.json"

    @property
    def sessions(self) -> dict[str, Any]:
        return json.loads(self.sessions_file.read_text())


@pytest.fixture
def fake(tmp_path, monkeypatch):
    commands = ApiCommands(tmp_path)
    render_checked_ssh(tmp_path, tmp_path / "checked", commands.ssh_dir / "ssh")
    monkeypatch.setenv("PATH", f"{tmp_path / 'checked'}{os.pathsep}{os.environ['PATH']}")
    yield commands
    commands.kill_all()


def make_backend(fake: ApiCommands, **overrides: Any) -> ColabCLIBackend:
    return ColabCLIBackend(Settings(_env_file=None, **{**fake.options, **overrides}))


async def found(backend: ColabCLIBackend) -> list[str]:
    return [orphan.session_name for orphan in await backend.list_sessions()]


# --- The project ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        ("", None),
        ("  ", None),
        ("My Project", None),
        ("a\nb", None),
        ("  my-proj-1 ", "my-proj-1"),
        ("example.com:proj", "example.com:proj"),
    ],
)
def test_project_setting(monkeypatch, value, expected):
    monkeypatch.delenv(VARIABLE)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "not-this-one")
    if value is not None:
        monkeypatch.setenv(VARIABLE, value)
    assert Settings(_env_file=None).google_cloud_project == expected


@pytest.mark.parametrize("value", ["", "My Project"])
async def test_nothing_starts_without_a_project(fake, monkeypatch, caplog, value):
    monkeypatch.setenv(VARIABLE, value)
    backend = make_backend(fake)
    for call in (
        lambda: backend.create_session("s1", "L4", False),
        backend.list_sessions,
        lambda: backend.open_tunnel("s1", free_port(), 18080),
    ):
        with pytest.raises(ColabDriverError) as caught:
            await call()
        assert not isinstance(caught.value, QuotaUnavailableError)
        assert all(text in str(caught.value) for text in SETUP_TEXTS)
        assert "My Project" not in str(caught.value)
    await backend.stop_session("s1")
    assert "WARNING" in [r.levelname for r in caplog.records]
    assert fake.lines("calls.jsonl") == [] and fake.records == []


# --- The bridge -----------------------------------------------------------------------------


def test_bridge_fits_the_python_of_the_colab_command():
    spec = importlib.util.find_spec("colab_serve.colab_api_bridge")
    assert spec is not None and spec.origin is not None
    tree = ast.parse(Path(spec.origin).read_text(), feature_version=(3, 12))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.ClassDef):
            assert node.name.startswith("_")
    assert modules <= {*sys.stdlib_module_names, "colab_cli"}


@pytest.mark.parametrize("start", ["env", "sh", "sh-quoted"])
async def test_interpreter_of_the_colab_command_is_found(fake, monkeypatch, start):
    python = fake.root / "venv" / "bin" / "python"
    monkeypatch.setenv("PATH", f"{python.parent}{os.pathsep}{os.environ['PATH']}")
    head = {
        "env": "#!/usr/bin/env python3",
        "sh": f"#!/bin/sh\n'''exec' \"{python}\" \"$0\" \"$@\"\n' '''",
        "sh-quoted": f"#!/bin/sh\n'''exec' '{python}' \"$0\" \"$@\"\n' '''",
    }[start]
    fake.colab.write_text(head + "\n" + fake.colab.read_text().partition("\n")[2])
    await make_backend(fake).create_session("s1", "L4", False)
    assert fake.leaked == ["s1"]


@pytest.mark.parametrize("head", ["#!/bin/bash", "#!/missing/python", "\x7fELF"])
async def test_unusable_colab_command_is_reported(fake, head):
    fake.colab.write_text(head + "\n")
    with pytest.raises(ColabDriverError, match="google-colab-cli==0.8.1"):
        await make_backend(fake).create_session("s1", "L4", False)
    assert fake.records == []


@pytest.mark.parametrize(
    "file, old, new",
    [
        ("state.py", None, None),
        ("auth.py", "def get_credentials", "def other_name"),
        ("auth.py", "def with_quota_project", "def other_name"),
        ("state.py", "token_expires_at=None, ", ""),
        ("state.py", "def add", "def other_name"),
    ],
)
async def test_incompatible_colab_command_gets_no_gpu(fake, file, old, new):
    (path,) = (fake.root / "venv" / "lib").glob(f"python3*/site-packages/colab_cli/{file}")
    if old is None:
        path.unlink()
    else:
        assert old in path.read_text()
        path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ColabDriverError, match="google-colab-cli==0.8.1"):
        await make_backend(fake).create_session("s1", "L4", False)
    assert fake.api == [] and fake.leaked == [] and fake.records == []


async def test_every_request_uses_the_project_from_the_settings(fake):
    fake.put("cred_quota", "other-project")
    config = fake.root / "isolated" / "sessions.json"
    backend = make_backend(fake, colab_auth="adc", colab_config_path=str(config))
    await backend.create_session("s1", "L4", False)
    assert list(json.loads(config.read_text())) == ["s1"]
    await (await backend.open_tunnel("s1", free_port(), 18080)).close()
    await backend.list_sessions()
    await backend.stop_session("s1")
    assert {call["op"] for call in fake.api} == {"create", "poll", "get", "list", "delete"}
    assert {call["headers"]["x-goog-user-project"] for call in fake.api} == {PROJECT}
    assert {call["provider"] for call in fake.api} == {"adc"}
    assert not [c for c in fake.lines("calls.jsonl") if c["cmd"].startswith("legacy_")]


async def test_missing_sign_in_does_not_block(fake):
    fake.put("signed_out")
    with pytest.raises(AuthRequiredError):
        await asyncio.wait_for(make_backend(fake).create_session("s1", "L4", False), 10)
    assert fake.api == [] and fake.records == []


# --- Starting a GPU -------------------------------------------------------------------------


async def test_create_request(fake):
    backend = make_backend(fake)
    shapes = {
        ("L4", False): "SHAPE_STANDARD",
        ("L4", True): "SHAPE_STANDARD",
        ("A100", False): "SHAPE_STANDARD",
        ("A100", True): "SHAPE_HIGHMEM",
    }
    for i, (gpu, high_mem) in enumerate(shapes):
        await backend.create_session(f"s{i}", gpu, high_mem)
    calls = [call for call in fake.api if call["op"] == "create"]
    assert [call["query"]["runtimeId"] for call in calls] == ["s0", "s1", "s2", "s3"]
    requests = {uuid.UUID(call["query"]["requestId"]) for call in calls}
    assert len(requests) == 4 and {r.version for r in requests} == {4}
    assert [call["body"] for call in calls] == [
        {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": gpu, "shape": shape}}
        for (gpu, _), shape in shapes.items()
    ]


@pytest.mark.parametrize("ttl, minutes", [(3600, 60), (60, 10)])
@pytest.mark.parametrize("existing", [True, False])
async def test_session_file(fake, ttl, minutes, existing):
    fake.put("token_ttl", str(ttl))
    other = dict(name="other", token="t", url="u", endpoint="e", token_expires_at=None)
    if existing:
        fake.sessions_file.parent.mkdir(parents=True)
        fake.sessions_file.write_text(json.dumps({"other": other}))
        fake.sessions_file.chmod(0o644)
    await make_backend(fake).create_session("s1", "L4", False)
    assert stat.S_IMODE(fake.sessions_file.stat().st_mode) == 0o600
    if existing:
        assert other.items() <= fake.sessions["other"].items()
    entry = fake.sessions["s1"]
    assert (entry["endpoint"], entry["variant"], entry["accelerator"]) == ("s1", "GPU", "L4")
    assert entry["token"].startswith("TOKEN-SECRET-")
    left = datetime.fromisoformat(entry["token_expires_at"]) - datetime.now(timezone.utc)
    assert abs(left - timedelta(minutes=minutes)) < timedelta(minutes=1)


async def test_session_names_follow_the_rules_of_the_api(fake):
    backend = make_backend(fake)
    for name in ("My_s1", "1s", "s1-", "s1\n", "", "a" * 64):
        with pytest.raises(ColabDriverError, match="COLAB_SERVE_SESSION_PREFIX"):
            await backend.create_session(name, "L4", False)
    assert fake.api == [] and fake.records == []
    await backend.create_session("a" * 63, "L4", False)


async def test_create_waits_for_the_operation(fake):
    fake.hold("new")
    creating = asyncio.create_task(make_backend(fake).create_session("s1", "L4", False))
    await asyncio.sleep(2.5)
    fake.let_go("new")
    await asyncio.wait_for(creating, 15)
    assert 2 <= fake.ops("poll") <= 6
    assert fake.ops("create") == 1


@pytest.mark.parametrize("fault", [{"raise": "x"}, {"http": 503}, {"http": 429}])
async def test_failed_poll_is_repeated(fake, fault):
    fake.put("fault_poll", fault)
    creating = asyncio.create_task(make_backend(fake).create_session("s1", "L4", False))
    await fake.polled()
    fake.remove("fault_poll")
    await asyncio.wait_for(creating, 15)
    assert (fake.ops("create"), fake.ops("delete")) == (1, 0)


def refusal(code: int, reason: str | None = None) -> dict[str, Any]:
    details = [{"reason": reason}] if reason else []
    return {"code": code, "message": "project 123456789", "details": details}


@pytest.mark.parametrize(
    "file, content, unavailable, texts",
    [
        ("refuse", refusal(9, "NO_RUNTIMES"), True, ["NO_RUNTIMES"]),
        (
            "refuse",
            refusal(9, "TOO_MANY_ACTIVE_RUNTIMES"),
            True,
            ["TOO_MANY_ACTIVE_RUNTIMES", "https://colab.research.google.com"],
        ),
        ("refuse", refusal(9, "in project 123456789"), True, ["FAILED_PRECONDITION"]),
        ("refuse", refusal(3), True, ["INVALID_ARGUMENT"]),
        ("refuse", refusal(9, "USER_PROJECT_DENIED"), False, [VARIABLE, ENABLE_API]),
        ("refuse", refusal(8), False, ["RESOURCE_EXHAUSTED"]),
        ("refuse", refusal(6), False, ["ALREADY_EXISTS"]),
        ("refuse", refusal(7), False, ["PERMISSION_DENIED", VARIABLE, ENABLE_API]),
        ("refuse", refusal(99), False, ["99"]),
        ("fault_create", {"http": 400}, True, ["400"]),
        ("fault_create", {"http": 429}, False, ["429"]),
        ("fault_create", {"http": 409}, False, ["409"]),
        (
            "fault_create",
            {"http": 403, "body": FORBIDDEN},
            False,
            ["SERVICE_DISABLED", VARIABLE, ENABLE_API],
        ),
        (
            "fault_create",
            {"http": 400, "body": {"error": refusal(400, "CONSUMER_INVALID")}},
            False,
            ["CONSUMER_INVALID", VARIABLE, ENABLE_API],
        ),
        ("fault_create", {"http": 403, "body": "123456789"}, False, [VARIABLE, ENABLE_API]),
    ],
)
async def test_refused_gpu(fake, file, content, unavailable, texts):
    fake.put(file, content)
    with pytest.raises(ColabDriverError) as caught:
        await make_backend(fake).create_session("s1", "L4", False)
    assert isinstance(caught.value, QuotaUnavailableError) == unavailable
    assert all(text in str(caught.value) for text in ["L4", *texts])
    assert "123456789" not in str(caught.value)
    assert (fake.ops("create"), fake.ops("delete")) == (1, 0)
    assert fake.records == []


async def check_unclear_outcome(fake: ApiCommands, creating: asyncio.Future[None]) -> None:
    """The VM is deleted once, and found if it appears only after that."""
    with pytest.raises(ColabDriverError) as caught:
        await asyncio.wait_for(creating, 15)
    assert not isinstance(caught.value, QuotaUnavailableError)
    assert (fake.ops("create"), fake.ops("delete")) == (1, 1)
    assert fake.leaked == []
    for name in ("fault_create", "fault_poll", "refuse", "store_broken", "hold_new"):
        fake.remove(name)
    fake.add_vm("s1")
    backend = make_backend(fake)
    (orphan,) = await backend.list_sessions()
    assert (orphan.session_name, orphan.tier) == ("s1", None)
    await backend.stop_session("s1")
    assert fake.leaked == [] and fake.records == []


@pytest.mark.parametrize(
    "file, content",
    [
        ("fault_create", {"raise": "x", "after": True}),
        ("fault_create", {"http": 503, "after": True}),
        ("fault_create", {"http": 200, "body": "<html>", "after": True}),
        ("fault_create", {"http": 200, "body": {"name": 5}, "after": True}),
        ("fault_poll", {"http": 404}),
        ("fault_poll", {"http": 200, "body": {"done": True}}),
        ("fault_poll", {"http": 200, "body": {"done": True, "error": "x"}}),
        ("refuse", refusal(13)),
        ("store_broken", ""),
    ],
)
async def test_unclear_outcome(fake, file, content):
    fake.put(file, content)
    creating = asyncio.ensure_future(make_backend(fake).create_session("s1", "L4", False))
    await check_unclear_outcome(fake, creating)


async def test_killed_bridge(fake):
    fake.hold("new")
    creating = asyncio.ensure_future(make_backend(fake).create_session("s1", "L4", False))
    os.kill(await fake.polled(), signal.SIGKILL)
    await check_unclear_outcome(fake, creating)


async def test_allocation_timeout(fake):
    fake.hold("new")
    backend = make_backend(fake, allocation_timeout_seconds=1)
    began = time.monotonic()
    with pytest.raises(QuotaUnavailableError):
        await backend.create_session("s1", "L4", False)
    assert 1 <= time.monotonic() - began <= 10
    assert not is_alive(fake.pids("new")[0])
    assert (fake.ops("create"), fake.ops("delete")) == (1, 1)
    fake.add_vm("s1")
    assert await found(backend) == ["s1"]


async def test_cancelled_calls_leave_no_process(fake):
    backend = make_backend(fake)
    fake.hold("new")
    creating = asyncio.create_task(backend.create_session("s1", "L4", False))
    pid = await fake.polled()
    creating.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(creating, 2)
    assert not is_alive(pid) and fake.ops("delete") == 0
    fake.let_go("new")

    for command, call in (
        ("sessions", backend.list_sessions),
        ("refresh", lambda: backend.open_tunnel("s1", free_port(), 18080)),
    ):
        fake.hold(command)
        task = asyncio.ensure_future(call())
        pid = await fake.started(command)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert not is_alive(pid)
        fake.let_go(command)
    assert await found(backend) == ["s1"]


# --- Tunnel, stop and list ------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["none", "deleted", "expired", "short"])
async def test_tunnel_gets_a_fresh_token(fake, damage):
    if damage == "short":
        fake.put("token_ttl", "60")
    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    tokens = [fake.sessions["s1"]["token"]]
    if damage == "deleted":
        fake.sessions_file.unlink()
    if damage == "expired":
        entry = {**fake.sessions["s1"], "token_expires_at": "2020-01-01T00:00:00+00:00"}
        fake.sessions_file.write_text(json.dumps({"s1": entry}))
    for force in (False, True):
        handle = await backend.open_tunnel("s1", free_port(), 18080, force=force)
        await handle.close()
        tokens.append(fake.lines("tunnels.jsonl")[-1]["entry"]["token"])
    assert len(set(tokens)) == 3


@pytest.mark.parametrize("fault", [None, {"http": 400}, {"http": 500}, {"raise": "x"}])
async def test_no_tunnel_without_a_fresh_token(fake, fault):
    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    if fault is None:
        fake.remove("server/s1")
    else:
        fake.put("fault_get", fault)
    with pytest.raises(ColabDriverError) as caught:
        await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 10)
    assert not isinstance(caught.value, QuotaUnavailableError)
    assert fake.lines("tunnels.jsonl") == [] and fake.pids("tunnel") == []


@pytest.mark.parametrize("case", ["running", "gone", "not_found"])
async def test_stop(fake, case):
    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    if case == "gone":
        fake.remove("server/s1")
    if case == "not_found":
        fake.put("fault_delete", {"http": 404, "after": True})
    await backend.stop_session("s1")
    (call,) = [call for call in fake.api if call["op"] == "delete"]
    assert (call["name"], call["query"]) == ("s1", {"allowMissing": "true"})
    assert fake.leaked == [] and fake.records == [] and fake.sessions == {}


@pytest.mark.parametrize("fault", [{"http": 500}, {"http": 403}, {"raise": "x"}])
async def test_failed_stop(fake, caplog, fault):
    backend = make_backend(fake)
    await backend.create_session("s1", "L4", False)
    fake.put("fault_delete", fault)
    await backend.stop_session("s1")
    assert ["WARNING"] == [r.levelname for r in caplog.records if "s1" in r.getMessage()]
    assert await found(backend) == ["s1"]


async def test_vm_that_the_colab_command_does_not_know_is_found(fake):
    fake.run_owner("lost1")
    fake.sessions_file.unlink()
    assert await found(make_backend(fake)) == ["lost1"]


# --- Secrets --------------------------------------------------------------------------------


async def test_secrets_stay_out_of_logs_errors_and_records(fake, caplog):
    caplog.set_level(logging.DEBUG)
    backend = make_backend(fake)
    tier = backend._settings.gpu_tiers["L4"]
    texts: list[str] = []

    async def failing(call: Any) -> None:
        with pytest.raises(ColabDriverError) as caught:
            await call
        error: BaseException | None = caught.value
        while error is not None:
            texts.append(repr(error))
            error = error.__cause__ or error.__context__

    await backend.create_session("s1", "L4", False)
    await backend.bootstrap_server("s1", tier)
    handle = await backend.open_tunnel("s1", free_port(), 18080)

    everything = " ".join(SECRETS)
    error = {"message": everything, "details": [{"reason": everything, "metadata": everything}]}
    for fault in (
        {"http": 403, "body": {"error": error}},
        {"http": 500, "body": everything},
        {"raise": everything},
    ):
        for op in ("create", "get", "list", "delete"):
            fake.put(f"fault_{op}", fault)
        await failing(backend.create_session("s2", "L4", False))
        await failing(backend.open_tunnel("s1", free_port(), 18080))
        await failing(backend.list_sessions())
        await backend.stop_session("s3")
    for op in ("create", "get", "list", "delete"):
        fake.remove(f"fault_{op}")

    host = "8080-x-a.us-west4.prod.r.colab.dev"
    url = f"https://{host}/api?colab-runtime-proxy-token=TOKEN-SECRET-9&a=1"
    for command in ("upload", "ssh"):
        fake.fail(command, f"boom 404 for url: {url} host='{host}'")
        with pytest.raises(ColabDriverError, match="boom 404 .*a=1 host="):
            await backend.bootstrap_server("s1", tier)
        await failing(backend.bootstrap_server("s1", tier))
        fake.repair(command)
    await backend.list_sessions()
    await backend.stop_session("s1", handle)

    formatter = logging.Formatter()
    texts += [formatter.format(record) for record in caplog.records]
    texts += [path.read_text() for path in fake.records]
    calls = fake.api + fake.lines("calls.jsonl")
    texts += [json.dumps(call["argv"]) for call in calls if "argv" in call]
    leaks = [text for text in texts if any(secret in text for secret in SECRETS)]
    assert leaks == []


# --- Commands -------------------------------------------------------------------------------


@pytest.fixture
def commands(fake, monkeypatch):
    """Environment for the command line, with a port on which no server listens."""
    monkeypatch.chdir(fake.root / "cwd")
    monkeypatch.setenv("COLAB_SERVE_PORT", str(free_port()))
    monkeypatch.setenv("COLAB_SERVE_PRESET", "devstral-small")
    monkeypatch.setenv("COLAB_SERVE_STATE_DIR", str(fake.state))
    monkeypatch.setenv("COLAB_SERVE_COLAB_BINARY", str(fake.colab))
    monkeypatch.setenv("COLAB_SERVE_SSH_IDENTITY_PATH", str(fake.root / "no-key"))
    return fake


@pytest.mark.parametrize("case", ["works", "delete_fails", "list_fails", "no_project"])
def test_force_stop(commands, monkeypatch, capfd, case):
    commands.run_owner("dead1")
    commands.add_vm("nb1")
    if case.endswith("_fails"):
        commands.put(f"fault_{case.removesuffix('_fails')}", {"http": 500})
    if case == "no_project":
        monkeypatch.delenv(VARIABLE)
    code = cli.main(["stop", "--force-colab"])
    assert code == (1 if case.endswith("_fails") else 0)
    assert sorted(commands.leaked) == (["nb1"] if case == "works" else ["dead1", "nb1"])
    assert any("--all" in call["argv"] for call in commands.lines("calls.jsonl"))
    assert (VARIABLE in capfd.readouterr().out) == (case == "no_project")
    if case == "works":
        assert commands.records == []


@pytest.mark.parametrize(
    "name, value",
    [
        ("PRESET", "no-such-preset"),
        ("HF_REPO", "bartowski/Llama-3.1-405B-Instruct-GGUF"),
        ("GPU_TIERS", "{broken"),
    ],
)
def test_wrong_model_settings_do_not_keep_a_gpu_running(commands, monkeypatch, capfd, name, value):
    commands.run_owner("dead1")
    monkeypatch.delenv("COLAB_SERVE_PRESET")
    monkeypatch.setenv(f"COLAB_SERVE_{name}", value)
    assert cli.main(["check"]) == 0
    assert "[OK] Colab API works" in capfd.readouterr().out
    assert cli.main(["stop", "--force-colab"]) == 0
    assert commands.leaked == [] and commands.records == []


@pytest.mark.parametrize("problem", ["error", "budget"])
async def test_scheduler_names_the_command_that_stops_the_vm(caplog, problem):
    backend = LedgerBackend()
    manager = ColabRuntimeManager(
        make_settings(shutdown_timeout_seconds=0.3, shutdown_usage_timeout_seconds=0), backend
    )
    await (await manager.acquire()).release()
    (name,) = backend.server
    if problem == "error":
        backend.fail["stop"] = OSError("boom")
    else:
        backend.hold("stop")
    await manager.shutdown()
    (message,) = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert name in message and "colab-serve stop --force-colab" in message
    if problem == "budget":
        backend.gates["stop"].set()


def test_check_with_everything_in_place(commands, capfd):
    assert cli.main(["check"]) == 0
    out = capfd.readouterr().out
    assert any("[OK]" in line and "Colab API" in line for line in out.splitlines())
    assert "[FAIL]" not in out and not any(secret in out for secret in SECRETS)
    assert commands.ops("list") == 1 and commands.ops("create") == 0


def test_check_names_the_supported_version_of_a_missing_colab(commands, monkeypatch, capfd):
    monkeypatch.setenv("COLAB_SERVE_COLAB_BINARY", str(commands.root / "missing"))
    assert cli.main(["check"]) == 1
    assert "uv tool install google-colab-cli==0.8.1" in capfd.readouterr().out


def test_check_reports_every_problem(commands, monkeypatch, capfd):
    monkeypatch.delenv(VARIABLE)
    (path,) = (commands.root / "venv" / "lib").glob("python3*/site-packages/colab_cli/state.py")
    path.unlink()
    assert cli.main(["check"]) == 1
    failures = [x for x in capfd.readouterr().out.splitlines() if x.startswith("[FAIL]")]
    assert len(failures) == 2
    assert all(text in failures[0] for text in SETUP_TEXTS)
    assert "google-colab-cli==0.8.1" in failures[1]


def test_check_reports_why_the_api_refuses(commands, capfd):
    commands.put("fault_list", {"http": 403, "body": FORBIDDEN})
    assert cli.main(["check"]) == 1
    out = capfd.readouterr().out
    assert re.search(r"^\[FAIL\].*SERVICE_DISABLED", out, re.M) and "123456789" not in out


def test_check_without_sign_in_only_warns(commands, capfd):
    commands.fail("whoami", "not signed in")
    assert cli.main(["check"]) == 0
    assert "[WARN] colab CLI is NOT authenticated" in capfd.readouterr().out
    assert commands.api == []


def test_service_definitions():
    environment = {VARIABLE: "p-1"}
    unit = render_systemd_unit(["x"], Path("/w"), "/bin", environment=environment)
    assert f'Environment="{VARIABLE}=p-1"' in unit.splitlines()
    plist = plistlib.loads(
        render_launchd_plist(["x"], Path("/w"), "/bin", Path("/l"), environment=environment)
    )
    assert plist["EnvironmentVariables"] == {"PATH": "/bin", VARIABLE: "p-1"}
    assert VARIABLE not in render_systemd_unit(["x"], Path("/w"), "/bin")
    assert VARIABLE.encode() not in render_launchd_plist(["x"], Path("/w"), "/bin", Path("/l"))


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize(
    "own, local, given, written, warns",
    [
        ("from-shell", None, None, "from-shell", False),
        ("My Project", None, None, None, True),
        (None, "from-dotenv", None, None, False),
        (None, None, "from-file", {"darwin": "from-file"}, False),
        (None, "My Project", None, None, True),
        (None, None, None, None, True),
        # The file beats the variable, as it does in a systemd unit.
        ("from-shell", None, "from-file", {"linux": "from-shell", "darwin": "from-file"}, False),
        ("from-shell", None, "My Project", {"linux": "from-shell"}, True),
        ("from-shell", None, "", {"linux": "from-shell"}, True),
        ("from-shell", "", None, "from-shell", {"linux": True, "darwin": False}),
    ],
)
def test_service_install(
    commands, monkeypatch, capfd, platform, own, local, given, written, warns
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0)
    )
    monkeypatch.delenv(VARIABLE)
    if own is not None:
        monkeypatch.setenv(VARIABLE, own)
    if local is not None:
        Path(".env").write_text(f"{VARIABLE}={local}\n")
    arguments = ["service", "install"]
    if given is not None:
        env_file = commands.root / "given.env"
        env_file.write_text(f"{VARIABLE}={given}\n")
        arguments += ["--env-file", str(env_file)]
    assert cli.main(arguments) == 0
    (installed,) = [
        path
        for pattern in (".config/systemd/user/*.service", "Library/LaunchAgents/*.plist")
        for path in Path(os.environ["HOME"]).glob(pattern)
    ]
    if isinstance(written, dict):
        written = written.get(platform)
    if isinstance(warns, dict):
        warns = warns[platform]
    definition = installed.read_text()
    assert (VARIABLE in definition) == (written is not None)
    if written is not None:
        assert written in definition
    if platform == "linux" and given is not None:
        assert f"EnvironmentFile=-{commands.root / 'given.env'}" in definition
    out = capfd.readouterr().out
    assert ("[WARN]" in out) == warns and (VARIABLE in out) == warns


# --- The whole service ----------------------------------------------------------------------


class Service:
    def __init__(self, fake: ApiCommands, **environment: str) -> None:
        self.fake = fake
        self.log = fake.root / "service.log"
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        env = {
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            "COLAB_SERVE_PRESET": "devstral-small",
            "COLAB_SERVE_COLAB_BINARY": str(fake.colab),
            "COLAB_SERVE_SSH_IDENTITY_PATH": str(fake.root / "no-key"),
            "COLAB_SERVE_STATE_DIR": str(fake.state),
            "COLAB_SERVE_LOCAL_TUNNEL_PORT": str(free_port()),
            "COLAB_SERVE_BURST_COALESCE_SECONDS": "0",
            **environment,
        }
        with open(self.log, "a") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "colab_serve.cli", "serve", "--port", str(port)],
                cwd=fake.root / "cwd",
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    async def ready(self, client: httpx.AsyncClient) -> None:
        deadline = time.monotonic() + 20
        while True:
            assert self.process.poll() is None and time.monotonic() < deadline, self.log.read_text()
            try:
                if (await client.get("/health")).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(0.05)


@pytest.fixture
def start(fake):
    services: list[Service] = []

    def _start(**environment: str) -> Service:
        services.append(Service(fake, **environment))
        return services[-1]

    yield _start
    for service in services:
        service.process.kill()
        service.process.wait()


CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


async def test_service_without_a_project(fake, start):
    service = start()
    async with httpx.AsyncClient(base_url=service.url, timeout=20) as client:
        await service.ready(client)
        response = await client.post("/v1/chat/completions", json=CHAT)
    assert response.status_code == 503
    assert all(text in response.json()["detail"] for text in SETUP_TEXTS)
    assert fake.api == []
    assert not [c for c in fake.lines("calls.jsonl") if c["cmd"].startswith("legacy_")]
    assert any("WARNING" in x and VARIABLE in x for x in service.log.read_text().splitlines())


async def refuses_connections(port: int) -> None:
    while True:
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
        except ConnectionRefusedError:
            return
        except OSError:
            pass
        else:
            writer.close()
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("source", ["environment", "dotenv"])
async def test_long_session(fake, start, source):
    fake.put("stream_stop")
    if source == "dotenv":
        fake.put("cwd/.env", f"{VARIABLE}={PROJECT}\n")
        service = start()
    else:
        service = start(**{VARIABLE: PROJECT})
    async with httpx.AsyncClient(base_url=service.url, timeout=20) as client:
        await service.ready(client)
        assert (await client.post("/admin/prewarm", json={})).status_code == 200
        fake.sessions_file.unlink()
        status = (await client.get("/admin/status")).json()
        port = httpx.URL(status["active_session"]["tunnel_url"]).port
        os.kill(fake.pids("tunnel")[-1], signal.SIGKILL)
        # A request that still reaches the dying tunnel is lost, and must not be sent twice.
        await asyncio.wait_for(refuses_connections(port), 10)
        response = await client.post("/v1/chat/completions", json={**CHAT, "stream": True})
        assert "[DONE]" in response.text
        texts = [(await client.get(path)).text for path in ("/health", "/admin/status")]
    assert fake.ops("create") == 1
    assert {call["headers"]["x-goog-user-project"] for call in fake.api} == {PROJECT}
    first, *_, last = [entry["entry"]["token"] for entry in fake.lines("tunnels.jsonl")]
    assert first != last
    service.process.terminate()
    assert await asyncio.to_thread(service.process.wait, 15) in (0, -signal.SIGTERM)
    assert fake.leaked == []
    texts.append(service.log.read_text())
    assert not [text for text in texts if any(secret in text for secret in SECRETS)]


async def test_crash_while_the_gpu_is_being_started(fake, start):
    fake.hold("new")
    service = start(**{VARIABLE: PROJECT})
    async with httpx.AsyncClient(base_url=service.url, timeout=20) as client:
        await service.ready(client)
        request = asyncio.create_task(client.post("/admin/prewarm", json={}))
        bridge = await fake.polled()
        service.process.kill()
        os.kill(bridge, signal.SIGKILL)
        with pytest.raises(httpx.TransportError):
            await request
    assert len(fake.leaked) == 1
    fake.let_go("new")
    start(**{VARIABLE: PROJECT})
    deadline = time.monotonic() + 10
    while fake.leaked:
        assert time.monotonic() < deadline
        await asyncio.sleep(0.05)
    assert fake.ops("create") == 1
