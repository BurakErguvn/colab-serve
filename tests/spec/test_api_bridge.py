"""The separate script that calls the Colab API with the Python of the `colab` tool."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import pytest

from colab_serve.colab_driver import (
    AuthRequiredError,
    ColabDriverError,
    QuotaUnavailableError,
)
from tests.spec.api_fakes import PROJECT
from tests.spec.api_support import (
    WAIT,
    fake_package,
    mutate,
    ops,
    read_api,
    servers,
    session_entries,
    session_file,
    tunnels,
)
from tests.spec.fake_scripts import free_port

INSTALL_HINT = "google-colab-cli==0.8.1"


def set_header(script: Path, header: str) -> None:
    _, body = script.read_text().split("\n", 1)
    script.write_text(f"{header}\n{body}")


def sh_header(python: Path) -> str:
    """The launcher that installers write for long paths or paths with spaces."""
    return f"#!/bin/sh\n'''exec' \"{python}\" \"$0\" \"$@\"\n' '''"


# --------------------------------------------------------------------------- AC-4

@pytest.mark.parametrize("form", ["python-path", "env-python3", "sh-exec", "sh-exec-spaces"])
async def test_ac4_the_interpreter_is_found_from_the_first_line(rig, monkeypatch, form):
    """The three usual forms of the `colab` launcher all lead to its own interpreter."""
    venv = rig.workdir / "venv"
    if form == "env-python3":
        set_header(rig.colab, "#!/usr/bin/env python3")
        monkeypatch.setenv("PATH", f"{venv / 'bin'}{os.pathsep}{os.environ['PATH']}")
    elif form == "sh-exec":
        set_header(rig.colab, sh_header(venv / "bin" / "python"))
    elif form == "sh-exec-spaces":
        linked = rig.tmp_path / "tool dir with spaces"
        linked.symlink_to(venv, target_is_directory=True)
        set_header(rig.colab, sh_header(linked / "bin" / "python"))
    await rig.create(rig.backend())
    assert ops(rig.workdir, "create") == 1
    assert servers(rig.workdir) == ["s1"]


async def test_ac4_an_unsupported_launcher_is_reported_as_incompatible(rig):
    """A launcher whose interpreter cannot be told names the version to install."""
    set_header(rig.colab, "#!/bin/bash")
    with pytest.raises(ColabDriverError) as info:
        await rig.create(rig.backend())
    assert not isinstance(info.value, QuotaUnavailableError)
    assert INSTALL_HINT in str(info.value)
    assert "uv tool install" in str(info.value)
    assert ops(rig.workdir, "create") == 0


async def test_ac4_a_missing_colab_binary_raises_file_not_found(rig, tmp_path):
    """A `colab_binary` that does not exist is a FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        await rig.create(rig.backend(colab_binary=str(tmp_path / "no-such-colab")))


async def test_ac4_modules_from_the_environment_do_not_shadow_the_tool(
        rig, monkeypatch, tmp_path):
    """The script runs isolated, so PYTHONPATH cannot replace the modules of the tool."""
    poison = tmp_path / "poison" / "colab_cli"
    poison.mkdir(parents=True)
    (poison / "__init__.py").write_text("raise RuntimeError('the wrong colab_cli')\n")
    monkeypatch.setenv("PYTHONPATH", str(poison.parent))
    await rig.create(rig.backend())
    assert ops(rig.workdir, "create") == 1


# --------------------------------------------------------------------------- AC-5

def drop_state_module(workdir: Path) -> None:
    (fake_package(workdir) / "state.py").unlink()


def rename_get_credentials(workdir: Path) -> None:
    mutate(workdir, "auth", "def get_credentials(", "def get_credentials_renamed(")


def drop_expiry_field(workdir: Path) -> None:
    """The field is silently ignored, as a model ignores an unknown argument."""
    mutate(workdir, "state", "token_expires_at=None, ", "")
    mutate(workdir, "state", "isinstance(self.token_expires_at, str)",
           'isinstance(getattr(self, "token_expires_at", None), str)')


def rename_store_add(workdir: Path) -> None:
    mutate(workdir, "state", "def add(self, state):", "def add_renamed(self, state):")


@pytest.mark.parametrize("damage", [
    drop_state_module, rename_get_credentials, drop_expiry_field, rename_store_add,
], ids=["no-state-module", "renamed-get-credentials", "expiry-field-dropped",
        "renamed-store-add"])
async def test_ac5_an_incompatible_tool_is_found_before_any_gpu_is_requested(rig, damage):
    """A `colab` whose internals changed is refused before a machine is asked for."""
    damage(rig.workdir)
    with pytest.raises(ColabDriverError) as info:
        await rig.create(rig.backend())
    assert not isinstance(info.value, QuotaUnavailableError)
    assert INSTALL_HINT in str(info.value)
    assert ops(rig.workdir, "create") == 0
    assert servers(rig.workdir) == []
    assert rig.state_files() == []


# --------------------------------------------------------------------------- AC-6

async def test_ac6_every_request_names_the_configured_project(checked_rig):
    """The configured project wins over the quota project of the credentials."""
    rig = checked_rig
    rig.write("cred_quota", "other-project")
    backend = rig.backend()
    await rig.create(backend)
    handle = await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 20)
    await asyncio.wait_for(handle.close(), WAIT)
    await asyncio.wait_for(backend.list_sessions(), WAIT)
    await asyncio.wait_for(backend.stop_session("s1"), WAIT)

    requests = read_api(rig.workdir)
    assert {"create", "get", "list", "delete"} <= {r["op"] for r in requests}
    wrong = [r["op"] for r in requests if r["headers"].get("x-goog-user-project") != PROJECT]
    assert not wrong, f"requests without the configured project: {wrong}"


async def test_ac6_the_adc_sign_in_setting_reaches_the_requests(rig):
    """`colab_auth="adc"` uses the application default credentials."""
    await rig.create(rig.backend(colab_auth="adc"))
    requests = read_api(rig.workdir)
    assert requests
    assert {r["provider"] for r in requests} == {"adc"}


async def test_ac6_the_session_file_setting_is_used_for_record_and_tunnel(
        checked_rig, tmp_path):
    """With `colab_config_path` the record goes to that file and the tunnel reads it."""
    rig = checked_rig
    path = tmp_path / "custom" / "my-sessions.json"
    backend = rig.backend(colab_config_path=str(path))
    await rig.create(backend)
    assert "s1" in session_entries(path)
    assert "s1" not in session_entries(session_file())
    handle = await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 20)
    await asyncio.wait_for(handle.close(), WAIT)
    assert tunnels(rig.workdir)[-1]["entry"] is not None


# --------------------------------------------------------------------------- AC-7

async def test_ac7_a_missing_sign_in_is_reported_without_waiting_for_input(rig):
    """A sign-in question does not hang the script; the request is never sent."""
    rig.write("signed_out")
    backend = rig.backend()
    with pytest.raises(AuthRequiredError):
        await asyncio.wait_for(backend.create_session("s1", "L4", False), 10)
    assert rig.state_files() == []
    assert not (rig.workdir / "api.jsonl").exists()


# --------------------------------------------------------------------------- AC-8

def test_ac8_the_script_needs_only_python_3_12_and_the_tool():
    """The script parses as Python 3.12 and imports the standard library and `colab_cli`."""
    spec = importlib.util.find_spec("colab_serve.colab_api_bridge")
    assert spec is not None and spec.origin, "there is no bridge module"
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"), feature_version=(3, 12))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import cannot work in the other environment"
            imported.append(node.module)
    foreign = {name for name in (n.split(".")[0] for n in imported)
               if name != "colab_cli" and name not in sys.stdlib_module_names}
    assert not foreign, f"imports outside the standard library and colab_cli: {foreign}"
