"""`stop --force-colab`, `check` and `service install` with the Colab API.

No colab-serve runs during these tests: every HTTP request of the test process
is refused, so a service on this computer is never reached.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

import colab_serve.cli as cli
import colab_serve.service as service_module
from colab_serve.service import render_launchd_plist, render_systemd_unit
from tests.spec.api_support import (
    PROJECT_ENV,
    SETUP_TEXTS,
    assert_no_secrets,
    fake_package,
    log_text,
    ops,
    read_api,
    requests_of,
    servers,
)
from tests.spec.fake_scripts import free_port


@pytest.fixture
def no_server(monkeypatch):
    monkeypatch.setenv("COLAB_SERVE_PORT", str(free_port()))

    def refuse(self, request):
        raise httpx.ConnectError("offline", request=request)

    async def refuse_async(self, request):
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse_async)


@pytest.fixture
def cli_rig(rig, monkeypatch, no_server):
    """`rig` configured through the environment, as the `colab-serve` command reads it."""
    monkeypatch.setenv("COLAB_SERVE_COLAB_BINARY", str(rig.colab))
    monkeypatch.setenv("COLAB_SERVE_STATE_DIR", rig.options["state_dir"])
    monkeypatch.setenv("COLAB_SERVE_PRESET", "devstral-small")
    monkeypatch.setenv("COLAB_SERVE_SSH_IDENTITY_PATH", rig.options["ssh_identity_path"])
    return rig


def run_cli(*argv: str) -> int:
    try:
        return cli.main(list(argv)) or 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)


def printed(capsys, caplog) -> str:
    """Everything a command wrote: stdout, stderr and log records."""
    captured = capsys.readouterr()
    return "\n".join([captured.out, captured.err, log_text(caplog)])


# --------------------------------------------------------------------------- AC-25

def recorded_and_unrecorded(rig) -> None:
    rig.owner("dead1")
    rig.add_server("nb1")


def sweeps(rig) -> list[int]:
    """Positions of `colab stop --all` among the recorded commands."""
    return [i for i, r in enumerate(rig.calls())
            if r["cmd"] == "stop" and "--all" in r["argv"]]


def test_ac25_force_colab_deletes_recorded_machines_and_then_runs_stop_all(cli_rig):
    """Machines with a record are deleted through the API, others are left to `--all`."""
    rig = cli_rig
    recorded_and_unrecorded(rig)
    assert run_cli("stop", "--force-colab") == 0
    assert servers(rig.workdir) == ["nb1"]
    assert [r["name"] for r in requests_of(rig.workdir, "delete")] == ["dead1"]
    api_stops = [i for i, r in enumerate(rig.calls())
                 if r["cmd"] == "stop" and "dead1" in r["argv"]]
    assert api_stops and sweeps(rig), rig.calls()
    assert api_stops[0] < sweeps(rig)[0], "`colab stop --all` ran before the API delete"
    assert not [r for r in rig.calls() if r["cmd"].startswith("legacy_")]


@pytest.mark.parametrize("op", ["delete", "list"])
def test_ac25_a_failed_api_step_still_runs_stop_all_and_exits_with_1(cli_rig, op):
    """A failure of the API step is reported by the exit code; the sweep still runs."""
    rig = cli_rig
    recorded_and_unrecorded(rig)
    rig.fault(op, http=500)
    assert run_cli("stop", "--force-colab") == 1
    assert sweeps(rig)


def test_ac25_without_a_project_the_api_step_is_skipped_with_its_reason(
        cli_rig, monkeypatch, capsys, caplog):
    """Without a project the command says why, runs `--all` and succeeds."""
    rig = cli_rig
    recorded_and_unrecorded(rig)
    requests = len(read_api(rig.workdir))
    monkeypatch.delenv(PROJECT_ENV)
    capsys.readouterr()

    assert run_cli("stop", "--force-colab") == 0

    assert PROJECT_ENV in printed(capsys, caplog)
    assert sweeps(rig)
    assert len(read_api(rig.workdir)) == requests
    assert servers(rig.workdir) == ["dead1", "nb1"]


# --------------------------------------------------------------------------- AC-28

@pytest.fixture
def check_rig(cli_rig, monkeypatch, tmp_path):
    """A complete setup for `check`: tool, sign-in, `ssh` and an identity file."""
    bindir = tmp_path / "check-ssh"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text("#!/bin/sh\necho OpenSSH_9.9 >&2\nexit 0\n")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    identity = Path(cli_rig.options["ssh_identity_path"])
    identity.write_text("not a real key\n")
    identity.chmod(0o600)
    identity.with_name(identity.name + ".pub").write_text("ssh-ed25519 AAAA test\n")
    return cli_rig


def run_check(capsys, caplog) -> tuple[int, str, list[str]]:
    """Exit code, all output, and the distinct `[FAIL]` lines the command printed."""
    capsys.readouterr()
    code = run_cli("check")
    captured = capsys.readouterr()
    shown = captured.out + captured.err
    fails = sorted({line.strip() for line in shown.splitlines() if "[FAIL]" in line})
    return code, "\n".join([shown, log_text(caplog)]), fails


def break_tool(rig) -> None:
    (fake_package(rig.workdir) / "state.py").unlink()


def test_ac28_a_complete_setup_passes_without_opening_a_gpu(check_rig, capsys, caplog):
    """The API is asked for the machine list only, and nothing secret is printed."""
    rig = check_rig
    code, output, fails = run_check(capsys, caplog)
    assert code == 0, output
    assert not fails
    assert [line for line in output.splitlines() if "[OK]" in line and "Colab API" in line]
    assert ops(rig.workdir, "list") >= 1
    assert ops(rig.workdir, "create") == 0
    assert_no_secrets(output, "the output of check")


def test_ac28_without_a_project_check_fails_with_the_setup_steps(
        check_rig, monkeypatch, capsys, caplog):
    """A missing project is a failure that says what to set up."""
    monkeypatch.delenv(PROJECT_ENV)
    code, output, fails = run_check(capsys, caplog)
    assert code == 1, output
    assert fails
    for text in SETUP_TEXTS:
        assert text in output


def test_ac28_the_tool_is_checked_even_without_a_project(
        check_rig, monkeypatch, capsys, caplog):
    """A missing project and an incompatible tool are two separate failures."""
    monkeypatch.delenv(PROJECT_ENV)
    break_tool(check_rig)
    code, output, fails = run_check(capsys, caplog)
    assert code == 1, output
    assert len(fails) >= 2, output


@pytest.mark.parametrize("signed_out", [False, True], ids=["signed-in", "signed-out"])
def test_ac28_an_incompatible_tool_fails_whatever_the_sign_in(
        check_rig, capsys, caplog, signed_out):
    """The tool check does not depend on being signed in."""
    rig = check_rig
    break_tool(rig)
    if signed_out:
        rig.write("fail_whoami", "not signed in")
        rig.write("signed_out")
    code, output, fails = run_check(capsys, caplog)
    assert code == 1, output
    assert fails
    assert ops(rig.workdir, "list") == 0


def test_ac28_an_api_refusal_fails_with_its_reason(check_rig, capsys, caplog):
    """A project the API refuses is reported with the reason, without the project number."""
    check_rig.fault("list", http=403, body={"error": {
        "code": 403, "status": "PERMISSION_DENIED", "message": "... project 123456789 ...",
        "details": [{"reason": "SERVICE_DISABLED",
                     "metadata": {"consumer": "projects/123456789"}}]}})
    code, output, fails = run_check(capsys, caplog)
    assert code == 1, output
    assert fails
    assert "SERVICE_DISABLED" in output
    assert "123456789" not in output
    assert_no_secrets(output, "the output of check")


@pytest.mark.parametrize("signed_out", [False, True], ids=["whoami", "whoami-and-api"])
def test_ac28_only_a_missing_sign_in_is_a_warning(check_rig, capsys, caplog, signed_out):
    """Without a sign-in the API is not asked, and the result is a warning."""
    rig = check_rig
    rig.write("fail_whoami", "not signed in")
    if signed_out:
        rig.write("signed_out")
    code, output, fails = run_check(capsys, caplog)
    assert code == 0, output
    assert not fails
    assert "[WARN]" in output
    assert ops(rig.workdir, "list") == 0


# --------------------------------------------------------------------------- AC-29

ARGV = ["colab-serve", "serve"]
SERVICE_PATH = "/usr/local/bin:/usr/bin:/bin"


def test_ac29_the_systemd_unit_carries_the_given_variables(tmp_path):
    """A given variable becomes an `Environment=` line; without it there is none."""
    given = render_systemd_unit(
        ARGV, tmp_path, SERVICE_PATH, environment={PROJECT_ENV: "p-1"})
    assert f'Environment="{PROJECT_ENV}=p-1"' in [line.strip() for line in given.splitlines()]
    assert PROJECT_ENV not in render_systemd_unit(ARGV, tmp_path, SERVICE_PATH)


def test_ac29_the_launchd_plist_carries_the_given_variables(tmp_path):
    """A given variable joins PATH in `EnvironmentVariables`; without it there is none."""
    log = tmp_path / "service.log"
    given = plistlib.loads(render_launchd_plist(
        ARGV, tmp_path, SERVICE_PATH, log, environment={PROJECT_ENV: "p-1"}))
    assert given["EnvironmentVariables"]["PATH"] == SERVICE_PATH
    assert given["EnvironmentVariables"][PROJECT_ENV] == "p-1"
    plain = render_launchd_plist(ARGV, tmp_path, SERVICE_PATH, log)
    assert PROJECT_ENV.encode() not in plain


# --------------------------------------------------------------------------- AC-30

PLATFORMS = ["linux", "darwin"]


@pytest.fixture
def installer(monkeypatch, tmp_path, capsys, caplog, no_server):
    """Run `service install` for a platform; returns (exit code, installed file, output)."""
    def fake_run(*args, **kwargs):
        command = args[0] if args else kwargs.get("args")
        out = "Linger=yes\n" if "loginctl" in str(command) else ""
        if not any(kwargs.get(k) for k in ("text", "universal_newlines", "encoding")):
            out = out.encode()
        return subprocess.CompletedProcess(command, 0, out, out[:0])

    if getattr(service_module, "run", None) is subprocess.run:
        monkeypatch.setattr(service_module, "run", fake_run)
    monkeypatch.setattr(subprocess, "run", fake_run)
    home = Path(os.environ["HOME"])
    assert home.is_relative_to(tmp_path), "the test must not use the real home folder"

    def install(platform: str, *options: str):
        monkeypatch.setattr(sys, "platform", platform)
        capsys.readouterr()
        code = run_cli("service", "install", *options)
        output = printed(capsys, caplog)
        suffix = "plist" if platform == "darwin" else "service"
        files = [p for p in home.rglob(f"*.{suffix}") if p.is_file()]
        assert len(files) == 1, f"installed files: {files}\n{output}"
        return code, files[0], output

    return install


def definition_value(platform: str, unit: Path) -> str | None:
    """The project as written into the service definition itself."""
    if platform == "darwin":
        data = plistlib.loads(unit.read_bytes())
        return data.get("EnvironmentVariables", {}).get(PROJECT_ENV)
    prefix = f'Environment="{PROJECT_ENV}='
    for line in unit.read_text().splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].rstrip('"')
    return None


def project_warnings(output: str) -> list[str]:
    return [line for line in output.splitlines() if "[WARN]" in line and PROJECT_ENV in line]


@pytest.mark.parametrize("platform", PLATFORMS)
def test_ac30_a_variable_of_the_install_command_is_written_into_the_service(
        installer, monkeypatch, platform):
    """The service does not see the shell, so the value goes into its definition."""
    monkeypatch.setenv(PROJECT_ENV, "p-shell-1")
    code, unit, output = installer(platform)
    assert code == 0, output
    assert definition_value(platform, unit) == "p-shell-1"
    assert not project_warnings(output)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_ac30_a_value_from_the_folder_s_env_file_is_not_frozen_into_the_service(
        installer, monkeypatch, platform):
    """`serve` reads `.env` itself, so the value is not copied and nothing is wrong."""
    monkeypatch.delenv(PROJECT_ENV)
    (Path.cwd() / ".env").write_text(f"{PROJECT_ENV}=p-dotenv-1\n")
    code, unit, output = installer(platform)
    assert code == 0, output
    assert "p-dotenv-1" not in unit.read_text()
    assert "[WARN]" not in output, output


@pytest.mark.parametrize("platform", PLATFORMS)
def test_ac30_an_env_file_option_reaches_the_service(
        installer, monkeypatch, tmp_path, platform):
    """systemd reads the `--env-file` file; for launchd the value is written."""
    monkeypatch.delenv(PROJECT_ENV)
    env_file = tmp_path / "conf" / "service.env"
    env_file.parent.mkdir()
    env_file.write_text(f"{PROJECT_ENV}=p-file-1\n")
    code, unit, output = installer(platform, "--env-file", str(env_file))
    assert code == 0, output
    if platform == "darwin":
        assert definition_value(platform, unit) == "p-file-1"
    else:
        assert [line for line in unit.read_text().splitlines()
                if line.startswith("EnvironmentFile=") and str(env_file) in line]
    assert not project_warnings(output)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize("value", [None, "My Project"], ids=["nowhere", "invalid"])
def test_ac30_a_service_without_a_usable_project_is_installed_with_a_warning(
        installer, monkeypatch, value, platform):
    """Installation goes on and warns that the project still has to be set."""
    if value is None:
        monkeypatch.delenv(PROJECT_ENV)
    else:
        monkeypatch.setenv(PROJECT_ENV, value)
    code, _, output = installer(platform)
    assert code == 0, output
    assert "[WARN]" in output
    assert PROJECT_ENV in output
    if value is not None:
        assert value not in output, "an invalid value is repeated"
