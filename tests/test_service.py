"""Tests for systemd/launchd service rendering and CLI `service` subcommands."""

from __future__ import annotations

import plistlib
from pathlib import Path

from colab_serve.cli import build_parser
from colab_serve.service import (
    LAUNCHD_LABEL,
    build_serve_argv,
    build_service_path,
    render_launchd_plist,
    render_systemd_unit,
)


def test_build_service_path_includes_local_bin_and_system_dirs():
    path_linux = build_service_path("colab", platform="linux")
    assert ".local/bin" in path_linux
    assert "/usr/bin" in path_linux

    path_mac = build_service_path("colab", platform="darwin")
    assert "/opt/homebrew/bin" in path_mac
    assert ".local/bin" in path_mac


def test_render_systemd_unit():
    argv = build_serve_argv("/opt/venv/bin/python", ["--preset", "gpt-oss-20b", "--idle-timeout", "600"])
    unit = render_systemd_unit(
        argv,
        working_dir=Path("/home/user/colab-serve"),
        env_path="/home/user/.local/bin:/usr/bin:/bin",
        env_file=Path("/home/user/colab-serve/.env"),
    )
    assert "ExecStart=/opt/venv/bin/python -m colab_serve.cli serve --preset gpt-oss-20b --idle-timeout 600" in unit
    assert 'Environment="PATH=/home/user/.local/bin:/usr/bin:/bin"' in unit
    assert "EnvironmentFile=-/home/user/colab-serve/.env" in unit
    assert "KillSignal=SIGTERM" in unit
    assert "TimeoutStopSec=45" in unit
    assert "WantedBy=default.target" in unit


def test_render_launchd_plist_is_valid_xml():
    argv = build_serve_argv("/opt/venv/bin/python", ["--preset", "qwen4-35b-a3b"])
    raw = render_launchd_plist(
        argv,
        working_dir=Path("/Users/dev/colab-serve"),
        env_path="/Users/dev/.local/bin:/opt/homebrew/bin:/usr/bin:/bin",
        log_path=Path("/Users/dev/Library/Logs/colab-serve.log"),
    )
    parsed = plistlib.loads(raw)
    assert parsed["Label"] == LAUNCHD_LABEL
    assert parsed["ProgramArguments"] == argv
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert "/opt/homebrew/bin" in parsed["EnvironmentVariables"]["PATH"]


def test_cli_service_subcommands_parse():
    parser = build_parser()

    inst = parser.parse_args(
        ["service", "install", "--preset", "gpt-oss-20b", "--idle-timeout", "600", "--port", "8081"]
    )
    assert inst.command == "service"
    assert inst.service_action == "install"
    assert inst.preset == "gpt-oss-20b"
    assert inst.idle_timeout == 600.0
    assert inst.port == 8081

    assert parser.parse_args(["service", "uninstall"]).service_action == "uninstall"
    assert parser.parse_args(["service", "status"]).service_action == "status"
    assert parser.parse_args(["service", "restart"]).service_action == "restart"

    logs = parser.parse_args(["service", "logs", "-n", "100", "-f"])
    assert logs.service_action == "logs"
    assert logs.lines == 100
    assert logs.follow is True
