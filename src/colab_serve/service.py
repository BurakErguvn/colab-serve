"""Cross-platform background user service management (Linux systemd / macOS launchd)."""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SYSTEMD_UNIT_NAME = "colab-serve.service"
LAUNCHD_LABEL = "com.burakerguvn.colab-serve"


def systemd_unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / SYSTEMD_UNIT_NAME


def launchd_plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


def launchd_log_path() -> Path:
    return Path.home() / "Library" / "Logs" / "colab-serve.log"


def build_service_path(colab_binary: str = "colab", platform: str | None = None) -> str:
    """Build a reliable PATH for systemd/launchd so `colab` and `ssh` always resolve."""
    plat = platform or sys.platform
    dirs: list[str] = []

    resolved_colab = shutil.which(colab_binary)
    if resolved_colab:
        dirs.append(str(Path(resolved_colab).parent))

    resolved_ssh = shutil.which("ssh")
    if resolved_ssh:
        dirs.append(str(Path(resolved_ssh).parent))

    local_bin = str(Path.home() / ".local" / "bin")
    dirs.append(local_bin)

    if plat == "darwin":
        dirs.extend(["/opt/homebrew/bin", "/usr/local/bin"])
    else:
        dirs.append("/usr/local/bin")

    dirs.extend(["/usr/bin", "/bin"])

    seen: set[str] = set()
    unique: list[str] = []
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            unique.append(d)
    return ":".join(unique)


def build_serve_argv(python_executable: str, serve_args: list[str]) -> list[str]:
    """Return argv launching `colab-serve serve` using the exact active venv Python."""
    return [python_executable, "-m", "colab_serve.cli", "serve", *serve_args]


def _systemd_quote(text: str) -> str:
    """Quote `text` for a systemd unit. In `ExecStart=`, `$` has to be doubled as well."""
    for char, escaped in (("\\", r"\\"), ('"', r"\""), ("\n", r"\n"), ("\r", r"\r"), ("%", "%%")):
        text = text.replace(char, escaped)
    return f'"{text}"'


def _exec_start(argv: list[str], overrides: dict[str, str]) -> str:
    """Return the command line that runs `argv` with the variables in `overrides`."""

    def has_any(text: str, chars: str) -> bool:
        return any(char in text for char in chars)

    # systemd refuses some characters in the path of the program, but not in its arguments.
    use_env = bool(overrides) or has_any(argv[0], "\\%$\n\r'\"")
    if use_env and "=" in argv[0]:  # `env` would take the path for a variable
        argv = ["/bin/sh", "-c", 'exec "$0" "$@"', *argv]
    words = [_systemd_quote(f"{k}={v}").replace("$", "$$") for k, v in overrides.items()]
    for word in argv:
        if has_any(word, "\\%$\n\r"):  # special to systemd in any quotes
            words.append(_systemd_quote(word).replace("$", "$$"))
        else:
            words.append(shlex.quote(word))
    if use_env:
        words.insert(0, "/usr/bin/env")
    return " ".join(words)


def render_systemd_unit(
    argv: list[str],
    working_dir: Path,
    env_path: str,
    env_file: Path | None = None,
    environment: dict[str, str] | None = None,
    overrides: dict[str, str] | None = None,
) -> str:
    """Render a Linux `systemd --user` unit file for colab-serve.

    `env_file` wins over `environment`, whatever the order of the lines. `overrides` win over both.
    """
    env_lines = "".join(
        f"Environment={_systemd_quote(f'{k}={v}')}\n" for k, v in (environment or {}).items()
    )
    exec_start = _exec_start(argv, overrides or {})
    env_file_line = f"EnvironmentFile=-{env_file}\n" if env_file is not None else ""
    return (
        "[Unit]\n"
        "Description=colab-serve OpenAI-compatible scale-to-zero Colab LLM proxy\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={working_dir}\n"
        f'Environment="PATH={env_path}"\n'
        f"{env_lines}"
        f"{env_file_line}"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "KillSignal=SIGTERM\n"
        "TimeoutStopSec=45\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_launchd_plist(
    argv: list[str],
    working_dir: Path,
    env_path: str,
    log_path: Path,
    environment: dict[str, str] | None = None,
) -> bytes:
    """Render a macOS `launchd` LaunchAgent XML plist for colab-serve."""
    payload = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": argv,
        "WorkingDirectory": str(working_dir),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ExitTimeOut": 45,
        "EnvironmentVariables": {"PATH": env_path, **(environment or {})},
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML)


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, text=True)


def install_service(
    serve_args: list[str],
    *,
    colab_binary: str = "colab",
    working_dir: Path | None = None,
    env_file: Path | None = None,
    environment: dict[str, str] | None = None,
    overrides: dict[str, str] | None = None,
) -> Path:
    """Install and start colab-serve as a user background service.

    `environment` and `overrides` hold variables that the service cannot get from anywhere else.
    On Linux, the service also reads a file: it wins over `environment`, but not over `overrides`.
    """
    cwd = (working_dir or Path.cwd()).resolve()
    argv = build_serve_argv(sys.executable, serve_args)
    env_path = build_service_path(colab_binary)

    if sys.platform.startswith("linux"):
        unit_file = systemd_unit_path()
        unit_file.parent.mkdir(parents=True, exist_ok=True)
        resolved_env = env_file.resolve() if env_file else (cwd / ".env" if (cwd / ".env").exists() else None)
        unit_text = render_systemd_unit(argv, cwd, env_path, resolved_env, environment, overrides)
        unit_file.write_text(unit_text, encoding="utf-8")

        _run(["systemctl", "--user", "daemon-reload"])
        _run(["systemctl", "--user", "enable", "--now", SYSTEMD_UNIT_NAME])
        return unit_file

    if sys.platform == "darwin":
        plist_file = launchd_plist_path()
        log_file = launchd_log_path()
        plist_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        variables = {**(environment or {}), **(overrides or {})}
        plist_bytes = render_launchd_plist(argv, cwd, env_path, log_file, variables)
        plist_file.write_bytes(plist_bytes)

        domain = f"gui/{os.getuid()}"
        _run(["launchctl", "bootout", domain, str(plist_file)], check=False)
        _run(["launchctl", "bootstrap", domain, str(plist_file)])
        return plist_file

    raise RuntimeError(
        f"Background service installation is supported on Linux (systemd) and macOS (launchd), not '{sys.platform}'."
    )


def uninstall_service() -> bool:
    """Stop, disable, and remove the colab-serve user background service."""
    if sys.platform.startswith("linux"):
        unit_file = systemd_unit_path()
        _run(["systemctl", "--user", "disable", "--now", SYSTEMD_UNIT_NAME], check=False)
        existed = unit_file.exists()
        unit_file.unlink(missing_ok=True)
        _run(["systemctl", "--user", "daemon-reload"], check=False)
        return existed

    if sys.platform == "darwin":
        plist_file = launchd_plist_path()
        domain = f"gui/{os.getuid()}"
        _run(["launchctl", "bootout", domain, str(plist_file)], check=False)
        existed = plist_file.exists()
        plist_file.unlink(missing_ok=True)
        return existed

    raise RuntimeError(f"Unsupported platform '{sys.platform}'.")


def restart_service() -> int:
    """Restart the installed background service."""
    if sys.platform.startswith("linux"):
        return _run(["systemctl", "--user", "restart", SYSTEMD_UNIT_NAME], check=False).returncode
    if sys.platform == "darwin":
        domain = f"gui/{os.getuid()}"
        return _run(["launchctl", "kickstart", "-k", f"{domain}/{LAUNCHD_LABEL}"], check=False).returncode
    raise RuntimeError(f"Unsupported platform '{sys.platform}'.")


def service_status() -> int:
    """Print the OS service status."""
    if sys.platform.startswith("linux"):
        return _run(
            ["systemctl", "--user", "status", SYSTEMD_UNIT_NAME, "--no-pager"],
            check=False,
        ).returncode
    if sys.platform == "darwin":
        domain = f"gui/{os.getuid()}"
        return _run(["launchctl", "print", f"{domain}/{LAUNCHD_LABEL}"], check=False).returncode
    raise RuntimeError(f"Unsupported platform '{sys.platform}'.")


def service_logs(lines: int = 50, follow: bool = False) -> int:
    """Display or follow logs from the background service."""
    if sys.platform.startswith("linux"):
        cmd = ["journalctl", "--user", "-u", SYSTEMD_UNIT_NAME, "-n", str(lines), "--no-pager"]
        if follow:
            cmd.append("-f")
        return _run(cmd, check=False).returncode
    if sys.platform == "darwin":
        log_file = launchd_log_path()
        cmd = ["tail", "-n", str(lines)]
        if follow:
            cmd.append("-f")
        cmd.append(str(log_file))
        return _run(cmd, check=False).returncode
    raise RuntimeError(f"Unsupported platform '{sys.platform}'.")
