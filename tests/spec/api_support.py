"""Helpers for the tests of the Colab API path, on top of the fakes in `api_fakes`."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from pathlib import Path

from tests.spec.api_fakes import PROJECT, render_api, render_checked_ssh
from tests.spec.fake_scripts import kill_logged, read_calls, render_ssh
from tests.spec.orphan_scripts import driver_options, end_process, owner

PROJECT_ENV = "COLAB_SERVE_GOOGLE_CLOUD_PROJECT"
PROJECT_URL = "https://console.cloud.google.com/projectcreate"
API_URL = "https://console.cloud.google.com/apis/library/colaboratory.googleapis.com"
COLAB_URL = "https://colab.research.google.com"
SETUP_TEXTS = (PROJECT_ENV, PROJECT_URL, API_URL)

# Texts that must never show up in logs, errors, records, status or command lines.
SECRETS = ("OAUTH-SECRET", "TOKEN-SECRET", "colab.dev", PROJECT)

WAIT = 15


def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line that is still being written
    return records


def read_api(workdir: Path) -> list[dict]:
    """Every request the fake API has received."""
    return read_lines(workdir / "api.jsonl")


def requests_of(workdir: Path, op: str) -> list[dict]:
    return [r for r in read_api(workdir) if r["op"] == op]


def ops(workdir: Path, op: str) -> int:
    return len(requests_of(workdir, op))


def servers(workdir: Path) -> list[str]:
    """The machines that exist on the fake API."""
    return sorted(p.name for p in (workdir / "server").iterdir())


def tunnels(workdir: Path) -> list[dict]:
    """One entry per `ssh` start: the session record as it was at that moment."""
    return read_lines(workdir / "tunnels.jsonl")


async def wait_requests(workdir: Path, op: str, count: int = 1,
                        timeout: float = WAIT) -> list[dict]:
    """Wait until the fake API has received `count` requests of one kind."""
    deadline = time.monotonic() + timeout
    while len(found := requests_of(workdir, op)) < count:
        if time.monotonic() > deadline:
            raise AssertionError(f"no {count} {op!r} request(s) within {timeout}s")
        await asyncio.sleep(0.01)
    return found


def session_file() -> Path:
    """The session file of the `colab` tool under the (temporary) home folder."""
    return Path(os.environ["HOME"]) / ".config" / "colab-cli" / "sessions.json"


def session_entries(path: Path | None = None) -> dict:
    path = path or session_file()
    return json.loads(path.read_text()) if path.exists() else {}


def forget_session(name: str) -> None:
    """Remove one session from the tool's session file; it must have been there."""
    entries = session_entries()
    assert name in entries, f"{name!r} is not in the session file"
    del entries[name]
    session_file().write_text(json.dumps(entries))


def fake_package(workdir: Path) -> Path:
    (package,) = (workdir / "venv" / "lib").glob("python3*/site-packages/colab_cli")
    return package


def mutate(workdir: Path, module: str, old: str, new: str) -> None:
    """Change the source of one module of the fake `colab_cli` package."""
    package = fake_package(workdir)
    path = package / f"{module}.py"
    text = path.read_text()
    assert old in text, f"the fake {module}.py has no {old!r}"
    path.write_text(text.replace(old, new))
    shutil.rmtree(package / "__pycache__", ignore_errors=True)


def use_checked_ssh(monkeypatch, workdir: Path, base: Path) -> None:
    """Put an `ssh` in front of PATH that refuses a missing or expiring session record."""
    plain = render_ssh(workdir, base / "plain-ssh")
    render_checked_ssh(workdir, base / "checked-ssh", plain)
    monkeypatch.setenv("PATH", f"{base / 'checked-ssh'}{os.pathsep}{os.environ['PATH']}")


def chain_text(exc: BaseException) -> str:
    """The messages of an exception and of everything a traceback would show with it."""
    parts, seen = [], set()
    todo = [exc]
    while todo:
        current = todo.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        parts += [str(current), repr(current), *map(str, getattr(current, "__notes__", ()))]
        todo.append(current.__cause__)
        if not current.__suppress_context__:
            todo.append(current.__context__)
    return "\n".join(parts)


def log_text(caplog) -> str:
    """Every captured record, including tracebacks."""
    formatter = logging.Formatter()
    records = [*caplog.get_records("setup"), *caplog.get_records("call")]
    return "\n".join(formatter.format(r) for r in records)


def assert_no_secrets(text: str, where: str) -> None:
    for secret in SECRETS:
        at = text.find(secret)
        assert at < 0, f"{secret!r} shows up in {where}: ...{text[max(0, at - 200):at + 80]}..."


def our_records(caplog, level: int) -> list[logging.LogRecord]:
    return [r for r in caplog.records
            if r.name.split(".")[0] == "colab_serve" and r.levelno >= level]


class Rig:
    """A fake installation, a state folder and backends that use only those."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.workdir = tmp_path / "fake"
        self.colab = render_api(self.workdir)
        self.state = tmp_path / "state"
        self.options = driver_options(self.workdir, tmp_path)
        self.owners = []

    def settings(self, **changes):
        from colab_serve.config import Settings

        return Settings(_env_file=None, **{**self.options, **changes})

    def backend(self, **changes):
        from colab_serve.colab_driver import ColabCLIBackend

        return ColabCLIBackend(self.settings(**changes))

    def tier(self, name: str = "L4"):
        return self.settings().gpu_tiers[name]

    async def create(self, backend, name: str = "s1", gpu: str = "L4",
                     high_mem: bool = False) -> None:
        await asyncio.wait_for(backend.create_session(name, gpu, high_mem), WAIT)

    def owner(self, name: str, stage: str = "ready") -> None:
        """Open a session in another process that then dies (`ready`) or stays (`alive`)."""
        self.owners.append(owner(self.options, name, stage=stage))

    def write(self, name: str, content: str = "") -> None:
        (self.workdir / name).write_text(content)

    def fault(self, op: str, **fault) -> None:
        self.write(f"fault_{op}", json.dumps(fault))

    def refuse(self, code: int, reason: str | None = None, message: str = "refused") -> None:
        error = dict(code=code, message=message)
        if reason is not None:
            error["details"] = [{"reason": reason}]
        self.write("refuse", json.dumps(error))

    def remove(self, *names: str) -> None:
        for name in names:
            (self.workdir / name).unlink(missing_ok=True)

    def add_server(self, name: str, **spec) -> None:
        (self.workdir / "server" / name).write_text(json.dumps(spec) if spec else "")

    def drop_server(self, name: str) -> None:
        (self.workdir / "server" / name).unlink()

    def state_files(self) -> list[Path]:
        return [p for p in self.state.rglob("*") if p.is_file()]

    def calls(self, cmd: str | None = None) -> list[dict]:
        return [r for r in read_calls(self.workdir)
                if r["event"] == "start" and cmd in (None, r["cmd"])]

    def close(self) -> None:
        for proc in self.owners:
            end_process(proc)
        for path in [*self.workdir.glob("hold_*")]:
            path.unlink(missing_ok=True)
        kill_logged(self.workdir)
