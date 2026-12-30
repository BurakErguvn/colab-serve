"""Run one model through one part of the benchmark on a Colab GPU, within a limit of compute units.

Usage:
    python scripts/benchmark.py run --part P --preset M --max-cu X [--thinking D] [--tasks N]
                                    [--llama-cpp bNNNNN] [--root DIR]
    python scripts/benchmark.py grade RUN
    python scripts/benchmark.py report RUN [RUN2]
    python scripts/benchmark.py close RUN
    python scripts/benchmark.py check --part P [--root DIR]

`run` opens a GPU and spends compute units; the other commands never open one. Exit codes of `run`:
0 every requested task is answered, 1 stopped early and the same command goes on, 2 refused
before anything was opened, 3 nobody could confirm that the GPU is closed. `close` also ends a
`run` that is still going. `check` tests the grader of a part with answers that are known to be
right or wrong: 0 it agrees with at least 98% of both, 1 it does not, 2 it could not be tested.

A part is a Python file, `scripts/benchmark_parts/<name>.py` or any path, with

    MAX_TOKENS: int
    def load_tasks(download) -> list[dict]
        # {"id": str, "messages": [...]}, optionally "seed": int and "info": JSON for the grader
    def grade(items) -> list[dict]
        # items: [(task, answer)]; returns {"correct": True | False | None, "detail": str} for each
    def check(download) -> list[dict]  # optional
        # grades known answers: {"task", "source", "expected": bool, "correct", "detail"} for each
    def grader() -> str  # optional
        # what the grades depend on besides the file of the part and "info"

Every GPU belongs to a session: a systemd user unit that runs a colab-serve of its own. Whatever
happens to this script, `close_session` ends it, or else one of three things that do not need this
script: the idle timeout of the service, the RuntimeMaxSec of its unit, and a timer.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import fcntl
import functools
import hashlib
import importlib.util
import itertools
import json
import math
import os
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import AsyncIterator, Coroutine, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx

from colab_serve.catalog import MODEL_PRESETS
from colab_serve.colab_driver import PROJECT_REQUIRED, ColabCLIBackend, ColabDriverError
from colab_serve.config import GPUTierConfig, Settings, check_llama_cpp_version
from colab_serve.models import normalize_chat_payload
from colab_serve.remote_bootstrap import render_bootstrap_script

sys.path.append(str(Path(__file__).resolve().parent))  # for tests, which load this file by its path
from sandbox import SandboxError

ROOT = Path(__file__).resolve().parent.parent
PARTS = Path(__file__).resolve().parent / "benchmark_parts"
COLAB_URL = "https://colab.research.google.com"

PROTOCOL = 1
GPU = "L4"
SEED = 31

# The limit. A session may last M minutes: what is left of it at CU_PER_HOUR, which is more than an
# L4 was ever seen to cost. The steps before M are in minutes.
CU_PER_HOUR = 3.0
OPENING_MINUTES = 4.5
MIN_SESSION_MINUTES = 15.0
ASKING_ENDS_BEFORE = 8.0
SESSION_ENDS_BEFORE = 3.0
SERVICE_ENDS_BEFORE = 1.5
BALANCE_SECONDS = 300.0
BALANCE_MARGIN_CU = 0.15
CLOCK_SECONDS = 1.0

IDLE_TIMEOUT_SECONDS = 120
CLOSE_ATTEMPTS = 3
CLOSE_RETRY_SECONDS = 10.0
TIMER_RETRY_SECONDS = 60  # a computer that has just woken up may not be online yet

SERVICE_START_SECONDS = 60.0
REFUSALS = 15
REFUSAL_WAIT_SECONDS = 240.0
FRUITLESS_SESSIONS = 2

SAMPLING_READINGS = 3
SLOTS_SECONDS = 5.0
SAMPLING_TOLERANCE = 0.001
RETRY_SECONDS = 10.0
FAILURES_IN_A_ROW = 5
CUTS_PER_TASK = 3
READ_TIMEOUT_SECONDS = 60.0  # colab-serve sends a comment every 10 seconds

CHECK_PERCENT = 98  # of the known answers, about which a grader has to agree

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

# The settings of the caller that apply here as well.
CALLER_SETTINGS = (
    "COLAB_SERVE_GOOGLE_CLOUD_PROJECT",
    "COLAB_SERVE_COLAB_BINARY",
    "COLAB_SERVE_COLAB_AUTH",
    "COLAB_SERVE_SSH_IDENTITY_PATH",
    "COLAB_SERVE_HF_TOKEN",
)
SECRETS = ("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", "COLAB_SERVE_HF_TOKEN")

# Penalties are off unless the catalog sends them. llama-server must agree, or not know them.
NO_PENALTY = {
    "dry_multiplier": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.0,
}

Task = dict[str, Any]
Row = dict[str, Any]


class Refused(Exception):
    """Nothing was opened or changed (exit code 2)."""


class Stopped(Exception):
    """The run ends before all tasks are answered (exit code 1)."""


class Unconfirmed(Exception):
    """A GPU may still be running (exit code 3)."""


class SessionLost(Exception):
    """This session is of no more use, but another one may be."""


class NoGpu(Exception):
    """Colab has no free GPU at the moment."""


class Incomplete(Exception):
    """An answer did not arrive in full. `code` is the HTTP status of the error, if it has one."""

    def __init__(self, reason: str, code: int = 0) -> None:
        super().__init__(reason)
        self.code = code


def say(message: str) -> None:
    with contextlib.suppress(OSError):  # a closed terminal must not get in the way of closing a GPU
        print(message, flush=True)


def now() -> float:
    """Wall-clock time: unlike the monotonic clock, it goes on while the computer sleeps."""
    return time.time()


def utc(moment: float) -> datetime:
    return datetime.fromtimestamp(moment, UTC)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def command(*cmd: str, env: dict[str, str] | None = None) -> tuple[bool, str]:
    """Run a command to its end; return whether it succeeded, and its output."""
    try:
        done = subprocess.run(
            cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return done.returncode == 0, (done.stdout + done.stderr).strip()


# --- The files of a run -----------------------------------------------------------------------


def write_file(path: Path, text: str) -> None:
    """Replace a file as a whole."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with open(fd, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    except BaseException:
        os.unlink(name)
        raise


@dataclass
class Session:
    """What the events say about one session."""

    name: str
    started: float = 0.0
    limit: float = 0.0  # M, in minutes
    minutes: float | None = None  # how long the GPU was open; None until it is closed
    seen: float = 0.0  # after how many minutes a check found it open and could not close it
    balances: list[float] = field(default_factory=list)
    commit: str | None = None

    @property
    def spent_minutes(self) -> float:
        """How long the GPU counts as open: while nobody has checked, until now or the limit."""
        if self.minutes is not None:
            return self.minutes
        return max(self.seen, min((now() - self.started) / 60, self.limit))

    @property
    def drop(self) -> float:
        """What the balance has lost. Compute units that were bought meanwhile do not hide it."""
        return sum(max(0.0, a - b) for a, b in itertools.pairwise(self.balances))

    @property
    def spent_cu(self) -> float:
        return max(self.spent_minutes / 60 * CU_PER_HOUR, self.drop)


class Folder:
    """The folder of a run: conditions, answers, events, grades, and a folder for each session."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.conditions_file = self.path / "run.json"
        self.answers_file = self.path / "answers.jsonl"
        self.events_file = self.path / "events.jsonl"
        self.grades_file = self.path / "grades.jsonl"

    @property
    def data(self) -> Path:
        return self.path.parent.parent / "data"

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the run. The system drops the lock when this process ends, however it ends."""
        with open(self.path / "lock", "a") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Refused(f"Another command is using {self.path}.") from None
            yield

    def conditions(self) -> dict[str, Any]:
        try:
            return json.loads(self.conditions_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise Refused(f"{self.path} is not the folder of a run: it has no run.json.") from None

    def save_conditions(self, conditions: dict[str, Any]) -> None:
        write_file(self.conditions_file, json.dumps(conditions, indent=2) + "\n")

    def _append(self, path: Path, row: Row) -> None:
        line = json.dumps(row)
        with open(path, "a+b") as file:
            if file.tell() > 0:
                file.seek(-1, os.SEEK_END)
                if file.read(1) != b"\n":
                    line = "\n" + line  # after a line that was cut by a crash
            file.write(line.encode() + b"\n")
            file.flush()
            os.fsync(file.fileno())

    def event(self, kind: str, **data: Any) -> None:
        for name in SECRETS:
            if "reason" in data and (secret := os.environ.get(name)):
                data["reason"] = data["reason"].replace(secret, "[hidden]")
        at = utc(now()).isoformat(timespec="milliseconds")
        self._append(self.events_file, {"at": at, "kind": kind, **data})

    def balance(self, session: str, cu: float | None) -> None:
        if cu is not None:
            self.event("balance", session=session, cu=cu)

    def events(self) -> list[Row]:
        found = []
        if self.events_file.exists():
            for line in self.events_file.read_bytes().split(b"\n"):
                with contextlib.suppress(ValueError):  # a line that was cut by a crash
                    found.append(json.loads(line))
        return found

    def save_answer(self, row: Row) -> None:
        self._append(self.answers_file, row)

    def answers(self, *, repair: bool = False) -> dict[str, Row]:
        """Return the answers by task; `repair` also removes a line that was cut by a crash."""
        if not self.answers_file.exists():
            return {}
        content = self.answers_file.read_bytes()
        complete, _, partial = content.rpartition(b"\n")
        if partial and repair:
            os.truncate(self.answers_file, len(content) - len(partial))
        found = {}
        for number, line in enumerate(complete.split(b"\n") if complete else [], 1):
            try:
                row = json.loads(line)
                found[row["id"]] = row
            except (ValueError, KeyError, TypeError):
                raise Refused(f"{self.answers_file}, line {number}: not an answer.") from None
        return found

    def sessions(self) -> dict[str, Session]:
        found: dict[str, Session] = {}
        for event in self.events():
            if (name := event.get("session")) is None:
                continue
            session = found.setdefault(name, Session(name))
            match event["kind"]:
                case "session":
                    session.started = datetime.fromisoformat(event["at"]).timestamp()
                    session.limit, session.commit = event["limit_minutes"], event["commit"]
                case "balance":
                    session.balances.append(event["cu"])
                case "open":  # even if it was recorded as closed before
                    session.minutes, session.seen = None, event["minutes"]
                case "closed":
                    session.minutes = max(session.minutes or 0.0, session.seen, event["minutes"])
        return found

    def unclosed(self) -> list[str]:
        return [name for name, session in self.sessions().items() if session.minutes is None]

    def spent_cu(self) -> float:
        return sum(session.spent_cu for session in self.sessions().values())

    def close_commands(self) -> int:
        """How often somebody has called `close` for this run."""
        return sum(event["kind"] == "close" for event in self.events())

    def given_up(self) -> set[str]:
        cuts = collections.Counter(e["task"] for e in self.events() if e["kind"] == "cut")
        return {i for i, n in cuts.items() if n >= CUTS_PER_TASK} - self.answers().keys()


# --- Parts ------------------------------------------------------------------------------------


def find_part(part: str) -> Path:
    path = Path(part).expanduser() if part.endswith(".py") else PARTS / f"{part}.py"
    if not path.is_file():
        raise Refused(f"There is no benchmark part {part}: {path} does not exist.")
    return path.resolve()


def load_part(path: Path) -> ModuleType:
    name = f"benchmark_part_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tasks(module: ModuleType, data: Path) -> list[Task]:
    """Return the tasks in the order in which every model gets them."""
    tasks = module.load_tasks(functools.partial(download_file, data=data))
    if not (isinstance(module.MAX_TOKENS, int) and module.MAX_TOKENS > 0 and tasks):
        raise ValueError("a part needs tasks and a positive MAX_TOKENS")
    repeated = [i for i, n in collections.Counter(t["id"] for t in tasks).items() if n > 1]
    if repeated:
        raise ValueError(f"these ids are used more than once: {', '.join(map(str, repeated))}")
    return sorted(tasks, key=lambda task: hashlib.sha256(task["id"].encode()).hexdigest())


def download_file(url: str, sha256: str, data: Path) -> Path:
    sha256 = sha256.lower()
    path = data / f"{sha256[:12]}-{url.partition('?')[0].rpartition('/')[2]}"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path
    data.mkdir(parents=True, exist_ok=True)
    found = hashlib.sha256()
    fd, name = tempfile.mkstemp(dir=data, prefix=".download-")
    try:
        with (
            open(fd, "wb") as file,
            httpx.stream("GET", url, follow_redirects=True, timeout=60) as response,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes():
                found.update(chunk)
                file.write(chunk)
        if found.hexdigest() != sha256:
            raise ValueError(f"{url} has the SHA-256 {found.hexdigest()}, expected {sha256}")
        os.replace(name, path)
    except BaseException:
        os.unlink(name)
        raise
    return path


def grader_identity(path: Path, module: ModuleType, tasks: list[Task]) -> str:
    code = hashlib.sha256(path.read_bytes()).hexdigest()
    more = [module.grader()] if hasattr(module, "grader") else []
    return digest([code, [[task["id"], task.get("info")] for task in tasks], *more])


# --- Closing a session ------------------------------------------------------------------------


class _OwnSettings(Settings):
    """Settings of colab-serve that come from this script, not from the environment or `.env`."""

    @classmethod
    def settings_customise_sources(cls, settings_cls: Any, init_settings: Any, **_: Any) -> Any:
        return (init_settings,)


def caller_settings() -> dict[str, str]:
    return {name: value for name in CALLER_SETTINGS if (value := os.environ.get(name))}


def session_paths(folder: Folder, name: str) -> dict[str, str]:
    """The files that only one session uses, so that closing it cannot reach any other."""
    own = folder.path / "sessions" / name
    return {
        "COLAB_SERVE_STATE_DIR": str(own / "records"),
        "COLAB_SERVE_COLAB_CONFIG_PATH": str(own / "colab.json"),
    }


def make_backend(folder: Folder, name: str = "none") -> ColabCLIBackend:
    values = caller_settings() | session_paths(folder, name)
    return ColabCLIBackend(
        _OwnSettings(**{k.removeprefix("COLAB_SERVE_").lower(): v for k, v in values.items()})
    )


def unit_name(session: str) -> str:
    return f"colab-serve-bench-{session}"


def vm_prefix(session: str) -> str:
    """What the names of all VMs of a session begin with, and of no other VM."""
    return f"bench-{session}-"


def recorded_vms(folder: Folder, session: str) -> set[str]:
    """The VMs that the service of a session has requested and not deleted for certain."""
    records = Path(session_paths(folder, session)["COLAB_SERVE_STATE_DIR"])
    return {path.stem for path in records.glob("*.json")}


async def account_vms(backend: ColabCLIBackend) -> set[str]:
    return {runtime["name"] for runtime in await backend.list_runtimes() if not runtime["cpu"]}


async def read_balance(backend: ColabCLIBackend) -> float | None:
    try:
        return (await backend.get_usage()).balance_cu
    except OSError:
        return None


@contextlib.contextmanager
def stop_signals_held() -> Iterator[None]:
    """Hold stop signals back from this process and the commands it starts; they arrive later."""
    before = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


async def unfinished_sessions(folder: Folder) -> tuple[list[str], str]:
    """The sessions that may have a GPU, now or later, and why the account cannot be read, if so."""
    vms: set[str] = set()
    problem = ""
    try:
        vms = await account_vms(make_backend(folder))
    except (ColabDriverError, OSError) as exc:
        problem = f"Cannot list the GPUs of this account: {exc}"
    names = [
        name
        for name, session in folder.sessions().items()
        if session.minutes is None
        or recorded_vms(folder, name)
        or any(vm.startswith(vm_prefix(name)) for vm in vms)
    ]
    return names, problem


async def close_session(folder: Folder, name: str, *, refused: bool = False) -> bool:
    """End a session, and return whether its GPU is certainly gone.

    Every way out of a run, the `close` command and the timer lead here; it can run any number of
    times. Only the list of the account counts as proof, not that a deletion was accepted or that
    colab-serve has no record of a VM. Until then the timer stays, and it repeats this. `refused`
    says that Colab gave no GPU.
    """
    session = folder.sessions().get(name) or Session(name)
    backend = make_backend(folder, name)
    known = recorded_vms(folder, name)  # only to tell the user
    was_open = gone = False
    problem = ""

    async def open_vms() -> set[str]:
        return {vm for vm in await account_vms(backend) if vm.startswith(vm_prefix(name))}

    def may_appear() -> bool:
        """A record that is left belongs to a request that was cut short: Colab may still obey."""
        limit = session.started + session.limit * 60
        return bool(recorded_vms(folder, name)) and now() < limit

    with stop_signals_held():
        # First, so that nothing can open another GPU. The service also deletes its own.
        command("systemctl", "--user", "stop", f"{unit_name(name)}.service")
        for attempt in range(CLOSE_ATTEMPTS):
            if attempt > 0:
                await asyncio.sleep(CLOSE_RETRY_SECONDS)
            try:
                if still_open := await open_vms():
                    was_open = True
                    known |= still_open
                    for vm in sorted(still_open):
                        await backend.stop_session(vm)
                    still_open = await open_vms()
            except (ColabDriverError, OSError) as exc:
                problem, gone = f" ({exc})", False
                continue
            gone = not still_open
            if gone and not may_appear():
                break
        minutes = max(0.0, now() - session.started) / 60
        if not gone:
            if was_open:
                folder.event("open", session=name, minutes=round(minutes, 3))
            say(
                f"Could not confirm that the GPU is closed{problem}. Name of the VM: "
                f"{', '.join(sorted(known)) or vm_prefix(name) + '...'}. Close it at {COLAB_URL}, "
                f"or run `python scripts/benchmark.py close {folder.path}`."
            )
            return False

        if session.minutes is None or was_open:
            # If it was closed already, that was at the limit at the latest. After that, the
            # balance may have fallen because of other work.
            late = not was_open and minutes > session.limit
            if not late:
                folder.balance(name, await read_balance(backend))
            if not was_open:
                minutes = 0.0 if refused else min(minutes, session.limit)
            folder.event("closed", session=name, minutes=round(minutes, 3))
        if not may_appear():
            command("systemctl", "--user", "stop", f"{unit_name(name)}-close.timer")
    return True


# --- Running ----------------------------------------------------------------------------------


def commit() -> str:
    """The commit of colab-serve, with `-dirty` if files were changed since."""
    describe = ("describe", "--always", "--dirty", "--exclude=*", "--abbrev=40")
    ok, output = command("git", "-C", str(ROOT), *describe)
    return output if ok else "unknown"


def free_port() -> int:
    while True:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        if port not in (8000, 18080):  # the defaults of colab-serve
            return port


def systemd_run(
    unit: str, folder: Folder, options: Iterable[str], env: dict[str, str], cmd: list[str]
) -> None:
    """Start a unit. No value from `env` is on the command line, where every user could read it."""
    _, output = command("systemctl", "--user", "show-environment")
    names = [line.partition("=")[0] for line in output.splitlines()]
    unwanted = [n for n in names if n.startswith("COLAB_SERVE_") and n not in env]
    ok, output = command(
        "systemd-run",
        "--user",
        "--quiet",
        "--collect",
        f"--unit={unit}",
        f"--property=WorkingDirectory={folder.path}",
        f"--property=StandardOutput=append:{folder.path}/service.log",
        f"--property=StandardError=append:{folder.path}/service.log",
        *([f"--property=UnsetEnvironment={' '.join(unwanted)}"] if unwanted else []),
        *options,
        *(f"--setenv={name}" for name in env),
        "--",
        *cmd,
        env={**os.environ, **env},
    )
    if not ok:
        raise SessionLost(f"systemd did not start {unit}: {output[-500:]}")


async def join(coroutines: Iterable[Coroutine[Any, Any, Any]], return_when: str) -> None:
    """Run coroutines at the same time, raise the first error, and leave none of them running."""
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        done, _ = await asyncio.wait(tasks, return_when=return_when)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        done, _ = await asyncio.wait(tasks, timeout=5)
        for task in done:
            task.cancelled() or task.exception()  # otherwise asyncio complains about the others


async def stream_data(response: httpx.Response) -> AsyncIterator[bytes]:
    """The data of the events in a stream. (`aiter_lines` also splits at U+2028 inside of JSON.)"""
    buffer = b""
    async for chunk in response.aiter_bytes():
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield line[5:].strip()


class Runner:
    """Works through the tasks of a run that are left, in one GPU session after another."""

    def __init__(
        self,
        folder: Folder,
        conditions: dict[str, Any],
        tier: GPUTierConfig,
        tasks: list[Task],
        max_cu: float,
    ) -> None:
        self.folder = folder
        self.conditions = conditions
        self.tier = tier
        self.tasks = tasks
        self.max_cu = max_cu
        self.answered = set(folder.answers(repair=True))
        self.failures = 0
        self.closing = self.stop_requested = False
        self.close_commands = folder.close_commands()
        # Of the current session:
        self.name = self.vm = ""
        self.started = self.limit = 0.0
        self.seeds: set[int] = set()
        self.sampling_lock = asyncio.Lock()
        self.sampling_checked = False
        self.service: httpx.AsyncClient

    def left(self) -> list[Task]:
        settled = self.answered | self.folder.given_up()
        return [task for task in self.tasks if task["id"] not in settled]

    def minutes_left(self) -> float:
        return (self.max_cu - self.folder.spent_cu()) / CU_PER_HOUR * 60

    async def run(self) -> None:
        self.main_task = asyncio.current_task()
        for signum in STOP_SIGNALS:
            asyncio.get_running_loop().add_signal_handler(signum, self.on_signal)
        try:
            if await self.check_account():
                self.folder.save_conditions(self.conditions)  # a refused call settles nothing
                await self.run_sessions()
        except asyncio.CancelledError:
            raise Stopped("Stopped by a signal.") from None

    def on_signal(self) -> None:
        self.stop_requested = True
        if not self.closing:
            assert self.main_task is not None
            self.main_task.cancel()

    async def close(self, name: str, *, refused: bool = False) -> None:
        self.closing = True
        try:
            closed = await close_session(self.folder, name, refused=refused)
        except Exception:
            traceback.print_exc()
            closed = False
        self.closing = False
        if not closed:
            raise Unconfirmed("A GPU may still be running.")
        if self.stop_requested:
            raise Stopped("Stopped by a signal.")

    async def check_account(self) -> bool:
        """The last checks before a GPU is requested. Returns whether there is anything to ask."""
        names, problem = await unfinished_sessions(self.folder)
        for name in names:
            say(f"Closing what may be left of session {name}.")
            await self.close(name)
        if problem:
            raise Refused(problem)
        if not self.left():
            return False
        try:
            vms = await account_vms(make_backend(self.folder))
        except (ColabDriverError, OSError) as exc:
            raise Refused(f"Cannot list the GPUs of this account: {exc}") from None
        if vms:
            raise Refused(
                f"This account already has a GPU: {', '.join(sorted(vms))}. This run did not open "
                f"it and leaves it alone. Close it first, for example at {COLAB_URL}."
            )
        if (minutes := self.minutes_left()) < MIN_SESSION_MINUTES:
            raise Refused(
                f"--max-cu {self.max_cu:g} is the limit of the whole run, and {max(0, minutes):.0f} "
                f"minutes are left of it. A session needs {MIN_SESSION_MINUTES:g}."
            )
        return True

    async def run_sessions(self) -> None:
        refusals = fruitless = 0
        while self.left():
            answered = len(self.answered)
            try:
                await self.run_session()
            except NoGpu:
                refusals += 1
                if refusals >= REFUSALS:
                    raise Stopped(f"Colab had no free {GPU} in {refusals} attempts.") from None
                say(f"Colab has no free {GPU}. Trying again in {REFUSAL_WAIT_SECONDS:g} seconds.")
                ends = now() + REFUSAL_WAIT_SECONDS
                while now() < ends:
                    self.check_close_command()
                    await asyncio.sleep(CLOCK_SECONDS)
            except SessionLost as exc:
                say(f"The session has ended: {exc}")
                fruitless = fruitless + 1 if len(self.answered) == answered else 0
                if fruitless >= FRUITLESS_SESSIONS:
                    raise Stopped(f"{fruitless} sessions in a row gave no answer.") from None

    async def run_session(self) -> None:
        """Open a GPU, work through tasks, and close it, whatever happens in between."""
        moment = utc(now())
        self.name = f"{moment:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        (self.folder.path / "sessions" / self.name).mkdir(parents=True)
        balance = await read_balance(make_backend(self.folder, self.name))

        # No `await` from here to the `try`: a stop signal cannot get in between.
        self.check_close_command()
        self.limit = self.minutes_left()
        if self.limit < MIN_SESSION_MINUTES:
            raise Stopped(f"Less than {MIN_SESSION_MINUTES:g} minutes are left of the limit.")
        self.started = now()
        self.vm = ""
        self.seeds.clear()
        self.sampling_checked = False
        self.folder.event(
            "session",
            session=self.name,
            limit_minutes=round(self.limit, 3),
            commit=commit(),
        )
        self.folder.balance(self.name, balance)
        try:
            self.set_timer()
        except SessionLost as exc:
            self.folder.event("closed", session=self.name, minutes=0.0)
            raise Stopped(f"No GPU was requested, because its timer is missing: {exc}") from None
        refused = False
        try:
            port = self.start_service()
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout=httpx.Timeout(30, read=READ_TIMEOUT_SECONDS),
                trust_env=False,  # no proxy
            ) as self.service:
                await join(
                    [self.measure(), self.watch_clock(), self.watch_balance()],
                    asyncio.FIRST_COMPLETED,
                )
        except Exception as exc:
            refused = isinstance(exc, NoGpu)
            self.folder.event("ended", session=self.name, reason=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            await self.close(self.name, refused=refused)
            self.check_close_command()

    def check_close_command(self) -> None:
        """Another GPU must not follow if somebody has called `close` since this run began."""
        if self.folder.close_commands() > self.close_commands:
            raise Stopped("The command `close` has ended the run.")

    def set_timer(self) -> None:
        """Let systemd close the session at the limit, even if this script and the service are gone.

        A timer that counts seconds stands still while the computer sleeps. One with a date does
        not, and runs at once after waking up. It repeats until the closing is confirmed.
        """
        end = utc(self.started + self.limit * 60)
        systemd_run(
            f"{unit_name(self.name)}-close",
            self.folder,
            [
                f"--on-active={round(self.limit * 60)}",
                f"--on-calendar={end:%Y-%m-%d %H:%M:%S} UTC",
                f"--on-unit-inactive={TIMER_RETRY_SECONDS}",
                "--timer-property=AccuracySec=1s",
            ],
            {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **caller_settings()},
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "close",
                str(self.folder.path),
                f"--session={self.name}",
            ],
        )

    def start_service(self) -> int:
        """Start the colab-serve of this session and return its port."""
        port = free_port()
        tier = self.tier.model_copy(update={"fallback_tiers": []})
        env = {
            "PATH": os.environ["PATH"],
            "HOME": os.environ["HOME"],
            **caller_settings(),
            **session_paths(self.folder, self.name),
            "COLAB_SERVE_SESSION_PREFIX": vm_prefix(self.name).removesuffix("-"),
            "COLAB_SERVE_LOCAL_TUNNEL_PORT": str(free_port()),
            "COLAB_SERVE_IDLE_TIMEOUT_SECONDS": str(IDLE_TIMEOUT_SECONDS),
            "COLAB_SERVE_GPU_TIERS": json.dumps({GPU: tier.model_dump()}),
            "COLAB_SERVE_ENABLE_ANTI_LOOP": "false",
        }
        if self.conditions["llama_cpp"]:
            env["COLAB_SERVE_LLAMA_CPP_VERSION"] = self.conditions["llama_cpp"]
        systemd_run(
            unit_name(self.name),
            self.folder,
            [
                f"--property=RuntimeMaxSec={round((self.limit - SERVICE_ENDS_BEFORE) * 60)}",
                "--property=TimeoutStopSec=45",
            ],
            env,
            [
                "systemd-inhibit",
                "--what=idle:sleep",
                "--mode=block",
                "--who=colab-serve benchmark",
                "--why=A Colab GPU is running",
                *(sys.executable, "-m", "colab_serve.cli", "serve"),
                *("--host", "127.0.0.1", "--port", str(port)),
                *("--preset", self.conditions["preset"]),
            ],
        )
        return port

    async def watch_clock(self) -> None:
        # The first check comes before the GPU is requested.
        while now() < self.started + (self.limit - SESSION_ENDS_BEFORE) * 60:
            self.check_close_command()
            await asyncio.sleep(CLOCK_SECONDS)
        raise Stopped("The time that --max-cu allows is over.")

    async def watch_balance(self) -> None:
        """Stop if the balance falls faster than the time allows. It may lag or be unreadable."""
        backend = make_backend(self.folder, self.name)
        while True:
            await asyncio.sleep(BALANCE_SECONDS)
            self.folder.balance(self.name, await read_balance(backend))
            drop = self.folder.sessions()[self.name].drop
            if drop >= self.limit / 60 * CU_PER_HOUR - BALANCE_MARGIN_CU:
                raise Stopped("The balance has fallen by nearly what --max-cu allows.")

    async def measure(self) -> None:
        await self.open_gpu()
        queue = collections.deque(self.left())
        workers = [self.work(queue) for _ in range(min(self.conditions["slots"], len(queue)))]
        await join(workers, asyncio.FIRST_EXCEPTION)
        if self.left():
            raise Stopped("The time for new tasks that --max-cu allows is over.")

    async def open_gpu(self) -> None:
        deadline = time.monotonic() + SERVICE_START_SECONDS
        while True:
            try:
                await self.service.get("/health")
                break
            except httpx.HTTPError as exc:
                if time.monotonic() > deadline:
                    raise SessionLost(f"colab-serve did not start: {exc!r}") from None
            await asyncio.sleep(0.1)

        say(f"Requesting an {GPU}; this takes about 4 minutes.")
        self.check_close_command()
        try:
            response = await self.service.post("/admin/prewarm", json={}, timeout=None)
        except httpx.HTTPError as exc:
            raise SessionLost(f"colab-serve is gone: {exc!r}") from None
        if response.status_code != 200:
            if "TOO_MANY_ACTIVE_RUNTIMES" in response.text:
                raise Stopped(f"This account has another GPU: {response.text[-500:]}")
            if "NO_RUNTIMES" in response.text:
                raise NoGpu(response.text[-500:])
            raise SessionLost(response.text[-1500:])

        status = response.json()
        gpu = status["active_session"]
        self.vm = gpu["session_name"]
        self.folder.event("gpu", session=self.name, vm=self.vm, details=gpu)
        version = gpu["llama_cpp_version"]
        wanted = {
            "preset": (self.conditions["preset"], status["preset"]),
            "GPU": (self.conditions["gpu"], gpu["tier"]),
            "quant": (self.conditions["quant"], gpu["quant"]),
            "slots": (self.conditions["slots"], gpu["parallel_slots"]),
            "context": (self.conditions["context"], gpu["total_ctx"]),
            "llama.cpp": (self.conditions["llama_cpp"] or version, version),
        }
        wrong = [f"{k}: expected {a}, got {b}" for k, (a, b) in wanted.items() if a != b]
        if wrong:
            raise Stopped(f"The GPU is not set up as this run needs it. {'; '.join(wrong)}")
        if not re.fullmatch(r"b[0-9]+", version or ""):
            raise Stopped(f"llama.cpp {version} cannot be selected again for another session.")
        if self.conditions["llama_cpp"] is None:
            self.conditions["llama_cpp"] = version
            self.folder.save_conditions(self.conditions)
        say(f"{gpu['gpu_name']} is ready: llama.cpp {version}, {gpu['parallel_slots']} slots.")

    async def check_sampling(self, tunnel_url: str) -> None:
        """Compare what llama-server used for our requests with what it should use.

        The first complete answer of a session calls this. Others that arrive meanwhile wait at
        the lock, so that none is saved before the check has passed.
        """
        async with self.sampling_lock:
            if self.sampling_checked:
                return
            used = None
            for attempt in range(SAMPLING_READINGS):
                if attempt > 0:
                    await asyncio.sleep(SLOTS_SECONDS)
                if used := await self.read_sampling(tunnel_url):
                    break
            else:
                raise Stopped("llama-server does not show which sampling settings it uses.")
            self.folder.event("sampling", session=self.name, params=used)
            wrong = []
            for key, value in (NO_PENALTY | self.conditions["sampling"]).items():
                seen = used.get(key, None if key in self.conditions["sampling"] else value)
                if seen is None or abs(seen - value) > SAMPLING_TOLERANCE * abs(value):
                    wrong.append(f"{key}: expected {value}, got {seen}")
            if wrong:
                raise Stopped(f"llama-server uses other sampling settings. {'; '.join(wrong)}")
            self.sampling_checked = True

    async def read_sampling(self, tunnel_url: str) -> dict[str, Any] | None:
        """The parameters of a slot that works on one of our requests, or did so last."""
        try:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                slots = (await client.get(f"{tunnel_url}/slots")).json()
            shown = [slot.get("params") or {} for slot in slots]
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):  # or an error message
            return None
        return next((params for params in shown if params.get("seed") in self.seeds), None)

    async def work(self, queue: collections.deque[Task]) -> None:
        """Do one task after another; there is one worker for each slot."""
        while queue and now() < self.started + (self.limit - ASKING_ENDS_BEFORE) * 60:
            task = queue.popleft()
            if await self.ask(task):
                continue
            await asyncio.sleep(RETRY_SECONDS)
            if task["id"] in self.folder.given_up():
                say(f"{task['id']}: given up after {CUTS_PER_TASK} attempts.")
            else:
                queue.appendleft(task)

    async def ask(self, task: Task) -> bool:
        """Send a task and save the answer. Returns False if there is no complete answer."""
        about = {"session": self.name, "task": task["id"]}
        self.folder.event("asked", **about)
        answer, problem, final = None, "", False
        try:
            answer = await self.read_answer(task)
        except Incomplete as exc:
            problem, final = str(exc), 400 <= exc.code < 500
        except (httpx.HTTPError, ValueError) as exc:
            problem = repr(exc)
        # colab-serve replaces a GPU that it has lost, perhaps by one with another llama.cpp.
        gpu = await self.active_gpu()
        lost = gpu.get("session_name") != self.vm
        if lost:
            problem = f"the GPU was lost while answering. {problem}"
        if answer is not None and not problem:
            await self.check_sampling(gpu["tunnel_url"])
            self.folder.save_answer(answer)
            self.answered.add(task["id"])
            self.failures = 0
            tokens, seconds = answer["completion_tokens"], answer["seconds"]
            say(f"{len(self.answered)} answered. {task['id']}: {tokens} tokens, {seconds:.0f} s")
            return True

        self.folder.event("cut", reason=problem, **about)
        say(f"{task['id']}: no complete answer: {problem}")
        self.failures += 1
        if final:
            raise Stopped(f"The request was refused: {problem}")
        if lost:
            raise SessionLost("the GPU was lost.")
        if self.failures >= FAILURES_IN_A_ROW:
            raise Stopped(f"{self.failures} requests in a row gave no complete answer.")
        return False

    async def active_gpu(self) -> dict[str, Any]:
        """What colab-serve says about its GPU; empty if it has none."""
        try:
            return (await self.service.get("/admin/status")).json()["active_session"] or {}
        except (httpx.HTTPError, ValueError):
            return {}

    async def read_answer(self, task: Task) -> Row:
        """Return the answer to a task. Raises Incomplete without one."""
        body = {
            "messages": task["messages"],
            "max_tokens": self.conditions["max_tokens"],
            "seed": task.get("seed", SEED),
            "reasoning_effort": self.conditions["thinking"],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        self.seeds.add(body["seed"])
        text = thinking = ""
        first = finish = usage = None
        began = time.monotonic()
        async with self.service.stream("POST", "/v1/chat/completions", json=body) as response:
            if (status := response.status_code) != 200:
                detail = (await response.aread()).decode(errors="replace")
                raise Incomplete(f"HTTP {status}: {detail[-500:]}", status)
            async for data in stream_data(response):
                if data == b"[DONE]":
                    if finish is None or usage is None:
                        raise Incomplete("the stream has no finish_reason or no usage")
                    return {
                        "id": task["id"],
                        "finish_reason": finish,
                        "text": text,
                        "thinking": thinking,
                        "prompt_tokens": usage["prompt_tokens"],
                        "completion_tokens": usage["completion_tokens"],
                        "seconds": round(time.monotonic() - began, 3),
                        "first_token_seconds": first and round(first - began, 3),
                        "session": self.name,
                        "at": utc(now()).isoformat(timespec="seconds"),
                    }
                event = json.loads(data)
                if error := event.get("error"):
                    code = error.get("code") if isinstance(error, dict) else None
                    code = code if isinstance(code, int) else 0
                    raise Incomplete(f"error in the stream: {json.dumps(error)[-500:]}", code)
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    more_text = delta.get("content") or ""
                    more_thinking = delta.get("reasoning_content") or ""
                    if first is None and (more_text or more_thinking):
                        first = time.monotonic()
                    text += more_text
                    thinking += more_thinking
                    finish = choice.get("finish_reason") or finish
        raise Incomplete("the stream ended without [DONE]")


def make_conditions(
    preset: str, thinking: str | None, part: Path, max_tokens: int, tasks: list[Task]
) -> tuple[dict[str, Any], GPUTierConfig]:
    """Return what has to stay the same during a run, and the GPU tier to request."""
    settings = _OwnSettings(preset=preset, enable_anti_loop=False)
    profile = settings.model_profile
    thinking = thinking or profile.default_reasoning_effort
    if (tier := settings.gpu_tiers.get(GPU)) is None:
        raise Refused(f"{preset} does not run on an {GPU}.")
    if thinking not in profile.reasoning_efforts:
        levels = ", ".join(profile.reasoning_efforts) or "none"
        raise Refused(f"{preset} has no thinking level {thinking}. Its levels: {levels}.")
    # What colab-serve adds to a request by itself.
    request = {"messages": [], "reasoning_effort": thinking}
    sent, _, _ = normalize_chat_payload(request, settings)
    sampling = {k: v for k, v in sent.items() if k not in request}
    del sampling["model"], sampling["chat_template_kwargs"]
    # Apart from the sampling, because llama-server does not show it in /slots.
    tokens = sampling.pop("reasoning_budget_tokens", None)
    message = sampling.pop("reasoning_budget_message", None)
    if not sampling:
        raise Refused(f"The catalog has no sampling settings for {preset} with {thinking}.")
    asked = [[t["id"], t["messages"], t.get("seed", SEED)] for t in tasks]
    conditions = {
        "protocol": PROTOCOL,
        "part": part.stem,
        "part_path": str(part),
        "tasks": digest([asked, max_tokens]),
        "task_count": len(tasks),
        "max_tokens": max_tokens,
        "preset": preset,
        "repo": settings.hf_repo,
        "quant": settings.effective_quant(tier),
        "slots": tier.parallel_slots,
        "context": tier.total_ctx,
        "kv_cache": tier.kv_cache_type,
        "gpu": tier.name,
        "thinking": thinking,
        "sampling": sampling,
        "thinking_budget": None if tokens is None else {"tokens": tokens, "message": message},
        "vm_script": hashlib.sha256(render_bootstrap_script().encode()).hexdigest(),
        "llama_cpp": None,
    }
    return conditions, tier


def match_conditions(folder: Folder, new: dict[str, Any], llama_cpp: str | None) -> dict[str, Any]:
    """Compare the conditions with those of the first call; return the ones that apply."""
    if not folder.conditions_file.exists():
        if folder.answers_file.exists():
            raise Refused(f"{folder.path} has answers, but no run.json that says how they came.")
        return {**new, "llama_cpp": llama_cpp}
    old = folder.conditions()
    # Until a GPU was open, no version is settled.
    new = {**new, "llama_cpp": (llama_cpp if old["llama_cpp"] else None) or old["llama_cpp"]}
    changed = [
        f"  {key}: {old.get(key)} -> {new.get(key)}"
        for key in {**old, **new}
        if old.get(key) != new.get(key) and key != "part_path"
    ]
    if changed:
        raise Refused(
            f"{folder.path} was started under other conditions, so its answers would not be "
            "comparable with new ones:\n" + "\n".join(changed)
        )
    return {**new, "llama_cpp": old["llama_cpp"] or llama_cpp}


def command_run(args: argparse.Namespace) -> int:
    if not (math.isfinite(args.max_cu) and args.max_cu > 0):
        raise Refused("--max-cu has to be a positive number.")
    if args.tasks is not None and args.tasks < 1:
        raise Refused("--tasks has to be positive.")
    try:
        llama_cpp = check_llama_cpp_version(args.llama_cpp)
        caller = {k.removeprefix("COLAB_SERVE_").lower(): v for k, v in caller_settings().items()}
        project = _OwnSettings(**caller).google_cloud_project
    except ValueError as exc:
        raise Refused(str(exc)) from None
    if project is None:
        raise Refused(PROJECT_REQUIRED)
    path = find_part(args.part)
    conditions, tier = make_conditions(args.preset, args.thinking, path, 1, [])

    inhibit = ("systemd-inhibit", "--what=idle:sleep", "--mode=block", "true")
    ok, output = command("systemd-run", "--user", "--quiet", "--wait", "--collect", "--", *inhibit)
    if not ok:
        raise Refused(
            "`systemd-run --user` with `systemd-inhibit` does not work here, and without them "
            f"nothing would close the GPU if this script died: {output[-500:]}"
        )

    runs = args.root.expanduser() / "runs"
    folder = Folder(runs / f"{conditions['part']}-{args.preset}-{conditions['thinking']}")
    folder.path.mkdir(mode=0o700, parents=True, exist_ok=True)
    say(f"Run: {folder.path}")
    with folder.lock():
        try:
            module = load_part(path)
            tasks = load_tasks(module, folder.data)
        except Exception as exc:
            raise Refused(f"Cannot load the part {args.part}: {exc!r}") from exc
        conditions, tier = make_conditions(
            args.preset, args.thinking, path, module.MAX_TOKENS, tasks
        )
        conditions = match_conditions(folder, conditions, llama_cpp)
        requested = tasks[: args.tasks]
        runner = Runner(folder, conditions, tier, requested, args.max_cu)
        asyncio.run(runner.run())
    given_up = {task["id"] for task in requested} - runner.answered
    say(f"{len(requested) - len(given_up)} of {len(requested)} tasks are answered.")
    if given_up:
        raise Stopped(
            f"Given up, because each was cut off {CUTS_PER_TASK} times: "
            f"{', '.join(sorted(given_up))}. Nothing is left to ask."
        )
    return 0


def command_close(args: argparse.Namespace) -> int:
    folder = Folder(args.run)
    if not folder.path.is_dir():
        raise Refused(f"{folder.path} does not exist.")
    names, problem = [args.session], ""
    if args.session is None:
        folder.event("close")  # first, so that a `run` that is still going opens no other GPU
        names, problem = asyncio.run(unfinished_sessions(folder))
    failed = [name for name in names if not asyncio.run(close_session(folder, name))]
    if failed or problem:
        raise Unconfirmed(f"A GPU may still be running. {problem}".strip())
    say(f"Closed: {', '.join(names)}" if names else "No session of this run is open.")
    return 0


# --- Grading ----------------------------------------------------------------------------------


def command_grade(args: argparse.Namespace) -> int:
    folder = Folder(args.run)
    old = folder.conditions()
    with folder.lock():
        if unclosed := folder.unclosed():
            raise Refused(
                f"Nobody has confirmed yet that the GPU of {', '.join(unclosed)} is closed. Run "
                f"`python scripts/benchmark.py close {folder.path}` first."
            )
        # The path is another one if the repository has moved.
        path = find_part(old["part_path"] if Path(old["part_path"]).is_file() else old["part"])
        module = load_part(path)
        tasks = load_tasks(module, folder.data)
        new, _ = make_conditions(old["preset"], old["thinking"], path, module.MAX_TOKENS, tasks)
        if new["tasks"] != old["tasks"]:
            raise Refused("The tasks of the part are not those that were asked in this run.")
        answers = folder.answers()
        if not answers:
            raise Refused("This run has no answers yet.")

        grades: dict[str, Row] = {}
        items = []
        for task in tasks:
            answer = answers.get(task["id"])
            if answer is None:
                continue
            if answer["finish_reason"] == "length":
                grades[task["id"]] = {"correct": False, "detail": "stopped at the token limit"}
            else:
                items.append((task, answer))
        results = module.grade(items) if items else []
        for (task, _), result in zip(items, results, strict=True):
            if not (result["correct"] is None or isinstance(result["correct"], bool)):
                raise ValueError(f"{task['id']}: `correct` is {result['correct']!r}")
            grades[task["id"]] = {"correct": result["correct"], "detail": result.get("detail", "")}
        identity = grader_identity(path, module, tasks)
        write_file(
            folder.grades_file,
            "".join(
                json.dumps({"id": task_id, **grade, "grader": identity}) + "\n"
                for task_id, grade in grades.items()
            ),
        )
    correct = sum(grade["correct"] is True for grade in grades.values())
    undecided = [task_id for task_id, grade in grades.items() if grade["correct"] is None]
    say(f"{correct} of {len(grades)} answers are correct.")
    if undecided:
        say(f"The grader could not decide about {len(undecided)}: {', '.join(undecided)}")
        return 1
    return 0


def command_check(args: argparse.Namespace) -> int:
    module = load_part(find_part(args.part))
    if not hasattr(module, "check"):
        raise Refused(f"The part {args.part} has no known answers to check its grader with.")
    data = args.root.expanduser() / "data"
    rows = module.check(functools.partial(download_file, data=data))
    passed = True
    for expected, name in ((True, "right"), (False, "wrong")):
        known = [row for row in rows if row["expected"] is expected]
        agreed = sum(row["correct"] is expected for row in known)
        say(f"Known to be {name}: {len(known)}. The grader agrees with {agreed}.")
        passed = passed and bool(known) and 100 * agreed >= CHECK_PERCENT * len(known)
    for row in rows:
        if row["correct"] is not row["expected"]:
            say(
                f"  {row['task']}, {row['source']}: expected {row['expected']}, "
                f"got {row['correct']} ({row['detail']})"
            )
    say(f"The grader {'passes' if passed else 'fails'}: it needs {CHECK_PERCENT}% of both.")
    return 0 if passed else 1


# --- Reporting --------------------------------------------------------------------------------


def wilson(correct: int, total: int) -> tuple[float, float]:
    """95% interval of a share."""
    z = statistics.NormalDist().inv_cdf(0.975)
    share, scale = correct / total, 1 + z * z / total
    middle = share + z * z / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def mcnemar(only_first: int, only_second: int) -> float:
    """Exact two-sided p-value for the tasks that only one of two models got right."""
    n = only_first + only_second
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**n)


def table(rows: Iterable[tuple[Any, ...]]) -> str:
    first, *others = [f"| {' | '.join(map(str, row))} |" for row in rows]
    return "\n".join([first, "|---" * (first.count(" | ") + 1) + "|", *others])


def score(correct: int, total: int) -> str:
    low, high = wilson(correct, total)
    share = f"{100 * correct / total:.1f}%"
    return f"{correct}/{total} = {share} (95% interval {100 * low:.1f}-{100 * high:.1f}%)"


@dataclass
class Result:
    """Everything that a report needs to know about a run."""

    folder: Folder
    conditions: dict[str, Any]
    answers: dict[str, Row]
    grades: dict[str, Row]

    @classmethod
    def load(cls, path: Path) -> Result:
        folder = Folder(path)
        conditions, answers = folder.conditions(), folder.answers()
        if not answers:
            raise Refused(f"{folder.path} has no answers yet.")
        lines = folder.grades_file.read_text().splitlines() if folder.grades_file.exists() else []
        grades = {row["id"]: row for row in map(json.loads, lines)}
        return cls(folder, conditions, answers, grades)

    @property
    def graded(self) -> bool:
        return self.answers.keys() <= self.grades.keys()

    @property
    def grader(self) -> str:
        return next(iter(self.grades.values()))["grader"]

    def correct(self, task_id: str) -> bool:
        return self.grades[task_id]["correct"] is True

    def title(self) -> str:
        c = self.conditions
        return f"{c['part']}: {c['preset']}, thinking {c['thinking']}"

    def summary(self) -> str:
        c, answers = self.conditions, list(self.answers.values())
        asked = {e["task"] for e in self.folder.events() if e["kind"] == "asked"}
        given_up = self.folder.given_up()
        settled = self.answers.keys() | given_up
        tokens = [a["completion_tokens"] for a in answers]
        seconds = [a["seconds"] for a in answers]
        sessions = self.folder.sessions().values()
        minutes = sum(s.spent_minutes for s in sessions)
        drop = "could not be read"
        if all(len(s.balances) > 1 for s in sessions if s.minutes != 0):
            drop = f"{sum(s.drop for s in sessions):.2f} CU (of the whole account; may lag behind)"
        spent = f"{self.folder.spent_cu():.2f} CU (at least {CU_PER_HOUR} CU per hour)"
        times = sorted(a["at"] for a in answers)
        budget = c.get("thinking_budget")  # runs from before there was one do not have it
        rows = [
            ("", ""),
            ("Correct", score(sum(map(self.correct, self.answers)), len(answers))),
            ("Stopped at the token limit", sum(a["finish_reason"] == "length" for a in answers)),
            ("Could not be answered", len(given_up)),
            ("Started, not finished", len(asked - settled)),
            (
                "Could not be graded (count as not correct)",
                sum(self.grades[q]["correct"] is None for q in self.answers),
            ),
            ("Never asked", c["task_count"] - len(asked | settled)),
            (
                "Tokens per answer, with thinking",
                f"mean {statistics.fmean(tokens):.0f}, median {statistics.median(tokens):.0f}",
            ),
            (
                "Seconds per answer",
                f"mean {statistics.fmean(seconds):.1f}, median {statistics.median(seconds):.1f}",
            ),
            ("Requests at the same time", c["slots"]),
            ("GPU", c["gpu"]),
            ("Model file", f"{c['repo']}, {c['quant']}"),
            ("Slots x context", f"{c['slots']} x {c['context'] // c['slots']}"),
            ("llama.cpp", c["llama_cpp"]),
            ("Sampling", ", ".join(f"{k} {v}" for k, v in c["sampling"].items())),
            ("Thinking limit", f"{budget['tokens']} tokens" if budget else "none"),
            ("Token limit", c["max_tokens"]),
            ("Seed", f"{SEED}, unless a task has its own"),
            ("First and last answer (UTC)", f"{times[0][:16]}, {times[-1][:16]}"),
            ("colab-serve", ", ".join(sorted({s.commit for s in sessions if s.commit}))),
            ("Protocol", c["protocol"]),
            ("GPU time", f"{minutes:.1f} minutes"),
            ("Fall of the balance", drop),
            ("Cost that counts for the limit", spent),
        ]
        return f"## {self.title()}\n\n{table(rows)}"

    def estimate(self) -> str | None:
        """What the tasks that are left would cost, if there are enough answers to tell."""
        left = self.conditions["task_count"] - len(
            self.answers.keys() | self.folder.given_up()
        )
        if left <= 0 or len(self.answers) < 10:
            return None
        seconds = [a["seconds"] for a in self.answers.values()]
        mean = statistics.fmean(seconds)
        high = mean + 1.96 * statistics.stdev(seconds) / math.sqrt(len(seconds))
        rows: list[tuple[Any, ...]] = [("", "Minutes", "CU")]
        for name, each in (("With the mean time per answer", mean), ("Upper value", high)):
            minutes = OPENING_MINUTES + left * each / self.conditions["slots"] / 60
            cu = minutes / 60 * CU_PER_HOUR
            rows.append((name, f"{minutes:.1f}", f"{cu:.1f}"))
        margin = ASKING_ENDS_BEFORE / 60 * CU_PER_HOUR
        limit = self.folder.spent_cu() + cu + margin
        limit = math.ceil(round(limit * 10, 6)) / 10
        return (
            f"### Estimate for the {left} tasks that are left\n\n{table(rows)}\n\n"
            f"Suggested limit for the whole run: `--max-cu {limit:.1f}`"
        )


def compare(first: Result, second: Result) -> str:
    shared = [task_id for task_id in first.answers if task_id in second.answers]
    if not shared:
        raise Refused("The two runs have no answered task in common.")
    pairs = [(first.correct(i), second.correct(i)) for i in shared]
    only_first, only_second = pairs.count((True, False)), pairs.count((False, True))
    p = mcnemar(only_first, only_second)
    rows = [
        ("", ""),
        ("Tasks that both have answered", len(shared)),
        (first.title(), score(sum(a for a, _ in pairs), len(shared))),
        (second.title(), score(sum(b for _, b in pairs), len(shared))),
        ("Only the first is correct", only_first),
        ("Only the second is correct", only_second),
        ("p (exact McNemar test, two-sided)", f"{p:.2g}"),
    ]
    text = f"## Comparison\n\n{table(rows)}\n\n"
    text += "There is a difference" if p < 0.05 else "No difference was shown"
    text += " (threshold 0.05; in a table with k comparisons it is 0.05/k)."
    versions = first.conditions["llama_cpp"], second.conditions["llama_cpp"]
    if versions[0] != versions[1]:
        text += f"\n\nWarning: the runs used different llama.cpp versions, {' and '.join(versions)}."
    budgets = [result.conditions.get("thinking_budget") for result in (first, second)]
    if budgets[0] != budgets[1]:
        text += f"\n\nWarning: the runs differ in thinking_budget: {budgets[0]} and {budgets[1]}."
    return text


def command_report(args: argparse.Namespace) -> int:
    results = [Result.load(path) for path in (args.run, args.run2) if path is not None]
    if len(results) == 2:
        keys = ("part", "tasks", "gpu", "protocol")
        first, second = results
        wrong = [k for k in keys if first.conditions[k] != second.conditions[k]]
        if first.graded and second.graded and first.grader != second.grader:
            wrong.append("grader")
        if wrong:
            raise Refused(f"These runs cannot be compared. Different: {', '.join(wrong)}.")
    ungraded = [str(result.folder.path) for result in results if not result.graded]
    texts = []
    if not ungraded:
        texts += [result.summary() for result in results]
        if len(results) == 2:
            texts.append(compare(*results))
    texts += [estimate for result in results if (estimate := result.estimate())]
    texts += [f"Not graded yet. Run `python scripts/benchmark.py grade {path}`." for path in ungraded]
    print("\n\n".join(texts))
    return 1 if ungraded else 0


# --- Command line -----------------------------------------------------------------------------


def default_root() -> Path:
    home = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(home) / "colab-serve" / "benchmarks"


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    commands = parser.add_subparsers(required=True)

    run = commands.add_parser("run", help="answer the tasks; opens a GPU and spends compute units")
    run.add_argument("--part", required=True, help="name of a part, or path of a .py file")
    run.add_argument("--preset", required=True, choices=sorted(MODEL_PRESETS), metavar="PRESET")
    run.add_argument(
        "--max-cu", type=float, required=True, help="limit of the whole run, earlier calls included"
    )
    run.add_argument("--thinking", help="thinking level (default: that of the preset)")
    run.add_argument("--tasks", type=int, help="only the first N tasks of the fixed order")
    run.add_argument("--llama-cpp", metavar="bNNNNN", help="llama.cpp release (default: newest)")
    run.add_argument("--root", type=Path, default=default_root(), help="default: %(default)s")
    run.set_defaults(command=command_run)

    check = commands.add_parser("check", help="test the grader of a part with known answers")
    check.add_argument("--part", required=True, help="name of a part, or path of a .py file")
    check.add_argument("--root", type=Path, default=default_root(), help="default: %(default)s")
    check.set_defaults(command=command_check)

    grade = commands.add_parser("grade", help="grade the answers of a run")
    report = commands.add_parser("report", help="write the result of a run, or compare two")
    close = commands.add_parser("close", help="close the GPU of a run that was left open")
    for command_parser, function in (
        (grade, command_grade),
        (report, command_report),
        (close, command_close),
    ):
        command_parser.add_argument("run", type=Path, metavar="RUN", help="folder of the run")
        command_parser.set_defaults(command=function)
    report.add_argument("run2", type=Path, nargs="?", metavar="RUN2")
    close.add_argument("--session", help=argparse.SUPPRESS)  # for the timer
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = make_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        return args.command(args)
    except Refused as exc:
        say(str(exc))
        return 2
    except SandboxError as exc:
        say(f"The sandbox for code does not work, so nothing was graded: {exc}")
        return 2
    except Stopped as exc:
        say(str(exc))
        return 1
    except Unconfirmed as exc:
        say(str(exc))
        return 3
    except Exception:
        traceback.print_exc()
        return 3 if args.command is command_close else 1


if __name__ == "__main__":
    sys.exit(main())
