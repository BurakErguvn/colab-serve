"""Run code that nobody has checked: answers of a model, or solutions from the internet.

The code runs in `bwrap` (bubblewrap) with the system's /usr/bin/python3 and its standard library;
installed packages cannot be imported, so that an answer gets the same grade on every computer. It
sees /usr and an empty /tmp, but no network, no other files, no environment variables and no process
outside. Memory, time, processes and output are limited. If the sandbox does not work,
`SandboxError` ends the grading: that is never the fault of an answer, and there is no way to run
the code without the sandbox.

Whether an answer is right is decided outside. Only the code and its input go in, so the code cannot
find the expected output. What comes out is data, however the code has changed Python in there.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

PYTHON = "/usr/bin/python3"
MEMORY_BYTES = 4 << 30  # address space of each process
PROCESSES = 32  # together with threads, in one sandbox
TMP_BYTES = 64 << 20
FILE_BYTES = 64 << 20  # of each file, also of those that exist only in memory
OPEN_FILES = 64  # of each process
OUTPUT_BYTES = 16 << 20  # unless a job says otherwise
TIMEOUT = "timeout"
# Of the results of a function. Members with the same hash would take quadratic time.
MAX_DEPTH = 50
MAX_MEMBERS = 1000  # of each set or dict

# From linux/fcntl.h: not every build of Python has them. Against further seals, and against
# shrinking, growing and writing.
F_ADD_SEALS = 1033
ALL_SEALS = 0x1 | 0x2 | 0x4 | 0x8

# This part runs inside, with whatever Python 3 the system has. It announces with a byte that the
# sandbox works, and then runs the code. A program uses stdin and stdout as usual. The results of a
# function leave as lines of JSON, with the name of its type at every value that JSON does not know.
RUNNER = r'''
import json, os, resource, site, sys, threading, time, types

def encode(value):
    if value is None or isinstance(value, (bool, str, float)):
        return value
    if isinstance(value, int):
        value = int.__int__(value)
        return value if abs(value) < 1 << 63 else ["int", hex(value)]
    if isinstance(value, complex):
        return ["complex", [complex.real.__get__(value), complex.imag.__get__(value)]]
    if isinstance(value, bytes):
        return ["bytes", bytes.hex(value)]
    for kind in (list, tuple, set, frozenset):
        if isinstance(value, kind):
            return [kind.__name__, [encode(item) for item in kind.__iter__(value)]]
    if isinstance(value, dict):
        return ["dict", [[encode(k), encode(v)] for k, v in dict.items(value)]]
    raise TypeError("cannot return a " + type(value).__name__)

def set_limit(kind, value, needed=False):
    hard = resource.getrlimit(kind)[1]
    if hard != resource.RLIM_INFINITY and hard < value:
        if needed:
            sys.exit(f"a limit of this computer is too low: {needed} {hard}, needed {value}")
        value = hard
    resource.setrlimit(kind, (value, value))

def thread_failed(args, show=threading.excepthook):
    if args.exc_type is not SystemExit:
        show(args)
        sys.stderr.flush()
        os._exit(1)

def load(job, space):
    exec(job["prelude"], space)
    try:
        exec(compile(job["code"], "solution.py", "exec", dont_inherit=True), space)
    except SystemExit:
        pass

def call_function(job, space):
    results = open(os.dup(1), "wb")
    null = os.open("/dev/null", os.O_RDWR)
    os.dup2(null, 1)
    os.dup2(null, 2)
    os.close(null)
    def send(*row):
        results.write(json.dumps(row).encode() + b"\n")
        results.flush()
    try:
        load(job, space)
        function = eval(job["function"], space)
        send("loaded")
        for call in job["calls"]:
            arguments = json.loads(call)
            began = time.perf_counter()
            value = function(*arguments)
            seconds = time.perf_counter() - began
            send("result", seconds, encode(value))
    except BaseException as error:
        send("error", type(error).__name__)
    os._exit(0)

ready, job = map(int, sys.argv[1:])
sys.argv = ["solution.py"]
with open(job, "rb") as file:
    job = json.load(file)
set_limit(resource.RLIMIT_AS, MEMORY_BYTES, needed="address space")
set_limit(resource.RLIMIT_NPROC, PROCESSES, needed="processes")
set_limit(resource.RLIMIT_FSIZE, FILE_BYTES)
set_limit(resource.RLIMIT_NOFILE, OPEN_FILES)
set_limit(resource.RLIMIT_CORE, 1)  # 0 would still start a program of the host that collects dumps
threading.excepthook = thread_failed
site.setquit()  # exit() and quit(), which -S leaves out together with the installed packages
module = sys.modules[job["module"]] = types.ModuleType(job["module"])
os.write(ready, b"1")
os.close(ready)
if job["function"]:
    call_function(job, module.__dict__)
load(job, module.__dict__)
'''
for _name in ("MEMORY_BYTES", "PROCESSES", "FILE_BYTES", "OPEN_FILES"):
    RUNNER = RUNNER.replace(_name, str(globals()[_name]))


class SandboxError(Exception):
    """The sandbox does not work here. This says nothing about the code that should have run."""


@dataclass(frozen=True)
class Job:
    """A program that reads `stdin`, or with `function`, calls of a function that `code` defines."""

    code: str
    seconds: float  # for everything, from the start of the process
    stdin: str = ""
    prelude: str = ""  # runs before the code, in the same namespace
    module: str = "__main__"  # the `__name__` that the code sees
    function: str = ""  # an expression that gives the function once the code has run
    calls: tuple[str, ...] = ()  # the arguments of each call, a list in JSON
    limits: tuple[float, ...] = ()  # seconds for loading the code, and for each call
    output_bytes: int = OUTPUT_BYTES  # with more, the code is stopped


@dataclass
class Outcome:
    problem: str = ""  # why the code did not run to its end
    output: str = ""  # of a program
    values: list[Any] = field(default_factory=list)  # of the calls that have returned
    seconds: list[float] = field(default_factory=list)  # as measured inside; only for trusted code
    output_bytes: int = 0


Run = Callable[[Job], Awaitable[Outcome]]


def sealed_file(data: bytes) -> BinaryIO:
    """Return a file in memory that the sandbox can read, but not change or make larger."""
    fd = os.memfd_create("sandbox", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    with open(fd, "wb", closefd=False) as file:
        file.write(data)
    fcntl.fcntl(fd, F_ADD_SEALS, ALL_SEALS)
    os.lseek(fd, 0, os.SEEK_SET)
    return open(fd, "rb")


def make_command(bwrap: str, ready: int, job: int) -> list[str]:
    return [
        bwrap,
        *("--unshare-all", "--die-with-parent", "--new-session", "--clearenv"),
        # Or else the code could mount a file system of its own, without a limit for its size.
        *("--unshare-user", "--disable-userns"),
        *("--ro-bind", "/usr", "/usr"),
        *("--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"),
        *("--proc", "/proc", "--dev", "/dev", "--remount-ro", "/dev"),
        *("--size", str(TMP_BYTES), "--tmpfs", "/tmp", "--chdir", "/tmp", "--remount-ro", "/"),
        *(PYTHON, "-I", "-S", "-X", "utf8", "-c", RUNNER, str(ready), str(job)),
    ]


async def execute(job: Job) -> Outcome:
    """Run a job in a sandbox of its own, of which nothing is left afterwards."""
    if (bwrap := shutil.which("bwrap")) is None:
        raise SandboxError("there is no command `bwrap`. Install bubblewrap; it needs Linux.")
    inside = ("code", "prelude", "module", "function", "calls")
    content = {name: getattr(job, name) for name in inside}
    ready, ready_inside = os.pipe()
    try:
        os.set_blocking(ready, False)
        with (
            sealed_file(json.dumps(content).encode()) as job_file,
            sealed_file(job.stdin.encode()) as stdin,
        ):
            command = make_command(bwrap, ready_inside, job_file.fileno())
            fds = (ready_inside, job_file.fileno())
            code, problem, output, errors = await _communicate(command, fds, stdin, job)
        try:
            started = os.read(ready, 1) == b"1"
        except BlockingIOError:
            started = False
    finally:
        os.close(ready)
        os.close(ready_inside)
    message = errors.decode(errors="replace").strip()
    if not started:
        raise SandboxError(problem or message[-500:] or f"bwrap ended with exit code {code}")
    if code < 0 and not problem:
        raise SandboxError(f"bwrap was ended by signal {-code}")
    if code > 0 and not problem:
        last = "".join(c if c.isprintable() else "?" for c in message.rpartition("\n")[2][:200])
        problem = f"runtime error: {last or f'exit code {code}'}"
    if job.function:
        return read_results(output, len(job.calls), problem)
    return Outcome(problem, output.decode(errors="replace"))


async def _communicate(
    command: list[str], fds: tuple[int, ...], stdin: BinaryIO, job: Job
) -> tuple[int, str, bytearray, bytearray]:
    """Return the exit code, the limit that was exceeded if any, stdout, and stderr."""
    loop = asyncio.get_running_loop()
    ends = loop.time() + job.seconds
    pipe = asyncio.subprocess.PIPE
    try:
        # The environment is empty here, because /proc/1/environ inside shows that of bwrap.
        process = await asyncio.create_subprocess_exec(
            *command, env={}, stdin=stdin, stdout=pipe, stderr=pipe, pass_fds=fds
        )
    except OSError as exc:
        raise SandboxError(f"cannot start bwrap: {exc}") from exc
    assert process.stdout is not None and process.stderr is not None
    problem, size, lines = "", 0, 0
    output, errors = bytearray(), bytearray()

    def kill(why: str) -> None:
        nonlocal problem
        problem = problem or why
        with contextlib.suppress(ProcessLookupError):
            process.kill()  # everything inside dies with it

    def start_timer() -> asyncio.TimerHandle:
        step = job.limits[lines] if lines < len(job.limits) else job.seconds
        return loop.call_at(min(ends, loop.time() + step), kill, TIMEOUT)

    async def read(stream: asyncio.StreamReader, target: bytearray) -> None:
        nonlocal size, lines, timer
        while chunk := await stream.read(1 << 16):
            size += len(chunk)
            if size > job.output_bytes:
                kill("too much output")
                output.clear()
                errors.clear()
            if problem:
                continue
            target += chunk
            if job.limits and target is output and b"\n" in chunk:
                lines += chunk.count(b"\n")
                timer.cancel()
                timer = start_timer()

    timer = start_timer()
    try:
        reading = read(process.stdout, output), read(process.stderr, errors)
        *_, code = await asyncio.gather(*reading, process.wait())
    finally:
        timer.cancel()
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()
    return code, problem, output, errors


def decode(value: Any, depth: int = 1) -> Any:
    """The opposite of `encode` in the runner, for what `encode` produces and nothing else."""
    if value is None or isinstance(value, (bool, str, float)):
        return value
    if isinstance(value, int) and abs(value) < 1 << 63:
        return value
    match value:
        case ["int", str(digits)]:
            number = int(digits, 16)
            if abs(number) >= 1 << 63 and digits == hex(number):
                return number
        case ["complex", [float(real), float(imaginary)]]:
            return complex(real, imaginary)
        case ["bytes", str(digits)]:
            data = bytes.fromhex(digits)
            if digits == data.hex():
                return data
        case ["list" | "tuple" as kind, list(items)] if depth <= MAX_DEPTH:
            members = [decode(item, depth + 1) for item in items]
            return members if kind == "list" else tuple(members)
        case ["set" | "frozenset" | "dict" as kind, list(items)] if (
            depth <= MAX_DEPTH and len(items) <= MAX_MEMBERS
        ):
            if kind == "dict":
                if not all(isinstance(pair, list) and len(pair) == 2 for pair in items):
                    raise ValueError("not the members of a dict")
                made = {decode(k, depth + 1): decode(v, depth + 1) for k, v in items}
            else:
                made = (set if kind == "set" else frozenset)(decode(i, depth + 1) for i in items)
            if len(made) == len(items):
                return made
    raise ValueError("not a value that the runner sends")


def read_results(output: bytes, calls: int, problem: str) -> Outcome:
    """Read what the runner has sent. The code may have written anything in between."""
    outcome = Outcome(problem, output_bytes=len(output))
    *lines, rest = output.split(b"\n")
    try:
        for number, line in enumerate(lines):
            match json.loads(line):
                case ["loaded"] if number == 0:
                    pass
                case ["result", float(seconds), value] if number > 0:
                    outcome.values.append(decode(value))
                    outcome.seconds.append(seconds)
                case ["error", str(name)] if name.isidentifier() and not problem:
                    outcome.problem = f"runtime error: {name[:100]}"
                case _:
                    raise ValueError("not a line of the runner")
    except Exception:  # broken or nested too deeply; a RecursionError is possible, for example
        outcome.problem = problem or "unreadable result"
        return outcome
    if not outcome.problem and (rest or len(outcome.values) != calls):
        outcome.problem = "no result"
    return outcome


async def verify() -> str:
    """Return the version of Python in the sandbox, after a program has shown that it works."""
    code = "import sys\nprint('%d.%d' % sys.version_info[:2])"
    outcome = await execute(Job(code, seconds=30.0))
    if outcome.problem or not re.fullmatch(r"\d+\.\d+\n", outcome.output):
        raise SandboxError(f"a test program failed: {outcome.problem or outcome.output[:200]!r}")
    return outcome.output.strip()


def identity() -> str:
    """What the grades depend on besides the part: this file, and the version of Python inside."""
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return f"sandbox {code}, Python {asyncio.run(verify())}"


def judge(judges: Iterable[Callable[[Run], Awaitable[Any]]]) -> list[Any]:
    """Await all judges and return their results. Each gets a function that runs a job.

    A few sandboxes at the same time can slow each other down. A job that takes too long therefore
    runs once more after all other judges have ended, or wait for the same, and that counts.
    """
    return asyncio.run(_judge(list(judges)))


async def _judge(judges: list[Callable[[Run], Awaitable[Any]]]) -> list[Any]:
    await verify()
    together = asyncio.Semaphore(max(1, min(4, (os.cpu_count() or 1) // 2)))
    alone = asyncio.Semaphore(1)
    quiet = asyncio.Event()
    left = len(judges)  # those that have not ended and do not wait to be alone

    async def one(judge: Callable[[Run], Awaitable[Any]]) -> Any:
        turn: asyncio.Semaphore | None = None

        def leave() -> None:
            nonlocal turn, left
            if turn is together:
                left -= 1
                if left == 0:
                    quiet.set()
            if turn is not None:
                turn.release()
            turn = None

        async def run(job: Job) -> Outcome:
            nonlocal turn
            outcome = await execute(job)
            if outcome.problem != TIMEOUT:
                return outcome
            if turn is together:
                leave()
                await quiet.wait()
                await alone.acquire()
                turn = alone  # until this judge ends
            return await execute(job)

        await together.acquire()
        turn = together
        try:
            return await judge(run)
        finally:
            leave()

    return await asyncio.gather(*map(one, judges))
