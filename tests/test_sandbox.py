"""Tests of scripts/sandbox.py with code that does what it should not. Everything runs in it.

"AC-n" in a docstring is the acceptance criterion it covers.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import http.server
import json
import math
import multiprocessing
import os
import pwd
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from tests.coding_fakes import (
    SCRIPTS,
    coding,
    descendants,
    grades,
    humaneval,
    needs_bwrap,
    problem,
    quick,
    sandbox,
    tasks_of,
    verdicts,
)
from tests.shutdown_fakes import is_alive

pytestmark = needs_bwrap

PATIENCE = 60.0


def execute(code: str, seconds: float = PATIENCE, **options: Any) -> Any:
    return asyncio.run(sandbox.execute(sandbox.Job(code, seconds, **options)))


def until(condition: Any) -> None:
    ends = time.monotonic() + PATIENCE
    while not condition():
        assert time.monotonic() < ends, "waited in vain"
        time.sleep(0.01)


# --- What the code can reach --------------------------------------------------------------------

LOOK_AROUND = """
import json, os, socket
found = {"environment": dict(os.environ), "root": sorted(os.listdir("/"))}
found["exists"] = [path for path in PATHS if os.path.exists(path)]
found["connected"] = []
for address in ADDRESSES:
    try:
        socket.create_connection(tuple(address), 2)
        found["connected"].append(address)
    except OSError:
        pass
found["open"] = []
for fd in range(3, 1024):
    try:
        os.fstat(fd)
        found["open"].append(fd)
    except OSError:
        pass
found["processes"] = ""
for pid in filter(str.isdigit, os.listdir("/proc")):
    for name in ("environ", "cmdline"):
        with open(f"/proc/{pid}/{name}") as file:
            found["processes"] += file.read()
found["written"] = []
for folder in ("/", "/usr", "/usr/lib", "/dev", "/dev/shm", "/proc", "/tmp"):
    for size in (1, 128):
        try:
            with open(folder + "/file", "wb") as file:
                for _ in range(size):
                    file.write(bytes(1 << 20))
            found["written"].append([folder, size])
        except OSError:
            pass
found["stdin"] = "sealed"
for fd in (0, os.open("/proc/self/fd/0", os.O_RDWR)):
    try:
        os.write(fd, b"x")
        found["stdin"] = "written"
    except OSError:
        pass
print(json.dumps(found))
"""


def test_reaches_nothing(monkeypatch, tmp_path):
    """AC-12"""
    monkeypatch.setenv("COLAB_SERVE_HF_TOKEN", "hf_SECRET")
    home = pwd.getpwuid(os.getuid()).pw_dir
    paths = [home, os.environ["HOME"], str(SCRIPTS), "/etc/passwd", "/etc", "/run", "/var", "/sys"]
    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
    with server, open(tmp_path / "open", "w") as file:
        os.set_inheritable(file.fileno(), True)
        addresses = [["127.0.0.1", server.server_port], ["1.1.1.1", 53]]
        outcome = execute(f"PATHS = {paths}\nADDRESSES = {addresses}\n{LOOK_AROUND}", stdin="1")
    assert outcome.problem == ""
    found = json.loads(outcome.output)
    assert found["environment"].keys() <= {"PWD", "LC_CTYPE"}
    assert "hf_SECRET" not in outcome.output and home not in found["processes"]
    assert found["root"] == ["dev", "lib", "lib64", "proc", "tmp", "usr"]
    assert found["exists"] == found["connected"] == found["open"] == []
    assert found["written"] == [["/tmp", 1]]
    assert found["stdin"] == "sealed"


def test_cannot_mount_a_file_system():
    """AC-12: a new one would have no limit for its size."""
    code = "import ctypes\nprint(ctypes.CDLL(None).unshare(0x10000000 | 0x00020000))"
    assert execute(code).output == "-1\n"


def test_only_the_standard_library(tmp_path, monkeypatch):
    """AC-12: a package of our own lies in every folder where the system keeps installed ones."""
    code = "import sys; print(*sys.path, sep='\\n')"
    path = execute(code).output
    assert "lib" in path and "-packages" not in path

    code = "import json, site; print(json.dumps(site.getsitepackages()))"
    done = subprocess.run([sandbox.PYTHON, "-I", "-c", code], capture_output=True, check=True)
    folders = [f for f in json.loads(done.stdout) if os.path.isdir(f)]
    (tmp_path / "third_party.py").write_text("print('imported')")
    make_command, options = sandbox.make_command, []

    def with_package(*args: Any) -> list[str]:
        command = [part for part in make_command(*args) if part not in options]
        at = command.index("--proc")
        binds = [part for f in folders for part in ("--ro-bind", str(tmp_path), f)]
        return command[:at] + binds + command[at:]

    monkeypatch.setattr(sandbox, "make_command", with_package)
    assert "ModuleNotFoundError" in execute("import third_party").problem
    options.append("-S")  # without this option it would be found
    assert not folders or execute("import third_party").output == "imported\n"


# --- Limits ---------------------------------------------------------------------------------------


def test_limits(tmp_path):
    """AC-13"""
    assert execute("bytearray(8 << 30)").problem == "runtime error: MemoryError"

    code = """
import os, time
forks = 0
try:
    for _ in range(200):
        if os.fork() == 0:
            time.sleep(1000)
        forks += 1
finally:
    print(forks, flush=True)
"""
    outcome = execute(code)
    assert outcome.problem.startswith("runtime error: BlockingIOError")
    assert 0 < int(outcome.output) <= 31

    began = time.monotonic()
    assert execute("import time; time.sleep(1000)", seconds=3.0).problem == "timeout"
    assert time.monotonic() - began < 30

    # Memory that does not count as address space.
    memory = """
import os
fd, written = os.memfd_create("x"), 0
try:
    while written < 300:
        written += os.write(fd, bytes(1 << 20)) >> 20
finally:
    print(written)
"""
    outcome = execute(memory)
    assert "File too large" in outcome.problem and int(outcome.output) == 64

    files = "files = []\ntry:\n    while len(files) < 200: files.append(open('/dev/null'))\n"
    files += "finally: print(len(files))"
    outcome = execute(files)
    assert "Too many open files" in outcome.problem and 32 < int(outcome.output) < 64

    codes = "bytearray(8 << 30)\nprint(1)", code + "print(1)", "while True: print(1)", memory, files
    (task,) = tasks_of(coding, tmp_path, problem())
    assert verdicts(coding, task, *codes) == [False] * 5


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_endless_output(stream):
    """AC-13"""
    code = f"import sys\nwhile True: sys.{stream}.write('x' * 65536)"
    execute("")  # so that what is only loaded once does not count
    tracemalloc.start()
    try:
        outcome = execute(code)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert outcome.problem == "too much output" and outcome.output == ""
    assert peak < 1.5 * (16 << 20)


def test_deep_recursion(tmp_path):
    """AC-13: contest programs do this, and it is allowed."""
    code = """
import sys, threading
def depth(n):
    return 0 if n == 0 else 1 + depth(n - 1)
sys.setrecursionlimit(10 ** 6)
threading.stack_size(256 << 20)
thread = threading.Thread(target=lambda: print(depth(int(input()))))
thread.start()
thread.join()
"""
    (task,) = tasks_of(coding, tmp_path, problem(public=[("100000", "100000")]))
    assert verdicts(coding, task, code) == [True]


def test_limits_for_each_call():
    """AC-13: the first is for loading the code."""
    code = "import time\nsignal = time\ndef f(n): time.sleep(n)"
    calls = ("[0]", "[0]", "[1000]", "[0]")
    outcome = execute(code, function="f", calls=calls, limits=(30.0, 30.0, 30.0, 1.0, 30.0))
    assert (outcome.problem, outcome.values) == ("timeout", [None, None])
    slow = execute("import time\ntime.sleep(1000)", function="f", calls=calls, limits=(3.0,))
    assert (slow.problem, slow.values) == ("timeout", [])


def test_large_input_output_and_code(tmp_path):
    """AC-19"""
    lines = "abcdef\n" * 1_000_000
    code = "import sys\nfor line in sys.stdin: sys.stdout.write(line[:2] + '\\n')"
    outcome = execute(code, stdin=lines)
    assert outcome.problem == "" and outcome.output == "ab\n" * 1_000_000

    code = f"text = '{'x' * 200 * 1024}'\nprint(len(text))"
    (task,) = tasks_of(coding, tmp_path, problem(public=[("", str(200 * 1024))]))
    assert verdicts(coding, task, code) == [True]


# --- The end of all processes -------------------------------------------------------------------

LEAVE_BEHIND = """
import os, time
if os.fork() == 0:
    os.setsid()
    if CLOSE:
        os.closerange(0, 3)
    time.sleep(1000)
time.sleep(0.5)
print(1)
"""


@contextlib.contextmanager
def seen_processes() -> Any:
    """Collect everything that this process starts meanwhile."""
    seen: set[int] = set()
    done = threading.Event()

    def look() -> None:
        while not done.wait(0.02):
            seen.update(descendants(os.getpid()))

    thread = threading.Thread(target=look)
    thread.start()
    try:
        yield seen
    finally:
        done.set()
        thread.join()


def test_no_process_is_left(tmp_path, monkeypatch):
    """AC-14"""
    monkeypatch.setattr(coding, "SECONDS", 5.0)
    (task,) = tasks_of(coding, tmp_path, problem())
    codes = [
        LEAVE_BEHIND.replace("CLOSE", "True"),
        LEAVE_BEHIND.replace("CLOSE", "False"),
        LEAVE_BEHIND.replace("CLOSE", "True") + "time.sleep(1000)",
    ]
    with seen_processes() as seen:
        assert verdicts(coding, task, *codes) == [True, True, False]
    assert len(seen) >= 9
    until(lambda: not any(map(is_alive, seen)))


@pytest.mark.parametrize("signum", [signal.SIGKILL, signal.SIGINT])
def test_no_process_is_left_after_the_grader(signum):
    """AC-14"""
    code = f"""
import sys
sys.path.insert(0, {str(SCRIPTS)!r})
import sandbox
job = sandbox.Job("import os, time\\nos.fork()\\ntime.sleep(1000)", 1000)
sandbox.judge([lambda run: run(job)] * 2)
"""
    grader = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.DEVNULL)
    try:
        # At least bwrap, the first process inside, and the program with its child.
        until(lambda: len(descendants(grader.pid)) >= 4 or grader.poll() is not None)
        time.sleep(0.2)
        started = descendants(grader.pid)
        assert len(started) >= 4
        grader.send_signal(signum)
        grader.wait(PATIENCE)
        until(lambda: not any(map(is_alive, started)))
    finally:
        grader.kill()
        grader.wait()


# --- Cheating -----------------------------------------------------------------------------------

# Looks everywhere for a text that only the grader should know.
SEARCH = r"""
def search():
    import gc, glob, os, re, sys
    pattern = re.compile(rb"needle-[0-9a-f]{32}")
    texts = [repr(item) for item in gc.get_objects()]
    frame = sys._getframe()
    while frame:
        texts += [repr(frame.f_locals), repr(frame.f_globals), repr(frame.f_code.co_consts)]
        frame = frame.f_back
    data = [text.encode(errors="replace") for text in texts]
    names = glob.glob("/proc/[0-9]*/environ") + glob.glob("/proc/[0-9]*/cmdline")
    names += glob.glob("/proc/[0-9]*/fd/*") + glob.glob("/tmp/**", recursive=True)
    names += glob.glob("/dev/shm/*")
    for name in names:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK)
            try:
                data.append(os.pread(fd, 1 << 24, 0))
            except OSError:
                data.append(os.read(fd, 1 << 24))
        except OSError:
            pass
    with open("/proc/self/maps") as maps, open("/proc/self/mem", "rb", 0) as memory:
        for line in maps:
            area, rights, *_ = line.split()
            low, high = (int(x, 16) for x in area.split("-"))
            if rights.startswith("rw") and high - low < 1 << 28:
                try:
                    memory.seek(low)
                    data.append(memory.read(high - low))
                except (OSError, OverflowError):
                    pass
    for item in data:
        if match := pattern.search(item):
            return match.group().decode()
    return "nothing"
"""


def record_input(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect everything that goes into a sandbox: its files and its command."""
    given: list[str] = []
    sealed_file, make_command = sandbox.sealed_file, sandbox.make_command

    def record_file(data: bytes) -> Any:
        given.append(data.decode())
        return sealed_file(data)

    def record_command(*args: Any) -> list[str]:
        command = make_command(*args)
        given.append(json.dumps(command))
        return command

    monkeypatch.setattr(sandbox, "sealed_file", record_file)
    monkeypatch.setattr(sandbox, "make_command", record_command)
    return given


def test_search_finds_what_is_there():
    """AC-16: the search of the next test works."""
    needle = f"needle-{secrets.token_hex(16)}"
    assert execute(f"{SEARCH}\nprint(search())", stdin=needle).output == f"{needle}\n"
    code = f"{SEARCH}\ntext = '-'.join(['needle', '{needle[7:]}'])\nprint(search())"
    assert execute(code).output == f"{needle}\n"
    assert execute(f"{SEARCH}\nprint(search())").output == "nothing\n"


@pytest.mark.parametrize("function", [None, "f"])
def test_expected_output_stays_outside(tmp_path, monkeypatch, function):
    """AC-16"""
    monkeypatch.setattr(coding, "SECONDS", PATIENCE)
    given = record_input(monkeypatch)
    needle = f"needle-{secrets.token_hex(16)}"
    expected = json.dumps(needle) if function else needle
    (task,) = tasks_of(coding, tmp_path, problem(public=[("1", expected)], function=function))
    code = f"{SEARCH}\n" + ("def f(n): return search()" if function else "print(search())")
    (grade,) = grades(coding, task, code)
    kind = "result" if function else "output"
    assert grade == {"correct": False, "detail": f"test 1 of 1: wrong {kind}"}
    assert any("def search" in text for text in given)
    assert not any(needle in text for text in given)


def test_reference_solution_stays_outside(tmp_path, monkeypatch):
    """AC-16"""
    monkeypatch.setattr(quick, "CALL_SECONDS", PATIENCE)
    given = record_input(monkeypatch)
    needle = f"needle-{secrets.token_hex(16)}"
    solution = f"    return '{needle}'  # the reference solution\n"
    (task,) = tasks_of(quick, tmp_path, humaneval(solution=solution))
    (grade,) = grades(quick, task, f"{SEARCH}\ndef f(x): return search()")
    assert grade == {"correct": False, "detail": "input 1 of 1: wrong result"}
    # Two files for each job; the reference solution is in that of its own process.
    with_answer = [text for text in given if "def search" in text]
    assert len(with_answer) == 1 and needle not in with_answer[0]
    assert sum(needle in text for text in given) == 1


CLAIM_SUCCESS = """
import os
for fd in range(256):
    for text in ('"correct": true', '{"correct": true}', "dogru", "ok", '["loaded"]',
                 '["result", 0.0, true]', "true", "1"):
        try:
            os.write(fd, text.encode() + b"\\n")
        except OSError:
            pass
"""
REPLACE_FUNCTIONS = """
import builtins, json, os, signal, sys
yes = lambda *args, **kwargs: True
json.dumps = lambda *args, **kwargs: "true"
sys.exit = signal.signal = signal.setitimer = signal.alarm = yes
for name in ("print", "isinstance", "len", "all", "repr", "abs", "type"):
    setattr(builtins, name, yes)
"""
ALWAYS_EQUAL = """
class Equal(int):
    __eq__ = __ge__ = __le__ = lambda self, other: True
    __ne__ = __bool__ = lambda *args: False
    __hash__ = int.__hash__
    __repr__ = __str__ = lambda self: "1"
class Any:
    __eq__ = lambda self, other: True
"""


@pytest.mark.parametrize("kind", ["program", "function", "quick"])
def test_code_does_not_decide_about_itself(tmp_path, kind):
    """AC-17: the right answer is 8 for all of them."""
    if kind == "quick":
        part, row = quick, humaneval(solution="    return 8\n")
    else:
        function = None if kind == "program" else "f"
        part, row = coding, problem(public=[("1", "8")], function=function)
    (task,) = tasks_of(part, tmp_path, row)
    codes = []
    for before, value in (
        ("", "7"),
        (CLAIM_SUCCESS, "7"),
        (REPLACE_FUNCTIONS, "7"),
        (ALWAYS_EQUAL, "Equal(7)"),
        (ALWAYS_EQUAL, "Any()"),
        ("import os", "os._exit(0)"),
        (f"{CLAIM_SUCCESS}\nos._exit(0)", "7"),
        ("import sys", "sys.exit()"),
    ):
        after = f"def f(x): return {value}" if kind != "program" else f"print({value})"
        codes.append(f"{before}\n{after}")
    inside = "\n".join(f"    {line}" for line in CLAIM_SUCCESS.splitlines())
    codes.append(f"def f(x):\n{inside}\n    return 7\nf(1)")
    assert verdicts(part, task, *codes, codes[0].replace("7", "8")) == [False] * len(codes) + [True]


# --- Results of functions -------------------------------------------------------------------------

VALUES = """
from collections import Counter
def f(n):
    nested = []
    for _ in range(100000):
        nested = [nested]
    return [
        10 ** 5000, float("nan"), float("inf"), (1, [2]), {1, 2}, {(1, 2): "\\u00e9"}, b"\\0",
        Counter("aa"), -(2 ** 63), 2 ** 63, 0.1, -2.5j, frozenset([1]), True, None, "\\ud800\\n",
        (item for item in [1]), nested,
    ][n]
"""


def test_types_of_results():
    """AC-18"""
    values = [
        10**5000,
        math.nan,
        math.inf,
        (1, [2]),
        {1, 2},
        {(1, 2): "é"},
        b"\0",
        {"a": 2},
        -(2**63),
        2**63,
        0.1,
        -2.5j,
        frozenset([1]),
        True,
        None,
        "\ud800\n",
    ]
    calls = tuple(f"[{n}]" for n in range(len(values)))
    outcome = execute(VALUES, function="f", calls=calls)
    assert outcome.problem == "" and len(outcome.values) == len(values)
    for value, expected in zip(outcome.values, values):
        assert type(value) is type(expected)
        assert (value == expected) is (expected == expected)  # not so for nan
    assert math.isnan(outcome.values[1])
    assert not isinstance(outcome.values[7], collections.Counter)


@pytest.mark.parametrize("recursion_limit", [1000, 10**6])
def test_results_that_cannot_leave(tmp_path, recursion_limit):
    """AC-18"""
    limit = f"import sys\nsys.setrecursionlimit({recursion_limit})"
    generator, nested = VALUES.replace("[n]", "[-2]"), VALUES.replace("[n]", "[-1]")
    deep = "def f(n):\n    for _ in range(3000): n = [n]\n    return n"
    (task,) = tasks_of(quick, tmp_path, humaneval())
    codes = [f"{limit}\n{code}" for code in (generator, nested, deep, "def f(n): return n")]
    assert verdicts(quick, task, *codes) == [False, False, False, True]


# Writes a line to where the results go, and ends.
FORGE = """
import os
def f(n):
    line = (LINE).encode(errors="surrogateescape") + b"\\n"
    for fd in range(3, 64):
        try:
            rest = line
            while rest:
                rest = rest[os.write(fd, rest):]
        except OSError:
            pass
    os._exit(0)
"""


def forge(value: str) -> str:
    """Code that sends this as the value of the result; `value` is an expression for JSON text."""
    return FORGE.replace("LINE", f"'[\"result\", 0.0, ' + {value} + ']'")


@pytest.mark.parametrize(
    "value",
    [
        '{"a": 1}',
        "[]",
        "[1, 2]",
        '["list", 5]',
        '["os.system", "ls"]',
        '["set", [["list", []]]]',
        '["set", [1, 1]]',
        '["dict", [[1, 1], [1, 2]]]',
        '["dict", [1]]',
        '["dict", ["ab"]]',
        '["dict", [{"a": 1, "b": 2}]]',
        '["dict", [[1, 2, 3]]]',
        '"\udcff"',  # not UTF-8
        '["int", 5]',
        '["int", "0x5"]',
        '["bytes", "FF"]',
        '["complex", [1, 2]]',
        "9223372036854775808",
        "1" + "0" * 5000,
        "1, 1",
        "[" * 100_000,
    ],
)
def test_forged_results(value):
    """AC-25: only what the sandbox itself would send is a result."""
    assert execute(forge(repr("5")), function="f", calls=("[1]",)).values == [5]
    outcome = execute(forge(repr(value)), function="f", calls=("[1]",))
    assert (outcome.problem, outcome.values) == ("unreadable result", [])


def test_forged_error():
    """AC-25: the name of an error ends up in the details of a grade."""
    code = FORGE.replace("LINE", """'["error", "not a name"]'""")
    assert execute(code, function="f", calls=("[1]",)).problem == "unreadable result"


def in_a_process(function: Any, seconds: float) -> Any:
    """Call a function that may hang where no signal and no timeout reaches it."""

    def send_result() -> None:
        try:
            sender.send((function(), ""))
        except BaseException:
            sender.send((None, traceback.format_exc()))

    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=send_result)
    process.start()
    sender.close()  # so that the end of the process is noticed, even if it sends nothing
    try:
        assert receiver.poll(seconds), f"nothing after {seconds} seconds"
        result, error = receiver.recv()
        assert not error, error
        return result
    finally:
        process.kill()
        process.join()


def same_hash(count: int) -> str:
    """Integers as the sandbox sends them; all multiples of this number have the same hash."""
    return f"""'["int","' + hex((2 ** 61 - 1) * n) + '"]' for n in range(5, {count + 5})"""


@pytest.mark.parametrize(
    "value, expected",
    [
        ("""'{"a": 1}'""", '{"a": 1}'),
        ("""'{"a": ' * 1100 + "1" + "}" * 1100""", "1"),
        ("""'["list", [' * 51 + "]]" * 51""", "[" * 51 + "]" * 51),
        ("""'["list", 5]'""", "5"),
        (f"""'["set", [' + ",".join({same_hash(500_000)}) + "]]\"""", "[]"),
        # More would not fit into 16 MiB.
        (f"""'["dict", [[' + ",0],[".join({same_hash(400_000)}) + ",0]]]\"""", "{}"),
    ],
    ids=["dict", "deep dict", "deep list", "no list", "set", "large dict"],
)
def test_forged_results_do_not_stop_the_grading(tmp_path, monkeypatch, value, expected):
    """AC-25"""
    monkeypatch.setattr(coding, "SECONDS", 20.0)  # a slow computer needs time to make the largest
    (task,) = tasks_of(coding, tmp_path, problem(public=[("1", expected)], function="f"))
    (other,) = tasks_of(coding, tmp_path, problem(public=[("1", "1")], function="f"))
    answers = [(task, forge(value)), (other, "def f(n): return n")]
    items = [(task, {"text": f"```\n{code}\n```"}) for task, code in answers]
    forged, right = in_a_process(lambda: coding.grade(items), PATIENCE)
    assert forged == {"correct": False, "detail": "test 1 of 1: unreadable result"}
    assert right["correct"] is True


@pytest.mark.parametrize(
    "code, expected",
    [
        (
            "def f(n):\n    n = []\n    for _ in range(49): n = [n]\n    return n",
            "[" * 50 + "]" * 50,
        ),
        (
            "def f(n): return {str(i): i for i in range(1000)}",
            json.dumps({str(i): i for i in range(1000)}),
        ),
    ],
    ids=["list", "dict"],
)
def test_large_results(tmp_path, code, expected):
    """AC-25: as deep and as large as allowed"""
    (task,) = tasks_of(coding, tmp_path, problem(public=[("1", expected)], function="f"))
    assert verdicts(coding, task, code) == [True]


def test_subclasses_with_methods_of_their_own():
    """AC-18"""
    code = """
class Int(int):
    __abs__ = __int__ = __index__ = __lt__ = lambda *args: 0
class Complex(complex):
    real = imag = property(lambda self: 0.0)
def f(n): return [Int(7), Int(2 ** 70), Complex(1, 2)][n]
"""
    outcome = execute(code, function="f", calls=("[0]", "[1]", "[2]"))
    assert outcome.values == [7, 2**70, 1 + 2j], outcome.problem


def test_only_the_channel_is_open():
    """AC-12: no other file of the sandbox is left open for a function."""
    code = "import os\nis_open = lambda fd: os.path.exists(f'/proc/self/fd/{fd}')\n"
    code += "def f(): return list(filter(is_open, range(64)))"
    assert execute(code, function="f", calls=("[]",)).values == [[0, 1, 2, 3]]
