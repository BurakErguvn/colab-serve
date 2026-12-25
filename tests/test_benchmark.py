"""Tests of scripts/benchmark.py. "AC-n" in a docstring is the acceptance criterion it covers.

The tests with a GPU run the real colab-serve with fake `colab`, `ssh` and systemd commands (see
benchmark_fakes.py). Nothing here uses the network or opens a Colab session.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest

from tests.api_fakes import PROJECT
from tests.benchmark_fakes import BenchCommands
from tests.shutdown_fakes import is_alive

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark", SCRIPT)
benchmark = sys.modules["benchmark"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

QWEN, NEMOTRON = "qwen4-35b-a3b", "nemotron-cascade-3-30b"
ORDER = ["d", "c", "b", "e", "a"]  # by the SHA-256 of the ids
FOREIGN = "foreign-1"
HF_TOKEN = "hf_SECRET"
NO_RUNTIMES = {"code": 9, "message": "", "details": [{"reason": "NO_RUNTIMES"}]}
TOO_MANY = {"code": 9, "message": "", "details": [{"reason": "TOO_MANY_ACTIVE_RUNTIMES"}]}

# So that no test waits. The limits themselves stay as they are.
SHORT = {
    "CLOCK_SECONDS": 0.05,
    "CLOSE_RETRY_SECONDS": 0.05,
    "REFUSAL_WAIT_SECONDS": 0.05,
    "RETRY_SECONDS": 0.05,
    "SLOTS_SECONDS": 0.02,
}
PATIENCE = 60.0  # for a slow computer; a test that works never waits this long

PART = '''
MAX_TOKENS = 1000

def load_tasks(download):
    return [dict(id=i, messages=[dict(role="user", content=i)], info=dict(answer="Answer to " + i))
            for i in {ids!r}]

def grade(items):
    return [dict(correct=row["text"] == task["info"]["answer"], detail=row["text"]) for task, row in items]
'''

# Runs the script as a process of its own, with other constants.
WRAPPER = """
import json, sys
sys.path.insert(0, sys.argv[1])
import benchmark
vars(benchmark).update(json.loads(sys.argv[2]))
sys.exit(benchmark.main(sys.argv[3:]))
"""


def until(condition: Callable[[], Any], what: str = "") -> Any:
    ends = time.monotonic() + PATIENCE
    while not (result := condition()):
        assert time.monotonic() < ends, f"waited in vain for {what or condition}"
        time.sleep(0.01)
    return result


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def files(folder: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def call(*args: Any) -> SimpleNamespace:
    """Call the script inside of this process."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        code = benchmark.main([str(arg) for arg in args])
    return SimpleNamespace(code=code, output=output.getvalue())


class Bench:
    """The script with its fakes, and the folder of a run."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        (tmp_path / "colab").mkdir()
        self.fake = BenchCommands(tmp_path / "colab")
        self.root = tmp_path / "bench"
        self.part = tmp_path / "fake.py"
        self.write_part()
        self.preset = QWEN
        self.skipped = 0.0  # seconds that the clock of the script is ahead
        self.helpers: list[threading.Thread] = []
        self.problems: list[BaseException] = []
        self.processes: list[subprocess.Popen[str]] = []

    def write_part(self, ids: str = "abcde", *changes: tuple[str, str]) -> None:
        text = PART.replace("{ids!r}", repr(ids))
        for old, new in changes:
            assert old in text
            text = text.replace(old, new)
        self.part.write_text(text)

    @property
    def folder(self) -> Path:
        return self.root / "runs" / f"fake-{self.preset}-high"

    def argv(self, *options: Any, max_cu: Any = 2) -> list[str]:
        required = ["--part", self.part, "--preset", self.preset, "--root", self.root]
        limit = [] if max_cu is None else ["--max-cu", max_cu]
        return ["run", *map(str, [*required, *limit, *options])]

    def run(self, *options: Any, max_cu: Any = 2) -> SimpleNamespace:
        """Call `run` in this process, and then wait for the helpers of `when`."""

        def give_up() -> None:  # rather than hang for the 37 minutes that the limit allows
            self.problems.append(AssertionError("the run did not end"))
            os.kill(os.getpid(), signal.SIGTERM)

        guard = threading.Timer(2 * PATIENCE, give_up)
        guard.start()
        try:
            result = call(*self.argv(*options, max_cu=max_cu))
        finally:
            guard.cancel()
        for helper in self.helpers:
            helper.join(PATIENCE)
        self.helpers.clear()
        if self.problems:
            raise self.problems[0]
        return result

    def start(self, *options: Any, **constants: Any) -> subprocess.Popen[str]:
        """Start `run` as a process, in a process group of its own like a command in a terminal."""
        code = [sys.executable, "-c", WRAPPER, str(SCRIPT.parent), json.dumps(SHORT | constants)]
        process = subprocess.Popen(
            [*code, *self.argv(*options)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.processes.append(process)
        return process

    def when(self, condition: Callable[[], Any], action: Callable[[], Any]) -> None:
        """Do something in the background as soon as a condition holds."""

        def help_out() -> None:
            try:
                until(condition)
                action()
            except BaseException as exc:
                self.problems.append(exc)

        self.helpers.append(threading.Thread(target=help_out))
        self.helpers[-1].start()

    def skip_to(self, minute: float) -> None:
        """Set the clock of the script to a minute of the first session."""
        began = datetime.fromisoformat(self.events("session")[0]["at"]).timestamp()
        self.skipped = began + minute * 60 - time.time()

    def run_timer(self, number: int = 0) -> subprocess.CompletedProcess[str]:
        """Do what systemd does when a timer expires."""
        timer = self.fake.units("timer")[number]
        return subprocess.run(
            timer["cmd"], env=timer["env"], capture_output=True, text=True, timeout=PATIENCE
        )

    def add_session(
        self,
        name: str,
        *,
        age: float = 0,
        limit: float = 40.0,
        closed: float | None = None,
        balances: Any = (),
        request: bool = False,
    ) -> str:
        """Add a session that began `age` minutes ago; return a name that its VM could have.

        `closed`: it is recorded as closed after so many minutes. `request`: it has the record of
        a request for a GPU that was cut short.
        """
        folder = benchmark.Folder(self.folder)
        before, self.skipped = self.skipped, self.skipped - age * 60
        folder.event("session", session=name, limit_minutes=limit, commit="c0ffee")
        self.skipped = before
        for cu in balances:
            folder.event("balance", session=name, cu=cu)
        if closed is not None:
            folder.event("closed", session=name, minutes=closed)
        vm = f"bench-{name}-l4-abc123"
        if request:
            records = self.folder / "sessions" / name / "records"
            records.mkdir(parents=True)
            (records / f"{vm}.json").touch()
        (self.fake.root / "units" / f"colab-serve-bench-{name}-close.timer").touch()
        return vm

    def events(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in lines(self.folder / "events.jsonl") if e["kind"] == kind]

    @property
    def answers(self) -> list[dict[str, Any]]:
        return lines(self.folder / "answers.jsonl")

    @property
    def answered(self) -> list[str]:
        return sorted(answer["id"] for answer in self.answers)

    def make_run(
        self,
        answers: dict[str, dict[str, Any]],
        *,
        ids: Any = "abcde",
        preset: str = QWEN,
        llama_cpp: str = "b100",
        gpu_minutes: float = 20.0,
        balance_after: float = 100.0,
        events: list[dict[str, Any]] = [],
        **grades: Any,
    ) -> Path:
        """Write the files of a run that has ended."""
        self.write_part(ids)
        self.preset = preset
        module = benchmark.load_part(self.part)
        tasks = benchmark.load_tasks(module, self.root)
        conditions, _ = benchmark.make_conditions(preset, None, self.part, 1000, tasks)
        folder = benchmark.Folder(self.folder)
        folder.path.mkdir(parents=True)
        folder.save_conditions({**conditions, "llama_cpp": llama_cpp})
        (folder.path / "lock").touch()
        folder.event("session", session="s1", limit_minutes=40.0, commit="c0ffee")
        folder.event("balance", session="s1", cu=100.0)
        for name, answer in answers.items():
            folder.event("asked", session="s1", task=name)
            folder.save_answer(
                {
                    "id": name,
                    "finish_reason": "stop",
                    "text": f"Answer to {name}",
                    "completion_tokens": 10,
                    "seconds": 1.0,
                    "at": "2026-12-25T10:00:00+00:00",
                    **answer,
                }
            )
        for event in events:
            folder.event(**event)
        folder.event("balance", session="s1", cu=balance_after)
        folder.event("closed", session="s1", minutes=gpu_minutes)
        return self.folder

    def clean_up(self) -> None:
        for process in self.processes:
            process.kill()
            process.communicate()
        self.fake.set(release="")
        self.fake.kill_services()
        for pid in set(self.fake.pids()):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.fixture
def environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", PROJECT)
    monkeypatch.setattr(benchmark, "ORIGINAL", dict(vars(benchmark)), raising=False)
    for name, value in SHORT.items():
        monkeypatch.setattr(benchmark, name, value)


@pytest.fixture
def bench(environment, tmp_path, monkeypatch):
    b = Bench(tmp_path, monkeypatch)
    monkeypatch.setenv("COLAB_SERVE_COLAB_BINARY", str(b.fake.colab))
    monkeypatch.setenv("COLAB_SERVE_SSH_IDENTITY_PATH", str(tmp_path / "no-key"))
    monkeypatch.setenv("PATH", f"{b.fake.ssh_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(benchmark, "now", lambda: time.time() + b.skipped)
    yield b
    b.clean_up()


def assert_all_closed(bench: Bench) -> None:
    """No VM, no unit and no process is left, and every session is recorded as closed."""
    assert bench.fake.leaked == []
    assert bench.fake.services == [] and bench.fake.timers == []
    until(lambda: not any(map(is_alive, bench.fake.pids())), "the end of all processes")
    assert benchmark.Folder(bench.folder).unclosed() == []


def assert_nothing_opened(bench: Bench) -> None:
    assert bench.fake.units("service") == bench.fake.units("timer") == bench.fake.creates == []


# --- Before a GPU is opened -------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, reason",
    [
        ("no limit", "--max-cu"),
        ("limit 0", "--max-cu"),
        ("limit nan", "--max-cu"),
        ("limit inf", "--max-cu"),
        ("no project", "COLAB_SERVE_GOOGLE_CLOUD_PROJECT is not set"),
        ("no L4", "does not run on an L4"),
        ("no sampling", "no sampling settings"),
        ("no such level", "no thinking level medium"),
        ("no systemd", "systemd-run"),
        ("no systemd-run", "systemd-run"),
        ("locked", "Another command is using"),
        ("no part", "There is no benchmark part"),
        ("repeated id", "more than once: a"),
        ("broken part", "KeyError"),
    ],
)
def test_refuses_before_anything_is_opened(bench, monkeypatch, case, reason):
    """AC-1, and AC-26 for a repeated id."""
    options, max_cu = [], 2
    with contextlib.ExitStack() as stack:
        match case:
            case "no limit":
                max_cu = None
            case "limit 0" | "limit nan" | "limit inf":
                max_cu = case.split()[1]
            case "no project":
                monkeypatch.delenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT")
            case "no L4":
                bench.preset = "qwen3.6-35b-a3b"
            case "no sampling":
                bench.preset = "gemma-4-12b"
            case "no such level":
                options = ["--thinking", "medium"]
            case "no systemd":
                bench.fake.set(no_systemd="")
            case "no systemd-run":
                monkeypatch.setenv("PATH", str(bench.root))
            case "locked":
                bench.folder.mkdir(parents=True)
                lock = stack.enter_context(open(bench.folder / "lock", "w"))
                fcntl.flock(lock, fcntl.LOCK_EX)
            case "no part":
                bench.part.unlink()
            case "repeated id":
                bench.write_part("abca")
            case "broken part":
                bench.write_part("abc", ("return [dict(id=i,", "return [{}['x'] or dict(id=i,"))
        result = bench.run(*options, max_cu=max_cu)
    assert result.code == 2, result.output
    assert reason in result.output
    assert_nothing_opened(bench)


@pytest.mark.parametrize("case", ["foreign", "list fails"])
def test_refuses_next_to_another_gpu(bench, case):
    """AC-2"""
    bench.fake.add_vm(FOREIGN)
    if case == "list fails":
        bench.fake.set(fault_list='{"http": 503}')
    result = bench.run()
    assert result.code == 2, result.output
    assert (FOREIGN if case == "foreign" else "Cannot list") in result.output
    assert bench.fake.leaked == [FOREIGN]
    assert_nothing_opened(bench)


# --- The limit --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_cu, spent, asking_ends, session_ends, runtime_max, timer",
    [(2, 0, 32, 37, "2310", "2400"), (2, 10, 22, 27, "1710", "1800")],
)
def test_limit_becomes_time(bench, max_cu, spent, asking_ends, session_ends, runtime_max, timer):
    """AC-3"""
    if spent:
        bench.make_run({}, gpu_minutes=spent)
    bench.fake.set(fail_service="")
    assert bench.run(max_cu=max_cu).code == 1
    assert bench.fake.units("service")[0]["given"]["RuntimeMaxSec"] == runtime_max
    given = bench.fake.units("timer")[0]["given"]
    session = [e for e in bench.events("session") if e["session"] != "s1"][0]
    began = datetime.fromisoformat(session["at"]).timestamp()
    ends = datetime.strptime(given["--on-calendar"], "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=UTC)
    assert given["--on-active"] == timer
    assert abs(ends.timestamp() - began - int(timer)) <= 1.5
    assert_all_closed(bench)

    runner = benchmark.Runner(benchmark.Folder(bench.folder), {}, None, [], max_cu)
    runner.started, runner.limit = 1000.0, session["limit_minutes"]
    asked = []

    async def ask(task: str) -> bool:
        asked.append(task)
        return True

    runner.ask = ask

    async def scenario(minute: float) -> bool:
        """Do what is due at this minute; return whether the session goes on."""
        bench.monkeypatch.setattr(benchmark, "now", lambda: 1000 + minute * 60)
        await runner.work(collections.deque([minute]))
        try:
            await asyncio.wait_for(runner.watch_clock(), 0.1)
        except TimeoutError:
            return True
        except benchmark.Stopped:
            return False

    minutes = [asking_ends - 0.1, asking_ends + 0.1, session_ends - 0.1, session_ends + 0.1]
    assert [asyncio.run(scenario(m)) for m in minutes] == [True, True, True, False]
    assert asked == minutes[:1]


def test_too_little_left_of_the_limit(bench):
    """AC-3: the limit is that of the whole run, and 14 minutes are not enough for a session."""
    bench.make_run({}, gpu_minutes=6)
    result = bench.run(max_cu=1)
    assert result.code == 2
    assert "14 minutes" in result.output
    assert_nothing_opened(bench)


def test_running_answers_may_finish_when_asking_ends(bench):
    """AC-4"""
    bench.fake.set(replies={"d": [{"hold": True}], "c": [{"hold": True}]})

    def end_of_asking() -> None:
        bench.skip_to(32.5)
        bench.fake.set(release="")

    bench.when(lambda: len(bench.fake.asked) == 2, end_of_asking)
    result = bench.run()
    assert result.code == 1, result.output
    assert sorted(bench.fake.asked) == bench.answered == ["c", "d"]
    assert_all_closed(bench)


@pytest.mark.parametrize("reason", ["clock", "balance"])
def test_session_ends_before_the_limit(bench, reason):
    """AC-4: the last moment for an answer, and a balance that falls faster than expected."""
    bench.monkeypatch.setattr(benchmark, "BALANCE_SECONDS", 0.1)
    bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})

    def spend() -> None:
        if reason == "clock":
            bench.skip_to(37.5)
        else:
            bench.fake.set(balance="98.14")

    bench.when(lambda: len(bench.fake.asked) == 2, spend)
    result = bench.run()
    assert result.code == 1, result.output
    message = "time that --max-cu allows is over" if reason == "clock" else "balance has fallen"
    assert message in result.output
    assert bench.answers == [] and len(bench.fake.asked) == 2
    assert_all_closed(bench)
    again = bench.run()  # AC-32: what the balance has lost counts as well
    assert again.code == 2 and "minutes are left" in again.output
    assert len(bench.fake.creates) == 1


@pytest.mark.parametrize(
    "balances, spent, minutes",
    [
        ([100, 97.9], 2.1, 38),
        ([100, 99], 1.5, 50),
        ([100, 98.5, 148.5, 147.5], 2.5, 30),
        ([], 1.5, 50),
    ],
)
def test_spending_of_a_session(bench, balances, spent, minutes):
    """AC-32: the larger one of 3 CU per hour and what the balance has lost."""
    bench.folder.mkdir(parents=True)
    bench.add_session("s1", age=60, limit=80, closed=30, balances=balances)
    folder = benchmark.Folder(bench.folder)
    assert folder.spent_cu() == pytest.approx(spent)
    assert benchmark.Runner(folder, {}, None, [], 4).minutes_left() == pytest.approx(minutes)


def test_balance_of_the_next_day(bench):
    """AC-32: other things may have used it since the session ended."""
    bench.folder.mkdir(parents=True)
    bench.add_session("s1", age=24 * 60, limit=20, balances=[100])
    bench.fake.set(balance="90")
    assert call("close", bench.folder).code == 0
    assert benchmark.Folder(bench.folder).spent_cu() == 1.0


# --- Closing ----------------------------------------------------------------------------------


def test_complete_run(bench, monkeypatch):
    """AC-5, AC-13 and AC-17: the units, their environment, and what is asked."""
    calls = []

    class Counter(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            calls.append(self.path)

        do_POST = do_GET

    other = HTTPServer(("127.0.0.1", 0), Counter)  # the everyday colab-serve of the caller
    threading.Thread(target=other.serve_forever, daemon=True).start()
    for name, value in dict(
        PORT=other.server_port,
        LOCAL_TUNNEL_PORT=18080,
        PRESET="glm-4.7-flash",
        ENABLE_ANTI_LOOP="true",
        DEFAULT_QUANT="Q2_K",
        STATE_DIR=bench.root / "wrong",
        HF_TOKEN=HF_TOKEN,
    ).items():
        monkeypatch.setenv(f"COLAB_SERVE_{name}", str(value))
    bench.fake.set(together="2", manager_env="LANG=C\nCOLAB_SERVE_API_KEY=x\nCOLAB_SERVE_HF_TOKEN=y")
    bench.write_part("abcde", ("content=i)]", "content=i)], seed=5 if i == 'b' else 31"))

    result = bench.run()
    other.shutdown()
    other.server_close()
    assert result.code == 0, result.output
    assert_all_closed(bench)

    # The timer comes before the service, and the service before the GPU.
    units = bench.fake._lines("units.jsonl")
    assert [unit["kind"] for unit in units] == ["timer", "service"]
    timer, service = units
    assert len(bench.fake.creates) == 1
    assert service["cmd"][0] == "systemd-inhibit"
    assert {"--what=idle:sleep", "--mode=block"} <= set(service["cmd"])
    assert service["given"]["TimeoutStopSec"] == "45"
    assert service["given"]["WorkingDirectory"] == str(bench.folder)
    assert service["given"]["UnsetEnvironment"] == "COLAB_SERVE_API_KEY"
    assert timer["given"]["--on-unit-inactive"] == "60"
    env = service["env"]
    assert env["COLAB_SERVE_IDLE_TIMEOUT_SECONDS"] == "120"

    # AC-13: only the settings that are meant for it, and no secret where others can read it.
    given = {"GOOGLE_CLOUD_PROJECT", "COLAB_BINARY", "SSH_IDENTITY_PATH", "HF_TOKEN"}
    own = {"STATE_DIR", "COLAB_CONFIG_PATH", "SESSION_PREFIX", "LOCAL_TUNNEL_PORT"}
    own |= {"IDLE_TIMEOUT_SECONDS", "GPU_TIERS", "ENABLE_ANTI_LOOP"}
    assert env.keys() == {"PATH", "HOME"} | {f"COLAB_SERVE_{name}" for name in given | own}
    assert timer["env"].keys() == {"PATH", "HOME"} | {f"COLAB_SERVE_{name}" for name in given}
    port = service["cmd"][service["cmd"].index("--port") + 1]
    ports = [port, env["COLAB_SERVE_LOCAL_TUNNEL_PORT"]]
    assert len({*ports, "8000", "18080", str(other.server_port)}) == 5
    assert calls == []
    session = bench.events("session")[0]["session"]
    assert env["COLAB_SERVE_SESSION_PREFIX"] == f"bench-{session}"
    assert service["cmd"][service["cmd"].index("--host") + 1] == "127.0.0.1"
    assert json.loads(env["COLAB_SERVE_GPU_TIERS"]).keys() == {"L4"}
    tier = json.loads(env["COLAB_SERVE_GPU_TIERS"])["L4"]
    assert (tier["quant"], tier["parallel_slots"], tier["fallback_tiers"]) == ("UD-IQ4_XS", 2, [])
    written = b"".join(files(bench.folder).values())
    for secret in (PROJECT, HF_TOKEN):
        assert secret in env.values()
        assert not any(secret in argument for unit in units for argument in unit["argv"])
        assert secret.encode() not in written

    # AC-17: order, seeds, and as many requests at a time as there are slots.
    requests = bench.fake.requests
    assert [event["task"] for event in bench.events("asked")] == ORDER and len(requests) == 5
    assert {r["task"] for r in requests[:2]} == {"d", "c"}
    assert max(r["active"] for r in requests) == 2
    bodies = {r["task"]: r["body"] for r in requests}
    assert {i: body["seed"] for i, body in bodies.items()} == dict.fromkeys("acde", 31) | {"b": 5}
    body = bodies["a"]
    assert (body["max_tokens"], body["reasoning_effort"]) == (1000, "high")
    assert body["temperature"] == 1.0
    assert "dry_multiplier" not in body and body["stream_options"] == {"include_usage": True}

    # What is stored.
    assert bench.answered == list("abcde")
    answer = next(answer for answer in bench.answers if answer["id"] == "a")
    assert (answer["text"], answer["thinking"]) == ("Answer to a", "Hm. ")
    assert answer["finish_reason"] == "stop"
    assert (answer["prompt_tokens"], answer["completion_tokens"]) == (7, 11)
    assert 0 < answer["first_token_seconds"] <= answer["seconds"]
    assert answer["session"] == bench.events("session")[0]["session"]
    assert datetime.fromisoformat(answer["at"]).utcoffset().total_seconds() == 0
    assert bench.events("sampling")[0]["params"]["samplers"] == ["top_k"]
    # AC-32: the balance is read before the GPU is requested, and when it is closed.
    kinds = [event["kind"] for event in lines(bench.folder / "events.jsonl")]
    assert kinds[:3] == ["session", "balance", "gpu"] and kinds[-2:] == ["balance", "closed"]

    # Nothing is left to ask, so another call opens nothing.
    assert bench.run().code == 0
    assert len(bench.fake.units("service")) == 1


def test_no_service_without_its_timer(bench):
    """AC-5"""
    bench.fake.set(fail_timer="")
    result = bench.run()
    assert result.code == 1, result.output
    assert len(bench.fake.units("timer")) == 1
    assert bench.fake.units("service") == bench.fake.creates == []
    assert_all_closed(bench)


def test_gpu_closes_after_the_script_is_killed(bench):
    """AC-6: the service closes the GPU by itself."""
    bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})
    process = bench.start(IDLE_TIMEOUT_SECONDS=1)
    until(lambda: bench.fake.asked, "a request")
    process.kill()
    until(lambda: bench.fake.leaked == [], "the idle timeout")
    assert bench.run_timer().returncode == 0
    assert_all_closed(bench)


def test_killed_script_and_service(bench):
    """AC-6: the timer closes the GPU. AC-9: so does the next run, which the old timer spares."""
    bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})
    first = bench.start()
    until(lambda: bench.fake.asked, "a request")
    first.kill()
    first.wait()
    bench.fake.kill_services()
    (old_vm,) = bench.fake.leaked
    copy = bench.folder.with_name("copy")
    shutil.copytree(bench.folder, copy)

    # AC-9. The new run asks everything again, because no answer was complete.
    bench.fake.set(replies={i: [{}, {"hold": True}] for i in ORDER})
    asked_before = len(bench.fake.asked)
    seen = {}

    def old_timer() -> None:
        seen["vms"] = bench.fake.leaked
        seen["code"] = bench.run_timer(0).returncode
        seen["vms after"] = bench.fake.leaked
        bench.fake.set(release="")

    bench.when(lambda: len(bench.fake.asked) >= asked_before + 2, old_timer)
    result = bench.run()
    assert result.code == 0, result.output
    assert seen["code"] == 0
    assert seen["vms"] == seen["vms after"] != [old_vm]
    assert_all_closed(bench)
    sessions = list(benchmark.Folder(bench.folder).sessions().values())
    assert len(sessions) == 2 and all(session.minutes > 0 for session in sessions)
    limits = [event["limit_minutes"] for event in bench.events("session")]
    assert limits == [40.0, pytest.approx(40.0 - sessions[0].minutes, abs=0.002)]

    # AC-6, second half: the state before that run once more, and now only the timer.
    shutil.rmtree(bench.folder)
    copy.rename(bench.folder)
    bench.fake.add_vm(old_vm)
    assert bench.run_timer(0).returncode == 0
    assert bench.fake.leaked == []
    assert benchmark.Folder(bench.folder).unclosed() == []


def test_gpu_that_cannot_be_closed(bench):
    """AC-7"""
    bench.fake.set(fault_delete='{"http": 503}')
    result = bench.run("--tasks", 1)
    assert result.code == 3, result.output
    (vm,) = bench.fake.leaked
    assert vm in result.output and benchmark.COLAB_URL in result.output
    assert len(bench.fake.timers) == 1
    assert bench.fake.services == []
    assert call("grade", bench.folder).code == 2  # AC-21: not before the GPU is closed

    assert call("close", bench.folder).code == 3
    assert bench.fake.leaked == [vm] and len(bench.fake.timers) == 1
    (bench.fake.root / "fault_delete").unlink()
    assert call("close", bench.folder).code == 0
    assert_all_closed(bench)
    assert call("grade", bench.folder).code == 0


def test_deletion_that_fails_once(bench):
    """AC-7: the service fails to delete the GPU, and so does the first attempt of the script."""
    bench.fake.set(faults_delete='[{"http": 503}, {"http": 503}]')
    result = bench.run("--tasks", 1)
    assert result.code == 0, result.output
    assert_all_closed(bench)


def test_accepted_deletion_is_no_proof(bench):
    """AC-30: while the GPU starts, Colab accepts its deletion but goes on listing the VM."""
    bench.fake.set(linger="")
    bench.fake.hold("ssh")
    process = bench.start()
    until(lambda: bench.fake.pids("ssh"), "the start of the model")
    (vm,) = bench.fake.leaked
    others = ["bench-l4-abc123", "bench-20261225-100000-abcdef-l4-abc123", FOREIGN]
    for other in others:
        bench.fake.add_vm(other)
    process.send_signal(signal.SIGTERM)
    output, _ = process.communicate(timeout=PATIENCE)
    assert process.returncode == 3, output
    assert vm in output and benchmark.COLAB_URL in output
    assert bench.events("gpu") == [] and not list(bench.folder.glob("sessions/*/records/*"))
    for _ in range(2):
        result = call("close", bench.folder)
        assert result.code == 3 and vm in result.output
        assert len(bench.fake.timers) == 1
    bench.fake.remove("linger", f"server/{vm}")
    assert call("close", bench.folder).code == 0
    assert bench.fake.deleted == {vm}
    assert sorted(bench.fake.leaked) == sorted(others)
    bench.fake.remove(*(f"server/{other}" for other in others))
    assert_all_closed(bench)


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_stop_signals(bench, signum):
    """AC-8: a signal stops the run, and further ones do not disturb the closing.

    Ctrl+C reaches the whole process group, so also the commands that the script has started.
    """
    bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})
    process = bench.start()
    until(lambda: bench.fake.asked, "a request")
    listed = len(bench.fake.pids("sessions"))
    bench.fake.hold("sessions")
    os.killpg(process.pid, signum)
    until(lambda: len(bench.fake.pids("sessions")) > listed, "the list of the account")
    os.killpg(process.pid, signum)
    time.sleep(0.3)
    assert process.poll() is None
    assert len(bench.fake.pids("sessions")) == listed + 1  # and not a second one after a kill
    bench.fake.let_go("sessions")
    output, _ = process.communicate(timeout=PATIENCE)
    assert process.returncode == 1, output
    assert "Stopped by a signal" in output
    assert len(bench.fake.creates) == 1
    assert_all_closed(bench)


def test_signal_while_closing_is_not_lost(bench):
    """AC-8: after a refusal by Colab, the script would go on. A signal must still end it."""
    bench.fake.set(refusals=[NO_RUNTIMES])
    bench.fake.hold("sessions")
    process = bench.start(REFUSAL_WAIT_SECONDS=2 * PATIENCE)
    until(lambda: bench.fake.pids("sessions"), "the first check")
    bench.fake.let_go("sessions")
    until(lambda: bench.fake.creates, "the request for a GPU")
    listed = len(bench.fake.pids("sessions"))
    bench.fake.hold("sessions")
    until(lambda: len(bench.fake.pids("sessions")) > listed, "the closing")
    process.send_signal(signal.SIGTERM)
    bench.fake.let_go("sessions")
    output, _ = process.communicate(timeout=PATIENCE)
    assert process.returncode == 1, output
    assert_all_closed(bench)


@pytest.mark.parametrize("closing_after", ["signal", "refusal"])
def test_signal_that_arrives_while_closing(bench, monkeypatch, closing_after):
    """AC-8: signals are held back in one thread only, and another one may still receive them."""
    monkeypatch.setattr(benchmark, "stop_signals_held", contextlib.nullcontext)
    monkeypatch.setattr(benchmark, "REFUSAL_WAIT_SECONDS", 4 * PATIENCE)
    bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})
    if closing_after == "refusal":
        bench.fake.set(refusals=[NO_RUNTIMES])

    def stop() -> None:
        listed = len(bench.fake.pids("sessions"))
        bench.fake.hold("sessions")
        if closing_after == "signal":
            os.kill(os.getpid(), signal.SIGTERM)
        until(lambda: len(bench.fake.pids("sessions")) > listed, "the list of the account")
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.3)
        bench.fake.let_go("sessions")

    begun = {"signal": lambda: bench.fake.asked, "refusal": lambda: bench.fake.creates}
    bench.when(begun[closing_after], stop)
    result = bench.run()
    assert result.code == 1, result.output
    assert len(bench.fake.creates) == 1
    assert_all_closed(bench)


def test_unexpected_error(bench, monkeypatch):
    """AC-8"""

    async def read_answer(self: Any, task: Any) -> None:
        raise KeyError("surprise")

    monkeypatch.setattr(benchmark.Runner, "read_answer", read_answer)
    result = bench.run()
    assert result.code == 1
    assert "surprise" in result.output
    assert len(bench.fake.creates) == 1
    assert_all_closed(bench)


@pytest.mark.parametrize("moment", ["GPU is open", "waiting for a GPU"])
def test_close_command_ends_a_run(bench, moment):
    """AC-28"""
    if moment == "GPU is open":
        bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})
    else:
        bench.fake.set(refusals=[NO_RUNTIMES])
    process = bench.start(REFUSAL_WAIT_SECONDS=2 * PATIENCE)
    if moment == "GPU is open":
        until(lambda: bench.fake.asked, "a request")
    else:
        until(lambda: bench.folder.exists() and bench.events("closed"), "the refusal")
        until(lambda: bench.fake.timers == [], "the end of the session")
    assert call("close", bench.folder).code == 0
    assert bench.fake.leaked == []
    output, _ = process.communicate(timeout=PATIENCE)
    assert process.returncode == 1, output
    assert "`close`" in output
    assert len(bench.fake.creates) == 1
    assert_all_closed(bench)

    bench.fake.set(release="")
    assert bench.run("--tasks", 1).code == 0  # a new run is not affected
    assert len(bench.fake.creates) == 2


@pytest.mark.parametrize("moment", ["before the session", "before the request"])
def test_close_command_just_before_a_gpu(bench, monkeypatch, moment):
    """AC-28: `close` comes between two looks at the clock."""
    folder = benchmark.Folder(bench.folder)
    read_balance, say = benchmark.read_balance, benchmark.say

    async def read_balance_and_close(backend: Any) -> float | None:
        folder.event("close")
        return await read_balance(backend)

    def say_and_close(message: str) -> None:
        say(message)
        if message.startswith("Requesting"):
            folder.event("close")

    monkeypatch.setattr(benchmark, "CLOCK_SECONDS", PATIENCE)
    if moment == "before the session":
        monkeypatch.setattr(benchmark, "read_balance", read_balance_and_close)
    else:
        monkeypatch.setattr(benchmark, "say", say_and_close)
    result = bench.run()
    assert result.code == 1 and "`close`" in result.output
    assert bench.fake.creates == []
    if moment == "before the session":
        assert_nothing_opened(bench)
        assert bench.events("session") == []
    assert_all_closed(bench)


def test_session_that_is_checked_late(bench):
    """AC-3: a GPU that is still open counts in full, and one that has closed up to its limit."""
    bench.make_run({i: {} for i in "abcde"}, gpu_minutes=0)
    bench.add_session("s2", age=30, limit=20)
    bench.fake.add_vm(bench.add_session("s3", age=30, limit=20))
    bench.add_session("s4", age=6, limit=20)
    assert bench.run().code == 0
    folder = benchmark.Folder(bench.folder)
    assert folder.unclosed() == []
    minutes = [folder.sessions()[name].minutes for name in ("s2", "s3", "s4")]
    assert minutes == [20.0, pytest.approx(30.0, abs=0.5), pytest.approx(6.0, abs=0.5)]
    assert_nothing_opened(bench)
    assert_all_closed(bench)


@pytest.mark.parametrize("command", ["close", "timer", "run"])
def test_vm_that_appears_after_closing(bench, command):
    """AC-31, and AC-7 for the timer: all sessions are recorded as closed."""
    bench.make_run({}, gpu_minutes=0)
    vm = bench.add_session("s2", age=10, closed=1)
    bench.fake.add_vm(vm)
    if command == "run":
        bench.fake.set(fail_service="")
        assert bench.run().code == 1
    else:
        options = ["--session=s2"] if command == "timer" else []
        assert call("close", bench.folder, *options).code == 0
    assert bench.fake.leaked == [] and bench.fake.timers == []
    minutes = benchmark.Folder(bench.folder).sessions()["s2"].minutes
    assert minutes == pytest.approx(10, abs=0.5)


@pytest.mark.parametrize("age, minutes, spent", [(10, 10, 3.0), (50, 50, 2.5)])
def test_vm_that_appears_and_cannot_be_closed(bench, age, minutes, spent):
    """K2, K3 and K10: the session counts as open again, for as long as its GPU was seen."""
    bench.make_run({i: {} for i in "abcde"}, gpu_minutes=0)
    vm = bench.add_session("s2", age=age, limit=40, closed=1, balances=[100])
    bench.fake.add_vm(vm)
    bench.fake.set(linger="", balance="97")
    assert call("close", bench.folder).code == 3
    folder = benchmark.Folder(bench.folder)
    assert folder.unclosed() == ["s2"]
    assert folder.sessions()["s2"].spent_minutes == pytest.approx(minutes, abs=0.5)
    assert call("grade", bench.folder).code == 2

    bench.fake.remove("linger", f"server/{vm}")  # the deletion happens after all
    assert call("close", bench.folder).code == 0
    assert_all_closed(bench)
    assert folder.sessions()["s2"].minutes == pytest.approx(minutes, abs=0.5)
    assert folder.spent_cu() == pytest.approx(spent, abs=0.03)
    assert call("grade", bench.folder).code == 0


def test_finished_run_without_the_list_of_the_account(bench):
    """AC-31, for the check of `run`: a GPU could have appeared, although nothing is left to ask."""
    bench.make_run({i: {} for i in "abcde"})
    bench.fake.set(fault_list='{"http": 503}')
    result = bench.run()
    assert result.code == 2 and "Cannot list" in result.output


def test_request_that_was_cut_short(bench):
    """AC-7 and AC-31: Colab may still open a GPU for it, so the timer stays until the limit."""
    bench.make_run({}, gpu_minutes=0)
    vm = bench.add_session("s2", age=10, closed=1, request=True)
    assert call("close", bench.folder).code == 0
    assert bench.fake.timers == ["colab-serve-bench-s2-close"]
    bench.fake.add_vm(vm)
    assert call("close", bench.folder, "--session=s2").code == 0
    assert bench.fake.leaked == [] and bench.fake.timers == []

    bench.add_session("s3", age=41, closed=1, request=True)
    assert call("close", bench.folder).code == 0
    assert bench.fake.timers == []


@pytest.mark.parametrize("closed", [1, None])
def test_close_without_the_list_of_the_account(bench, closed):
    """AC-31"""
    bench.make_run({}, gpu_minutes=0)
    bench.add_session("s2", age=10, closed=closed)
    bench.fake.set(fault_list='{"http": 503}')
    result = call("close", bench.folder)
    assert result.code == 3
    assert "HTTP 503" in result.output
    assert bench.fake.timers == ["colab-serve-bench-s2-close"]


# --- Continuing -------------------------------------------------------------------------------


def test_continuing(bench):
    """AC-10, AC-12 and AC-17"""
    assert bench.run("--tasks", 2).code == 0
    assert sorted(bench.fake.asked) == ["c", "d"]
    assert json.loads((bench.folder / "run.json").read_text())["llama_cpp"] == "b100"
    with open(bench.folder / "answers.jsonl", "a") as file:
        file.write('{"id": "b", "finish_reason": "st')  # a crash while writing

    bench.fake.set(newest="b101")
    refused = bench.run("--llama-cpp", "b101")
    assert refused.code == 2 and "b100 -> b101" in refused.output
    assert len(bench.fake.creates) == 1

    result = bench.run()
    assert result.code == 0, result.output
    assert sorted(bench.fake.asked[2:]) == ["a", "b", "e"]
    assert len(bench.answers) == 5 and bench.answered == list("abcde")
    first, second = bench.fake.units("service")
    assert "COLAB_SERVE_LLAMA_CPP_VERSION" not in first["env"]
    assert second["env"]["COLAB_SERVE_LLAMA_CPP_VERSION"] == "b100"
    assert [event["details"]["llama_cpp_version"] for event in bench.events("gpu")] == ["b100"] * 2
    assert_all_closed(bench)


@pytest.mark.parametrize("obstacle", ["other GPU", "limit"])
def test_refused_call_settles_nothing(bench, obstacle):
    """AC-33"""
    if obstacle == "other GPU":
        bench.fake.add_vm(FOREIGN)
    limit = 0.5 if obstacle == "limit" else 2
    assert bench.run("--llama-cpp", "b100", max_cu=limit).code == 2
    assert not (bench.folder / "run.json").exists()
    if obstacle == "other GPU":
        bench.fake.remove(f"server/{FOREIGN}")
    result = bench.run("--llama-cpp", "b101", "--tasks", 1)
    assert result.code == 0, result.output
    assert json.loads((bench.folder / "run.json").read_text())["llama_cpp"] == "b101"


def test_llama_cpp_of_the_first_call(bench):
    """AC-12: `--llama-cpp` selects the version, and four slots mean four requests (AC-17)."""
    bench.preset = NEMOTRON
    bench.fake.set(together="4")
    assert bench.run("--llama-cpp", "b99").code == 0
    assert bench.fake.units("service")[0]["env"]["COLAB_SERVE_LLAMA_CPP_VERSION"] == "b99"
    assert max(request["active"] for request in bench.fake.requests) == 4
    assert json.loads((bench.folder / "run.json").read_text())["llama_cpp"] == "b99"
    assert bench.run("--llama-cpp", "b98").code == 2


def test_changed_conditions(bench, monkeypatch):
    """AC-11"""
    bench.make_run({i: {} for i in "abcde"})
    before = files(bench.folder)
    old = json.loads((bench.folder / "run.json").read_text())
    for change in (("content=i", "content=i + '?'"), ("MAX_TOKENS = 1000", "MAX_TOKENS = 1001")):
        bench.write_part("abcde", change)
        result = bench.run()
        assert result.code == 2, result.output
        assert f"tasks: {old['tasks']} -> " in result.output
        assert ("max_tokens: 1000 -> 1001" in result.output) == ("1001" in change[1])
        assert files(bench.folder) == before
    bench.write_part("abcde", ('answer="Answer', 'more=1, answer="Answer'))
    assert bench.run().code == 0

    sampling = benchmark.MODEL_PRESETS[QWEN].sampling_thinking
    before = files(bench.folder)
    monkeypatch.setitem(sampling, "temperature", 0.6)
    result = bench.run()
    assert result.code == 2
    assert "sampling: {'temperature': 1.0," in result.output
    assert "-> {'temperature': 0.6," in result.output
    assert files(bench.folder) == before
    assert_nothing_opened(bench)


def test_thinking_budget_is_a_condition(bench):
    """AC-12 and AC-13 of the thinking budget: llama-server does not show it in /slots."""
    sentence = "\n\nThinking limit reached. I will now give the final answer.\n"
    budget = {"tokens": 16384, "message": sentence}
    for thinking, expected in (("high", budget), ("off", None)):
        conditions, _ = benchmark.make_conditions(QWEN, thinking, bench.part, 1000, [])
        assert conditions["thinking_budget"] == expected
        assert conditions["sampling"].keys() == {"temperature", "top_p", "top_k", "presence_penalty"}

    result = bench.run("--tasks", 1)
    assert result.code == 0, result.output
    body = bench.fake.requests[0]["body"]
    assert body["reasoning_budget_tokens"] == 16384
    assert body["reasoning_budget_message"] == sentence
    run_file = bench.folder / "run.json"
    conditions = json.loads(run_file.read_text())
    assert conditions["thinking_budget"] == budget

    run_file.write_text(json.dumps({**conditions, "thinking_budget": {**budget, "tokens": 8192}}))
    result = bench.run()
    assert result.code == 2, result.output
    assert "thinking_budget: {'tokens': 8192," in result.output
    assert "-> {'tokens': 16384," in result.output
    assert len(bench.fake.creates) == 1


def test_broken_line_is_an_error(bench):
    """AC-10: only the last line can be the work of a crash."""
    folder = bench.make_run({i: {} for i in "ab"})
    text = (folder / "answers.jsonl").read_text()
    (folder / "answers.jsonl").write_text(text[10:])
    result = bench.run()
    assert result.code == 2 and "line 1" in result.output
    assert_nothing_opened(bench)


# --- Opening a GPU ----------------------------------------------------------------------------


@pytest.mark.parametrize("refusals", [2, 3])
def test_no_free_gpu(bench, monkeypatch, refusals):
    """AC-14, with 3 attempts instead of 15."""
    assert benchmark.ORIGINAL["REFUSALS"] == 15
    assert benchmark.ORIGINAL["REFUSAL_WAIT_SECONDS"] == 240
    monkeypatch.setattr(benchmark, "REFUSALS", 3)
    bench.fake.set(refusals=[NO_RUNTIMES] * refusals)
    result = bench.run("--tasks", 1)
    assert result.code == (0 if refusals == 2 else 1), result.output
    assert len(bench.fake.creates) == 3
    assert {c["body"]["runtimeSpec"]["accelerator"] for c in bench.fake.creates} == {"L4"}
    minutes = [event["minutes"] for event in bench.events("closed")]
    assert minutes[:refusals] == [0.0] * refusals
    assert len(minutes) == 3 and (refusals == 3 or minutes[2] > 0)
    assert_all_closed(bench)


@pytest.mark.parametrize("error, creates", [("bootstrap", 2), ("too many", 1)])
def test_gpu_that_does_not_start(bench, error, creates):
    """AC-15"""
    if error == "bootstrap":
        bench.fake.set(fail_ssh="no such file")
    else:
        bench.fake.set(refuse=json.dumps(TOO_MANY))
    result = bench.run()
    assert result.code == 1, result.output
    assert len(bench.fake.creates) == creates
    assert_all_closed(bench)


@pytest.mark.parametrize(
    "wrong, message",
    [
        ({"gpu": {"parallel_slots": 3}}, "slots: expected 2, got 3"),
        ({"slots": {"dry_multiplier": 0.8}}, "dry_multiplier: expected 0.0, got 0.8"),
        ({"slots": {"temperature": 0.7}}, "temperature: expected 1.0, got 0.7"),
        ({"slots": {"top_k": None}}, "top_k: expected 20, got None"),
    ],
)
def test_wrong_setup(bench, wrong, message):
    """AC-16"""
    bench.fake.set(**wrong)
    result = bench.run()
    assert result.code == 1, result.output
    assert message in result.output
    assert message in bench.events("ended")[0]["reason"]
    assert bench.answers == []
    assert len(bench.fake.creates) == 1
    assert_all_closed(bench)


def test_sampling_of_answers_that_end_at_once(bench):
    """AC-29: it is read from finished work, but not from that of another request."""
    params = {"seed": 31, "temperature": 1.0, "dry_multiplier": 0.8}  # no task has this seed
    other = {"is_processing": True, "params": params}
    bench.fake.set(slots_show="finished", other_slots=[other])
    bench.write_part("abcde", ("content=i)]", "content=i)], seed=5"))
    result = bench.run()
    assert result.code == 0, result.output
    assert bench.answered == sorted(bench.fake.asked) == list("abcde")
    assert bench.events("sampling")[0]["params"]["dry_multiplier"] == 0.0
    assert_all_closed(bench)


@pytest.mark.parametrize("show", ["no parameters", "only another request"])
def test_sampling_that_is_never_shown(bench, show):
    """AC-29"""
    if show == "no parameters":
        bench.fake.set(slots_show=show)
    else:
        bench.fake.set(slots={"seed": 7})
    result = bench.run()
    assert result.code == 1, result.output
    assert "sampling" in bench.events("ended")[0]["reason"]
    assert bench.answers == [] and sorted(bench.fake.asked) == ["c", "d"]
    assert len(bench.fake.creates) == 1
    assert_all_closed(bench)


# --- Answers ----------------------------------------------------------------------------------


def test_incomplete_answers_are_asked_again(bench):
    """AC-18 and AC-19"""
    bench.fake.set(
        replies={
            "d": [{"end": "drop"}],
            "c": [{"end": "error"}],
            "b": [{"end": "not done"}],
            "e": [{"end": "no usage"}],
            "a": [{"text": ""}],
        }
    )
    result = bench.run()
    assert result.code == 0, result.output
    assert collections.Counter(bench.fake.asked) == {"a": 1, "b": 2, "c": 2, "d": 2, "e": 2}
    assert len(bench.answers) == 5 and bench.answered == list("abcde")
    texts = {answer["id"]: answer["text"] for answer in bench.answers}
    assert texts == {"a": ""} | {i: f"Answer to {i}" for i in "bcde"}
    cuts = {event["task"]: event["reason"] for event in bench.events("cut")}
    assert cuts.keys() == set("bcde")
    for task, reason in (("d", "502"), ("c", "502"), ("b", "[DONE]"), ("e", "usage")):
        assert reason in cuts[task]
    assert_all_closed(bench)
    assert call("grade", bench.folder).code == 0
    grades = {grade["id"]: grade["correct"] for grade in lines(bench.folder / "grades.jsonl")}
    assert grades == {"a": False} | dict.fromkeys("bcde", True)


@pytest.mark.parametrize("change", ["other GPU", "no GPU"])
def test_gpu_that_is_replaced(bench, monkeypatch, change):
    """AC-20: colab-serve has another GPU, although the answer is complete; or it has none."""
    if change == "other GPU":
        active_gpu, others = benchmark.Runner.active_gpu, [{"session_name": "bench-l4-other"}]

        async def changed(self: Any) -> Any:
            return others.pop() if others else await active_gpu(self)

        monkeypatch.setattr(benchmark.Runner, "active_gpu", changed)
    else:
        bench.fake.set(replies={i: [{"hold": True}] for i in "dc"})

        def shut_down() -> None:
            cmd = bench.fake.units("service")[0]["cmd"]
            port = cmd[cmd.index("--port") + 1]
            httpx.post(f"http://127.0.0.1:{port}/admin/shutdown", timeout=PATIENCE)

        bench.when(lambda: len(bench.fake.asked) == 2, shut_down)
    bench.when(lambda: bench.fake.asked, lambda: bench.fake.set(newest="b101"))
    result = bench.run("--tasks", 2)
    assert result.code == 0, result.output
    first, second = [event["session"] for event in bench.events("session")]
    lost = bench.events("cut")[0]
    assert lost["session"] == first and "the GPU was lost" in lost["reason"]
    assert next(a for a in bench.answers if a["id"] == lost["task"])["session"] == second
    assert bench.answered == ["c", "d"]
    environments = [unit["env"] for unit in bench.fake.units("service")]
    versions = [env.get("COLAB_SERVE_LLAMA_CPP_VERSION") for env in environments]
    assert versions == [None, "b100"]
    assert_all_closed(bench)


@pytest.mark.parametrize(
    "end, slots, attempts, message",
    [("drop", 4, 5, "requests in a row"), ("400", 2, 1, "no such template")],
)
def test_requests_that_always_fail(bench, end, slots, attempts, message):
    """AC-20"""
    bench.preset = NEMOTRON if end == "drop" else QWEN
    bench.fake.set(replies={i: [{"end": end}] * 9 for i in ORDER})
    result = bench.run()
    assert result.code == 1, result.output
    assert message in result.output
    # The other slots may fail at the same moment.
    assert attempts <= len(bench.events("cut")) < attempts + slots
    assert bench.answers == [] and len(bench.fake.creates) == 1
    assert_all_closed(bench)


def test_task_that_is_always_cut_off(bench):
    """AC-20"""
    bench.fake.set(replies={"d": [{"end": "drop"}] * 9})
    result = bench.run()
    assert result.code == 1, result.output
    assert "Given up" in result.output
    assert bench.fake.asked.count("d") == 3
    assert bench.answered == list("abce")
    assert_all_closed(bench)
    assert bench.run().code == 1  # and it stays given up
    assert len(bench.fake.creates) == 1
    assert call("grade", bench.folder).code == 0
    report = call("report", bench.folder)
    assert report.code == 0
    assert "| Could not be answered | 1 |" in report.output


# --- Grading ----------------------------------------------------------------------------------

GRADER = (
    'return [dict(correct=row["text"] == task["info"]["answer"], detail=row["text"])',
    'print("graded", *[t["id"] for t, _ in items])\n'
    '    return [dict(correct=dict(x=None).get(task["id"], task["id"] == "a"), detail=row["text"])',
)


def test_grading(bench):
    """AC-21 and AC-19"""
    text = f"open({str(bench.root / 'ran')!r}, 'w'); raise SystemExit"
    folder = bench.make_run(
        {"a": {}, "b": {"text": text}, "l": {"finish_reason": "length"}, "e": {"text": ""}, "x": {}},
        ids="ablexz",
    )
    bench.write_part("ablexz", GRADER)
    result = call("grade", folder)
    assert result.code == 1
    (graded,) = [line for line in result.output.splitlines() if line.startswith("graded")]
    assert sorted(graded.split()[1:]) == ["a", "b", "e", "x"]
    assert result.output.rstrip().endswith("could not decide about 1: x")
    grades = {grade["id"]: grade["correct"] for grade in lines(folder / "grades.jsonl")}
    assert grades == {"a": True, "b": False, "l": False, "e": False, "x": None}
    assert not (bench.root / "ran").exists()

    # A grader that fails leaves the old grades alone.
    before = (folder / "grades.jsonl").read_bytes()
    bench.write_part("ablexz", ("return [dict(correct=", "return [{}['x'] and dict(correct="))
    assert call("grade", folder).code not in (0, 2)
    assert (folder / "grades.jsonl").read_bytes() == before


@pytest.mark.parametrize("case", ["locked", "open session", "other tasks"])
def test_no_grading(bench, case):
    """AC-21"""
    folder = bench.make_run({"a": {}})
    with open(folder / "lock", "w") as lock:
        if case == "locked":
            fcntl.flock(lock, fcntl.LOCK_EX)
        elif case == "open session":
            benchmark.Folder(folder).event("session", session="s2", limit_minutes=40, commit="c")
        else:
            bench.write_part("abcde", ("content=i", "content=i + '?'"))
        assert call("grade", folder).code == 2
    assert not (folder / "grades.jsonl").exists()


# --- Reporting --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "correct, total, low, high",
    [(113, 130, 80.1, 91.7), (0, 10, 0.0, 27.8), (10, 10, 72.2, 100.0)],
)
def test_wilson_interval(correct, total, low, high):
    """AC-22"""
    assert [round(100 * x, 1) for x in benchmark.wilson(correct, total)] == [low, high]


def test_report(bench):
    """AC-22"""
    times = dict(zip("abcd", [1, 2, 3, 10]))
    answers: dict[str, Any] = {i: {"seconds": s, "completion_tokens": 100 * s} for i, s in times.items()}
    answers["b"]["finish_reason"] = "length"
    answers["c"]["text"] = "wrong"
    answers["d"]["at"] = "2026-12-26T11:30:00+00:00"
    cut = {"kind": "cut", "session": "s1", "task": "e", "reason": "x"}
    asked = {"kind": "asked", "session": "s1"}
    events = [{**asked, "task": "e"}, cut, cut, cut, {**asked, "task": "f"}]
    folder = bench.make_run(answers, ids="abcdefgh", balance_after=98.9, events=events)

    ungraded = call("report", folder)
    assert ungraded.code == 1
    assert "grade" in ungraded.output and "Correct" not in ungraded.output

    assert call("grade", folder).code == 0
    result = call("report", folder)
    assert result.code == 0, result.output
    assert result.output.startswith(f"## fake: {QWEN}, thinking high\n")
    table = [line for line in result.output.splitlines() if line.startswith("| ")]
    rows = dict(line.strip("| ").split(" | ", 1) for line in table[1:])
    low, high = (100 * x for x in benchmark.wilson(2, 4))
    expected = {
        "Correct": f"2/4 = 50.0% (95% interval {low:.1f}-{high:.1f}%)",
        "Stopped at the token limit": "1",
        "Could not be answered": "1",
        "Started, not finished": "1",
        "Could not be graded (count as not correct)": "0",
        "Never asked": "2",
        "Tokens per answer, with thinking": "mean 400, median 250",
        "Seconds per answer": "mean 4.0, median 2.5",
        "Requests at the same time": "2",
        "GPU": "L4",
        "Model file": "unsloth/Qwen4-35B-A3B-GGUF, UD-IQ4_XS",
        "Slots x context": "2 x 65536",
        "llama.cpp": "b100",
        "Sampling": "temperature 1.0, top_p 0.95, top_k 20, presence_penalty 0.0",
        "Token limit": "1000",
        "Seed": "31, unless a task has its own",
        "First and last answer (UTC)": "2026-12-25T10:00, 2026-12-26T11:30",
        "colab-serve": "c0ffee",
        "GPU time": "20.0 minutes",
        "Fall of the balance": "1.10 CU (of the whole account; may lag behind)",
        "Cost that counts for the limit": "1.10 CU (at least 3.0 CU per hour)",
    }
    assert {name: rows.get(name) for name in expected} == expected
    assert "Estimate" not in result.output


def test_estimate(bench):
    """AC-23"""
    ids = [f"t{n}" for n in range(100)]
    answers = {i: {"seconds": 50.0 if n % 2 else 150.0} for n, i in enumerate(ids[:20])}
    folder = bench.make_run(answers, ids=ids, preset=NEMOTRON)
    result = call("report", folder)
    assert result.code == 1
    assert "| With the mean time per answer | 37.8 | 1.9 |" in result.output
    assert "| Upper value | 45.3 | 2.3 |" in result.output
    assert "`--max-cu 3.7`" in result.output
    assert "80 tasks" in result.output

    shutil.rmtree(folder)
    folder = bench.make_run(dict(list(answers.items())[:9]), ids=ids, preset=NEMOTRON)
    assert "Estimate" not in call("report", folder).output


@pytest.mark.parametrize("first, second, p", [(6, 24, "0.0014"), (8, 3, "0.23"), (0, 0, "1")])
def test_comparison(bench, first, second, p):
    """AC-24"""
    ids = [f"t{n}" for n in range(140)]
    wrong = {"text": "wrong"}
    only_first, only_second = set(ids[:first]), set(ids[first : first + second])
    one = bench.make_run({i: wrong if i in only_second else {} for i in ids[:130]}, ids=ids)
    # The second run has 10 more answers, all of them correct.
    two = bench.make_run({i: wrong if i in only_first else {} for i in ids}, ids=ids, preset=NEMOTRON)
    assert call("grade", one).code == call("grade", two).code == 0
    result = call("report", one, two)
    assert result.code == 0, result.output
    comparison = result.output.partition("## Comparison")[2]
    assert "| Tasks that both have answered | 130 |" in comparison
    assert f"| fake: {QWEN}, thinking high | {130 - second}/130 = " in comparison
    assert f"| fake: {NEMOTRON}, thinking high | {130 - first}/130 = " in comparison
    assert f"| Only the first is correct | {first} |" in comparison
    assert f"| Only the second is correct | {second} |" in comparison
    assert f"| p (exact McNemar test, two-sided) | {p} |" in comparison
    assert ("There is a difference" in comparison) == (p == "0.0014")
    assert "Warning" not in comparison


@pytest.mark.parametrize("different", ["tasks", "info", "llama.cpp"])
def test_what_may_be_compared(bench, different):
    """AC-25"""
    one = bench.make_run({i: {} for i in "ab"})
    assert call("grade", one).code == 0
    ids = "abcdef" if different == "tasks" else "abcde"
    version = "b200" if different == "llama.cpp" else "b100"
    two = bench.make_run({i: {} for i in "ab"}, ids=ids, preset=NEMOTRON, llama_cpp=version)
    if different == "info":
        bench.write_part("abcde", ('answer="Answer', 'more=1, answer="Answer'))
    assert call("grade", two).code == 0
    result = call("report", one, two)
    if different == "llama.cpp":
        assert result.code == 0
        assert "Warning: the runs used different llama.cpp versions, b100 and b200." in result.output
    else:
        assert result.code == 2
        assert ("grader" if different == "info" else "tasks") in result.output


@pytest.mark.parametrize("tokens", [8192, 16384, None])
def test_comparison_of_thinking_budgets(bench, tokens):
    """AC-13 of the thinking budget"""
    one = bench.make_run({i: {} for i in "ab"})
    conditions = json.loads((one / "run.json").read_text())
    budget = tokens and {**conditions["thinking_budget"], "tokens": tokens}
    (one / "run.json").write_text(json.dumps({**conditions, "thinking_budget": budget}))
    two = bench.make_run({i: {} for i in "ab"}, preset=NEMOTRON)
    assert call("grade", one).code == call("grade", two).code == 0
    result = call("report", one, two)
    assert result.code == 0, result.output
    assert f"| Thinking limit | {f'{tokens} tokens' if tokens else 'none'} |" in result.output
    warning = result.output.partition("Warning: ")[2]
    if tokens == 16384:
        assert warning == ""
    else:
        assert "thinking_budget" in warning
        assert str(tokens) in warning and "16384" in warning


# --- Parts ------------------------------------------------------------------------------------


def test_download(tmp_path):
    """AC-26"""
    asked = []

    class Files(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"data")

    server = HTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/set.jsonl"
    data = tmp_path / "data"
    try:
        with pytest.raises(ValueError, match="SHA-256"):
            benchmark.download_file(url, "0" * 64, data)
        assert list(data.iterdir()) == []
        sha256 = hashlib.sha256(b"data").hexdigest()
        path = benchmark.download_file(url, sha256, data)
        assert path.read_bytes() == b"data" and path.parent == data
        assert benchmark.download_file(url, sha256, data) == path
        assert len(asked) == 2
    finally:
        server.shutdown()
        server.server_close()


# --- The real systemd -------------------------------------------------------------------------


def systemd(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60)


def has_systemd() -> bool:
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        inhibit = ["systemd-inhibit", "--what=idle:sleep", "--mode=block", "true"]
        probe = ["systemd-run", "--user", "--quiet", "--wait", "--collect", *inhibit]
        return subprocess.run(probe, capture_output=True, timeout=20).returncode == 0
    return False


@pytest.mark.skipif(not has_systemd(), reason="needs a systemd user session")
def test_gpu_closes_after_the_script_is_killed_with_real_systemd(bench):
    """AC-6, with real units and the fake `colab`."""
    for name in ("systemd-run", "systemctl", "systemd-inhibit"):
        (bench.fake.ssh_dir / name).unlink()
    bench.fake.set(replies={i: [{"hold": True}] for i in ORDER})
    process = bench.start(IDLE_TIMEOUT_SECONDS=1)
    try:
        until(lambda: bench.fake.asked, "a request")
        (session,) = [event["session"] for event in bench.events("session")]
        unit = f"colab-serve-bench-{session}"
        units = [f"{unit}.service", f"{unit}-close.timer"]
        assert systemd("is-active", *units).stdout.split() == ["active", "active"]
        assert len(bench.fake.leaked) == 1
        process.kill()
        process.wait()
        until(lambda: bench.fake.leaked == [], "the idle timeout")
    finally:
        process.kill()
        code = call("close", bench.folder).code
    assert code == 0
    assert "active" not in systemd("is-active", *units).stdout.split()
    assert benchmark.Folder(bench.folder).unclosed() == []
    assert not any(map(is_alive, bench.fake.pids()))
