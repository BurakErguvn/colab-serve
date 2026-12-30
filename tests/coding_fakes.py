"""Helpers for the tests of the sandbox and of the coding parts. All tasks here are our own.

Code of a "model" runs only in the real sandbox, in tests as well. Without a working `bwrap`, the
tests that need it are skipped, and the others use `FakeSandbox`, which runs nothing.
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import importlib.util
import io
import json
import os
import pickle
import subprocess
import sys
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"

spec = importlib.util.spec_from_file_location("benchmark_with_coding", SCRIPTS / "benchmark.py")
benchmark = sys.modules["benchmark_with_coding"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

coding = benchmark.load_part(SCRIPTS / "benchmark_parts" / "coding.py")
quick = benchmark.load_part(SCRIPTS / "benchmark_parts" / "coding_quick.py")
sandbox = coding.sandbox


def bwrap_works() -> bool:
    """Whether a small program runs in it. Some systems have the command, but do not allow it."""
    command = "bwrap --unshare-all --unshare-user --disable-userns --ro-bind /usr /usr"
    command += " --symlink usr/lib /lib --symlink usr/lib64 /lib64 /usr/bin/python3 -I -c print(7)"
    try:
        done = subprocess.run(command.split(), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.stdout == "7\n"


needs_bwrap = pytest.mark.skipif(not bwrap_works(), reason="needs a working bwrap")


def call(*args: Any) -> SimpleNamespace:
    """Call the script inside of this process."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        code = benchmark.main([str(arg) for arg in args])
    return SimpleNamespace(code=code, output=output.getvalue())


class FakeSandbox:
    """Stands in for `sandbox.execute`. `reply` gives the outcome of a job; no code runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, reply: Callable[[Any], Any]) -> None:
        self.reply = reply
        self.jobs: list[Any] = []
        monkeypatch.setattr(sandbox, "execute", self.execute)

    async def execute(self, job: Any) -> Any:
        if "version_info" in job.code:  # the test program at the beginning
            return sandbox.Outcome(output="3.12\n")
        self.jobs.append(job)
        return self.reply(job)


# --- Tasks ------------------------------------------------------------------------------------


def pack(data: bytes) -> str:
    return base64.b64encode(zlib.compress(data)).decode()


def pack_tests(tests: list[tuple[str, str]]) -> str:
    rows = [{"input": i, "output": o, "testtype": "stdin"} for i, o in tests]
    return pack(pickle.dumps(json.dumps(rows)))


def problem(
    name: str = "p1",
    public: list[tuple[str, str]] = [("1", "1")],
    private: list[tuple[str, str]] = [],
    *,
    difficulty: str = "hard",
    function: str | None = None,
) -> dict[str, Any]:
    """One line of the file of LiveCodeBench. A task for a function has starter code."""
    starter = f"class Solution:\n    def {function}(self, n: List[int]) -> int:\n        "
    return {
        "question_id": name,
        "question_content": f"Solve {name}.\r\nIt is not easy.",
        "difficulty": difficulty,
        "starter_code": starter if function else "",
        "public_test_cases": json.dumps([{"input": i, "output": o} for i, o in public]),
        "private_test_cases": pack_tests(private),
        "metadata": json.dumps({"func_name": function} if function else {}),
    }


def humaneval(
    name: str = "HumanEval/0",
    prompt: str = "def f(x):\n",
    solution: str = "    return x\n",
    base: list[Any] = [[1]],
    plus: list[Any] = [],
    entry_point: str = "f",
) -> dict[str, Any]:
    """One line of the file of HumanEval+."""
    return {
        "task_id": name,
        "prompt": prompt,
        "canonical_solution": solution,
        "entry_point": entry_point,
        "base_input": base,
        "plus_input": plus,
        "atol": 0,
    }


def tasks_of(part: ModuleType, folder: Path, *problems: dict[str, Any]) -> list[dict[str, Any]]:
    """Let a part load these problems from a file of its own format."""
    folder.mkdir(exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in problems)
    path = folder / "problems"
    if part is quick:
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)
    return part.load_tasks(lambda url, sha256: path)


def fenced(code: str) -> str:
    return f"Here it is:\n```python\n{code}\n```\nGood luck!"


def grades(part: ModuleType, task: dict[str, Any], *codes: str) -> list[dict[str, Any]]:
    """Grade some answers to one task."""
    return part.grade([(task, {"text": fenced(code)}) for code in codes])


def verdicts(part: ModuleType, task: dict[str, Any], *codes: str) -> list[bool | None]:
    return [grade["correct"] for grade in grades(part, task, *codes)]


# --- Processes --------------------------------------------------------------------------------


def descendants(pid: int) -> set[int]:
    """All processes below this one, as far as this computer shows them."""
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError):
            parent = int(stat.read_text().rpartition(")")[2].split()[1])
            children.setdefault(parent, []).append(int(stat.parent.name))
    found, new = set(), [pid]
    while new:
        new = [child for parent in new for child in children.get(parent, [])]
        found.update(new)
    return found - {os.getpid()}
