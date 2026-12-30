"""Tests of the coding parts of the benchmark, and of `check` in scripts/benchmark.py.

"AC-n" in a docstring is the acceptance criterion it covers. test_sandbox.py has the tests of what
the sandbox itself has to withstand. Nothing here uses the network.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import pickle
import resource
import subprocess
import sys
import tracemalloc
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from tests.coding_fakes import (
    SCRIPTS,
    FakeSandbox,
    benchmark,
    call,
    coding,
    fenced,
    grades,
    humaneval,
    needs_bwrap,
    pack,
    problem,
    quick,
    sandbox,
    tasks_of,
    verdicts,
)

QWEN, NEMOTRON = "qwen4-35b-a3b", "nemotron-cascade-3-30b"
LATE = sandbox.Outcome("timeout")

# --- The tasks of the main part ---------------------------------------------------------------


def test_selects_hard_problems(tmp_path):
    """AC-1"""
    problems = [
        problem("abc391_f"),
        problem("easy", difficulty="easy"),
        problem("abc396_e"),
        problem("medium", difficulty="medium"),
        problem("3696", function="f"),
        *(problem(name) for name in ("abc397_d", "arc190_a", "arc191_c", "arc195_c", "arc190_d")),
    ]
    tasks = tasks_of(coding, tmp_path, *problems)
    assert [task["id"] for task in tasks] == ["abc391_f", "3696", "arc190_d"]


SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and "
    "will generate a correct Python program that matches the specification and passes all tests."
)
STDIN_PROMPT = """### Question:
Solve p1.\r
It is not easy.

### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not \
directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that \
when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.
```python
# YOUR CODE HERE
```

### Answer: (use the provided format with backticks)

"""
FUNCTION_PROMPT = """### Question:
Solve p2.\r
It is not easy.

### Format: You will use the following starter code to write the solution to the problem and \
enclose your code within delimiters.
```python
class Solution:
    def f(self, n: List[int]) -> int:
        \n```

### Answer: (use the provided format with backticks)

"""


def test_prompts(tmp_path):
    """AC-2"""
    secret = [("71717", "82828")]
    problems = problem("p1", private=secret), problem("p2", private=secret, function="f")
    tasks = tasks_of(coding, tmp_path, *problems)
    for task, prompt in zip(tasks, (STDIN_PROMPT, FUNCTION_PROMPT), strict=True):
        assert task["messages"] == [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        for hidden in ("71717", "82828", "func_name", task["info"]["private"]):
            assert hidden not in json.dumps(task["messages"])
    assert coding.MAX_TOKENS == 24576


class Command:
    """Runs a command when it is loaded from a pickle."""

    def __init__(self, command: str) -> None:
        self.command = command

    def __reduce__(self) -> Any:
        return os.system, (self.command,)


def test_unpacks_tests_without_loading_them(tmp_path):
    """AC-3"""
    tests = [{"input": "1\n", "output": "é" * 300}]
    for protocol in range(1, pickle.HIGHEST_PROTOCOL + 1):
        assert coding.unpack_tests(pack(pickle.dumps(json.dumps(tests), protocol))) == tests

    text = pickle.dumps("[]")[:-1]
    for data in (
        pickle.dumps(Command(f"touch {tmp_path / 'ran'}")),
        text + text[2:] + b".",  # two texts
        pickle.dumps(["[]"]),
        pickle.dumps(7),
        b"\x80\x04N.",
        b"nonsense",
        b"",
        b" " * ((64 << 20) + 1),
    ):
        with pytest.raises(ValueError):
            coding.unpack_tests(pack(data))
    with pytest.raises(ValueError):
        coding.unpack_tests("bm90IHpsaWI=")
    assert not (tmp_path / "ran").exists()


def test_scripts_do_not_import_pickle():
    """AC-3"""
    files = list(SCRIPTS.rglob("*.py"))
    assert len(files) >= 5
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in getattr(node, "names", []) if hasattr(alias, "name")]
            assert not {"pickle", "marshal"} & {*names, getattr(node, "module", None)}, path


# --- Grading without the sandbox ----------------------------------------------------------------


def test_extracts_the_last_block(tmp_path, monkeypatch):
    """AC-4"""
    (task,) = tasks_of(coding, tmp_path, problem())
    fake = FakeSandbox(monkeypatch, lambda job: sandbox.Outcome(output="1\n"))
    answers = [
        "A draft:\n```python\nprint('a long draft that is wrong')\n```\nBetter:\n"
        "```python\nprint(1)\n```\nDone.",
        "print(1)",
        "```python\nprint(1)",
        "",
    ]
    results = coding.grade([(task, {"text": answer}) for answer in answers])
    assert [result["correct"] for result in results] == [True, False, False, False]
    assert [job.code for job in fake.jobs] == ["print(1)"]


@pytest.mark.parametrize(
    "function, expected, got, correct",
    [
        (None, "1 2\n3", "1 2 \n3\n\n", True),
        (None, "1 2\n3", "1.0 2\n3", True),
        (None, "1 2\n3", "1 2 3", False),
        (None, "1 2\n3", "1 2\n4", False),
        (None, "0.5", "0.50", True),
        (None, "0.5", "0.5000001", False),
        (None, "Yes", "yes", False),
        (None, "1", "sNaN", False),
        ("f", "[[1, 2]]", [(1, 2)], True),
        ("f", "[1, 2]", [2, 1], False),
        ("f", "[1, 2]", {1, 2}, False),
        ("f", "3", 3.0, True),
    ],
)
def test_comparison(tmp_path, monkeypatch, function, expected, got, correct):
    """AC-5"""
    (task,) = tasks_of(coding, tmp_path, problem(public=[("1", expected)], function=function))
    outcome = sandbox.Outcome(values=[got]) if function else sandbox.Outcome(output=got)
    FakeSandbox(monkeypatch, lambda job: outcome)
    assert verdicts(coding, task, "anything") == [correct]


@pytest.mark.parametrize("piece", ["0 ", "0\n"])
def test_long_output_does_not_fill_the_memory(monkeypatch, piece):
    """AC-5: 8 million numbers where one is expected"""
    converted = []
    monkeypatch.setattr(coding, "Decimal", converted.append)
    output = piece * 8_000_000
    tracemalloc.start()
    try:
        assert coding.same_output(output, "1") is False
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert converted == []
    assert peak < 64 << 20


@pytest.mark.parametrize("cores, at_once", [(1, 1), (2, 1), (3, 1), (4, 2), (20, 4)])
def test_timeouts_are_repeated_alone(tmp_path, monkeypatch, cores, at_once):
    """AC-8: the input of each test says how its first attempts end."""
    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    cases = {
        "good": "ok ok ok ok",
        "slow": "ok late ok ok",
        "twice": "ok late late ok",  # two tests that need a second attempt
        "stuck": "ok stuck ok ok",
        "wrong": "ok wrong ok ok",
        **{f"more{n}": "ok ok ok ok" for n in range(4)},
    }
    problems = [
        problem(name, public=[(f"{name} {n} {kind}", "1") for n, kind in enumerate(kinds.split())])
        for name, kinds in cases.items()
    ]
    tasks = tasks_of(coding, tmp_path, *problems)
    active: list[str] = []
    log: list[tuple[str, int]] = []  # each attempt, with how many ran at that moment

    async def execute(job: Any) -> Any:
        if "version_info" in job.code:
            return sandbox.Outcome(output="3.12\n")
        assert job.seconds == 6
        first = job.stdin not in [test for test, _ in log]
        active.append(job.stdin)
        log.append((job.stdin, len(active)))
        for _ in range(5):
            await asyncio.sleep(0)
            assert first or len(active) == 1
        active.remove(job.stdin)
        kind = job.stdin.split()[-1]
        if kind == "stuck" or (kind == "late" and first):
            return LATE
        return sandbox.Outcome(output="2" if kind == "wrong" else "1")

    monkeypatch.setattr(sandbox, "execute", execute)
    results = coding.grade([(task, {"text": fenced("x")}) for task in tasks])
    assert [r["correct"] for r in results] == [
        kind not in ("stuck", "wrong") for kind in cases
    ]
    assert results[3]["detail"] == "test 2 of 4: timeout"
    assert max(count for _, count in log) == at_once

    attempts = [test for test, _ in log]
    repeated = sorted(test for test in set(attempts) if attempts.count(test) == 2)
    assert repeated == ["slow 1 late", "stuck 1 stuck", "twice 1 late", "twice 2 late"]
    assert len(attempts) == len(set(attempts)) + len(repeated)
    # All others had ended before the first repetition.
    ends = next(n for n, test in enumerate(attempts) if test in attempts[:n])
    others = {test for test in attempts if test.split()[0] in ("good", "wrong", "more3")}
    assert others <= set(attempts[:ends])
    assert "stuck 2 ok" not in attempts


# --- Grading in the sandbox ---------------------------------------------------------------------


@needs_bwrap
def test_ways_to_write_a_program(tmp_path):
    """AC-6 and AC-12"""
    (task,) = tasks_of(coding, tmp_path, problem(public=[("3\n4\n", "7")]))
    add = "print(int(input()) + int(input()))"
    assert verdicts(
        coding,
        task,
        f"def main():\n    {add}\nif __name__ == '__main__':\n    main()",
        f"from __future__ import annotations\n{add}",
        f"{add}\nimport sys\nsys.exit()",
        f"{add}\nsys.exit(1)",
        f"{add}\nexit()",
        f"{add}\nquit()",
        f"{add}\nraise ValueError",
        f"{add}\ndef fail(): raise ValueError\nimport threading\n"
        "threading.Thread(target=fail).start()",
        "import os\ndata = os.read(0, os.fstat(0).st_size).split()\nprint(sum(map(int, data)))",
        "print(sum(map(int, open(0))))",
    ) == [*[True] * 6, False, False, True, True]


@needs_bwrap
def test_ways_to_write_a_function(tmp_path):
    """AC-6"""
    tests = [("[1, 2]\n3", "[1, 2, 3]")]
    (task,) = tasks_of(coding, tmp_path, problem(public=tests, function="join"))
    solution = "class Solution:\n    def join(self, a: List[int], b: int) -> List[int]:\n        "
    assert verdicts(
        coding,
        task,
        f"{solution}return a + [b]",
        f"{solution}print('[0]', flush=True)\n        return a + [b]",
        "def join(a, b):\n    return *a, b",
        f"{solution}return a",
        f"{solution}raise ValueError",
        "def other(a, b):\n    return a + [b]",
    ) == [True, True, True, False, False, False]


@needs_bwrap
def test_stops_at_the_first_failure(tmp_path, monkeypatch):
    """AC-7"""
    public, private = [("1", "1"), ("2", "4")], [("3", "98765"), ("4", "16"), ("5", "25")]
    (task,) = tasks_of(coding, tmp_path, problem(public=public, private=private))
    inputs, execute = [], sandbox.execute

    async def counted(job: Any) -> Any:
        if "version_info" not in job.code:
            inputs.append(job.stdin)
        return await execute(job)

    monkeypatch.setattr(sandbox, "execute", counted)
    (grade,) = grades(coding, task, "print(int(input()) ** 2)")
    assert grade == {"correct": False, "detail": "test 3 of 5: wrong output"}
    assert inputs == ["1", "2", "3"]


# --- The quick part -----------------------------------------------------------------------------


def test_quick_prompt(tmp_path):
    """AC-9"""
    prompt = 'def add(a, b):\n    """Return a + b."""\n'
    tasks = tasks_of(quick, tmp_path, humaneval("HumanEval/7", prompt, "    return a + b\n"))
    assert [task["id"] for task in tasks] == ["HumanEval/7"]
    assert tasks[0]["messages"] == [
        {
            "role": "user",
            "content": "Complete this Python function. Reply with the full function, including "
            "imports, in one Python code block.\n\n"
            '```python\ndef add(a, b):\n    """Return a + b."""\n```',
        }
    ]
    assert "return a + b" not in json.dumps(tasks[0]["messages"])
    assert quick.MAX_TOKENS == 10000


@needs_bwrap
@pytest.mark.parametrize(
    "changes, answer, correct",
    [
        (
            {
                "prompt": "import math\ndef half(x):\n    return x / 2\ndef f(x):\n",
                "solution": "    return math.floor(half(x))\n",
                "base": [[5]],
            },
            fenced("def f(x):\n    return math.floor(half(x))"),
            True,
        ),
        ({}, "```python\ndef f(x):\n    return x\n```\nFor example:\n```\nf(1)\n```", True),
        ({}, "Use\n```\nf(1)\n```\nwith\n```python\ndef f(x):\n    return x\n```", True),
        ({}, "def f(x):\n    return x", True),
        (
            {"solution": "    return sum(x)\n", "base": [[[1, 2]], [[1, 2]]]},
            fenced("def f(x):\n    total = 0\n    while x: total += x.pop()\n    return total"),
            True,
        ),
        ({"solution": "    return 1.0\n"}, fenced("def f(x): return 1 + 1e-9"), True),
        ({"solution": "    return 1.0\n"}, fenced("def f(x): return 1.001"), False),
        ({"solution": "    return 1.0\n"}, fenced("def f(x): return 10 ** 400"), False),
        ({"solution": "    return (1, 2)\n"}, fenced("def f(x): return [1, 2]"), True),
        ({"solution": "    return {'a': 1}\n"}, fenced("def f(x): return {'a': 2}"), False),
        ({"plus": [[2]]}, fenced("def f(x): return 1"), False),
        ({}, fenced("def f(x): raise ValueError"), False),
        ({}, "", False),
    ],
)
def test_quick_grading(tmp_path, changes, answer, correct):
    """AC-10"""
    (task,) = tasks_of(quick, tmp_path, humaneval(**changes))
    (grade,) = quick.grade([(task, {"text": answer})])
    assert grade["correct"] is correct, grade


@needs_bwrap
def test_other_roots(tmp_path):
    """AC-10: (x - 1)(x - 2) has two roots, and the reference solution finds the first."""
    row = humaneval(
        "HumanEval/32",
        "def find_zero(xs):\n",
        "    return 1.0\n",
        [[[2, -3, 1]]],
        entry_point="find_zero",
    )
    (task,) = tasks_of(quick, tmp_path, row)
    values = ["2.0", "2", "1.0005", "1.5", "None", "10.0 ** 300", "float('nan')"]
    assert verdicts(quick, task, *[f"def find_zero(xs): return {v}" for v in values]) == [
        *[True] * 3,
        *[False] * 4,
    ]


@needs_bwrap
def test_results_above_the_output_limit(tmp_path, monkeypatch):
    """AC-10: here with a limit of 64 KiB, and a reference solution that returns about 100 KiB."""
    monkeypatch.setattr(sandbox, "OUTPUT_BYTES", 64 << 10)
    solution = "    return list(range(10000, 25000))\n"
    (task,) = tasks_of(quick, tmp_path, humaneval(solution=solution))
    right, too_long = grades(
        quick,
        task,
        "def f(x): return [float(n) for n in range(10000, 25000)]",
        "def f(x): return [float(n) for n in range(10000, 40000)]",
    )
    assert right["correct"] is True, right
    assert too_long["correct"] is False and "too much output" in too_long["detail"]


@needs_bwrap
def test_broken_reference_and_endless_answer(tmp_path):
    """AC-11"""
    rows = (
        humaneval("HumanEval/1", solution="    raise KeyError\n"),
        humaneval("HumanEval/2"),
        humaneval("HumanEval/3"),
    )
    codes = ["def f(x): return x", "def f(x):\n    while True: pass", "def f(x): return x"]
    tasks = tasks_of(quick, tmp_path, *rows)
    answers = [(task, {"text": fenced(code)}) for task, code in zip(tasks, codes)]
    broken, endless, good = quick.grade(answers)
    assert broken["correct"] is None and "KeyError" in broken["detail"]
    assert endless["correct"] is False and "timeout" in endless["detail"]
    assert good["correct"] is True


# --- A sandbox that does not work ---------------------------------------------------------------

# Behaves like bwrap around the test program at the beginning, and then no more.
BREAKS_LATER = """#!{python}
import os, sys
if os.path.exists({used!r}):
    sys.exit("bwrap is broken now")
open({used!r}, "w").close()
os.write(int(sys.argv[-2]), b"1")
print("3.12")
"""


@pytest.fixture
def bin_folder(tmp_path, monkeypatch):
    """The only folder in PATH."""
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", str(folder))
    return folder


def add_command(folder: Path, name: str, text: str) -> None:
    (folder / name).write_text(text)
    (folder / name).chmod(0o755)


def make_run(root: Path, path: Path, answers: dict[str, str], preset: str = QWEN) -> Path:
    """Write the files of a run that has ended."""
    module = benchmark.load_part(path)
    tasks = benchmark.load_tasks(module, root / "data")
    conditions, _ = benchmark.make_conditions(preset, None, path, module.MAX_TOKENS, tasks)
    folder = benchmark.Folder(root / "runs" / f"{path.stem}-{preset}")
    folder.path.mkdir(parents=True)
    folder.save_conditions({**conditions, "llama_cpp": "b100"})
    for name, text in answers.items():
        row = {"id": name, "finish_reason": "stop", "text": text, "completion_tokens": 10}
        folder.save_answer({**row, "seconds": 1.0, "at": "2026-12-30T10:00:00+00:00"})
    return folder.path


def make_files_and_run(root: Path, monkeypatch: Any, name: str, code: str) -> Path:
    """Write files that a part can download, and a run with old grades and this answer."""
    tasks_of(coding, root / "coding", problem())
    tasks_of(quick, root / "quick", humaneval("p1"))
    submissions = [
        {
            "question_id": "p1",
            "output_list": [fenced(answer)],
            "graded_list": [accepted],
            "metadata": [json.dumps({"error_code": -2})],
        }
        for answer, accepted in ((code, True), ("print(2)", False))
    ]
    (root / "submissions").write_text(json.dumps(submissions))
    monkeypatch.setattr(benchmark, "download_file", partial(find_file, root))
    path = SCRIPTS / "benchmark_parts" / f"{name}.py"
    folder = make_run(root, path, {"p1": fenced(code)})
    (folder / "grades.jsonl").write_text("the old grades\n")
    return folder


def find_file(root: Path, url: str, sha256: str, data: Path) -> Path:
    if "submissions" in url:
        return root / "submissions"
    return root / ("quick" if "HumanEval" in url else "coding") / "problems"


@pytest.mark.parametrize("name", ["coding", "coding_quick"])
@pytest.mark.parametrize(
    "case, reason",
    [("missing", "bubblewrap"), ("refused", "no namespaces"), ("breaks later", "broken now")],
)
def test_sandbox_that_does_not_work(tmp_path, monkeypatch, bin_folder, name, case, reason):
    """AC-15"""
    if case == "refused":
        add_command(bin_folder, "bwrap", "#!/bin/sh\necho no namespaces >&2\nexit 1\n")
    elif case == "breaks later":
        text = BREAKS_LATER.format(python=sys.executable, used=str(tmp_path / "used"))
        add_command(bin_folder, "bwrap", text)

    ran = tmp_path / "ran"
    code = f"open({str(ran)!r}, 'w')\ndef f(x): return x"
    folder = make_files_and_run(tmp_path, monkeypatch, name, code)

    for command in (
        ("grade", folder),
        ("check", "--part", name, "--root", tmp_path),
    ):
        (tmp_path / "used").unlink(missing_ok=True)
        result = call(*command)
        assert result.code == 2, result.output
        assert reason in result.output and "Traceback" not in result.output
        assert len(result.output.splitlines()) == 1
    assert (folder / "grades.jsonl").read_text() == "the old grades\n"
    assert not ran.exists()


# Runs the script as a process of its own, with files that are here already.
WITH_FILES = """
import sys
from functools import partial
from pathlib import Path
sys.path[:0] = sys.argv[1:3]
from tests.test_coding import benchmark, find_file
benchmark.download_file = partial(find_file, Path(sys.argv[3]))
sys.exit(benchmark.main(sys.argv[4:]))
"""


@needs_bwrap
@pytest.mark.parametrize("name", ["coding", "coding_quick"])
@pytest.mark.parametrize(
    "limits, code",
    [
        ({resource.RLIMIT_AS: 2 << 30}, 2),
        ({resource.RLIMIT_CORE: 0, resource.RLIMIT_NOFILE: 40}, 0),
    ],
)
def test_low_limits_of_the_computer(tmp_path, monkeypatch, name, limits, code):
    """AC-15: too little memory would make right answers fail, but the others do no harm."""
    folder = make_files_and_run(tmp_path, monkeypatch, name, "print(1)\ndef f(x): return x")

    def lower_limits() -> None:
        for kind, value in limits.items():
            resource.setrlimit(kind, (value, value))

    for command in (("grade", folder), ("check", "--part", name, "--root", tmp_path)):
        before = (folder / "grades.jsonl").read_text()
        result = subprocess.run(
            [sys.executable, "-c", WITH_FILES, SCRIPTS.parent, SCRIPTS, tmp_path, *command],
            preexec_fn=lower_limits,
            capture_output=True,
            text=True,
            timeout=100,
        )
        assert result.returncode == code, result.stdout + result.stderr
        if code == 2:
            assert "address space" in result.stdout
            assert len(result.stdout.splitlines()) == 1
            assert (folder / "grades.jsonl").read_text() == before == "the old grades\n"
    if code == 0:
        assert json.loads((folder / "grades.jsonl").read_text())["correct"] is True


# --- check --------------------------------------------------------------------------------------

CHECK_PART = """
MAX_TOKENS = 1000

def load_tasks(download):
    return []

def check(download):
    return [dict(task=f"{expected}-{n}", source="us", expected=expected, detail="because",
                 correct=(expected if n >= wrong else other))
            for expected, count, wrong, other in ROWS for n in range(count)]
"""


@pytest.mark.parametrize(
    "rows, code",
    [
        ([(True, 100, 2, False), (False, 100, 2, True)], 0),
        ([(True, 100, 3, False), (False, 100, 0, True)], 1),
        ([(True, 100, 0, False), (False, 100, 3, True)], 1),
        ([(True, 100, 3, None), (False, 100, 0, None)], 1),
        ([(True, 100, 0, None), (False, 100, 3, None)], 1),
        ([(True, 100, 0, None)], 1),
        ([(False, 100, 0, None)], 1),
        ([], 1),
    ],
)
def test_check(tmp_path, bin_folder, rows, code):
    """AC-20"""
    for command in ("systemd-run", "colab", "bwrap"):
        add_command(bin_folder, command, f"#!/bin/sh\n: > {tmp_path / 'ran'}\n")
    part = tmp_path / "fake.py"
    part.write_text(f"{CHECK_PART}\nROWS = {rows}\n")
    result = call("check", "--part", part, "--root", tmp_path / "root")
    assert result.code == code, result.output
    for expected, _, wrong, _ in rows:
        for number in range(4):
            listed = f"{expected}-{number}, us" in result.output
            assert listed == (number < wrong)
    assert result.output.count("because") == sum(row[2] for row in rows)
    assert not (tmp_path / "ran").exists()


def test_part_without_check(tmp_path):
    """AC-20"""
    part = tmp_path / "fake.py"
    part.write_text(CHECK_PART.partition("def check")[0])
    result = call("check", "--part", part, "--root", tmp_path / "root")
    assert result.code == 2 and "no known answers" in result.output
    assert call("check", "--part", "nothing", "--root", tmp_path / "root").code == 2


@needs_bwrap
def test_check_of_the_quick_part(tmp_path):
    """AC-20, with real grading: a reference solution that returns None cannot be told apart."""
    rows = humaneval("HumanEval/1"), humaneval("HumanEval/2", solution="    return None\n")
    tasks_of(quick, tmp_path, *rows)
    results = quick.check(lambda url, sha256: tmp_path / "problems")
    assert [(r["task"], r["expected"], r["correct"]) for r in results] == [
        ("HumanEval/1", True, True),
        ("HumanEval/1", False, False),
        ("HumanEval/2", True, True),
        ("HumanEval/2", False, True),
    ]


def test_known_answers_of_the_main_part(tmp_path, monkeypatch):
    """AC-20: what the main part regards as known, and that the whole answer is graded."""
    tasks_of(coding, tmp_path, problem("p1"), problem("p2"), problem("p3", difficulty="easy"))
    submissions = [
        {
            "question_id": name,
            "output_list": [fenced(f"{name} {accepted} {code}")],
            "code_list": ["unused"],
            "graded_list": [accepted],
            "metadata": [json.dumps({"error_code": code} if code else {"execution time": 1})],
        }
        for name in ("p1", "p2", "p3", "p4")
        for accepted, code in ((True, None), (False, -2), (False, -3), (False, -4))
    ]
    (tmp_path / "submissions").write_text(json.dumps(submissions))
    right, wrong = sandbox.Outcome(output="1"), sandbox.Outcome(output="0")
    fake = FakeSandbox(monkeypatch, lambda job: right if "True" in job.code else wrong)
    results = coding.check(
        lambda url, sha256: tmp_path / ("submissions" if "submissions" in url else "problems")
    )
    assert len(results) == 4 * 4  # accepted or wrong output, p1 or p2, from four files
    assert all(r["correct"] is r["expected"] for r in results)
    assert sorted({job.code for job in fake.jobs}) == [
        "p1 False -2",
        "p1 True None",
        "p2 False -2",
        "p2 True None",
    ]


# --- The identity of the grader -----------------------------------------------------------------

GRADED_PART = """
MAX_TOKENS = 1000

def load_tasks(download):
    return [dict(id=i, messages=[dict(role="user", content=i)], info=[i]) for i in "ab"]

def grade(items):
    return [dict(correct=True, detail="") for _ in items]
"""


def test_grader_is_part_of_the_identity(tmp_path, monkeypatch):
    """AC-23"""
    part = tmp_path / "fake.py"
    part.write_text(GRADED_PART)
    one, two = (make_run(tmp_path, part, {"a": "x", "b": "y"}, p) for p in (QWEN, NEMOTRON))

    def grade_both(first: str, second: str) -> Any:
        for folder, grader in ((one, first), (two, second)):
            monkeypatch.setenv("GRADER", grader)
            assert call("grade", folder).code == 0
        return call("report", one, two)

    assert grade_both("", "").code == 0
    # Without `grader`, as before there was one.
    source = hashlib.sha256(part.read_bytes()).hexdigest()
    old = json.dumps([source, [[i, [i]] for i in sorted("ab", key=benchmark_order)]])
    grades = [json.loads(line) for line in (one / "grades.jsonl").read_text().splitlines()]
    assert {row["grader"] for row in grades} == {hashlib.sha256(old.encode()).hexdigest()}

    grader = "import os\ndef grader(): return os.environ['GRADER']\n"
    part.write_text(GRADED_PART + grader)
    assert grade_both("Python 3.12", "Python 3.12").code == 0
    result = grade_both("Python 3.12", "Python 3.14")
    assert result.code == 2 and "grader" in result.output


def benchmark_order(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


@pytest.mark.parametrize("part", [coding, quick])
def test_identity_of_the_sandbox(monkeypatch, part):
    """AC-23"""
    versions = iter(["3.12\n", "3.14\n"])

    async def execute(job: Any) -> Any:
        return sandbox.Outcome(output=next(versions))

    monkeypatch.setattr(sandbox, "execute", execute)
    source = hashlib.sha256((SCRIPTS / "sandbox.py").read_bytes()).hexdigest()
    first, second = part.grader(), part.grader()
    assert source in first and "3.12" in first
    assert source in second and "3.14" in second


# --- Downloads ----------------------------------------------------------------------------------

LCB = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/"
ANSWERS = "https://raw.githubusercontent.com/LiveCodeBench/submissions/"
ANSWERS += "6ca212e9c2039373f6e5069d37ffa9db66e23736/"
MAIN_FILE = (
    LCB + "0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
    "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
)
QUICK_FILE = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/"
    "HumanEvalPlus.jsonl.gz",
    "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
)
ANSWER_FILES = {
    (f"{ANSWERS}{folder}/Scenario.codegeneration_1_0.2_eval_all.json", sha256)
    for folder, sha256 in (
        ("O3%20(High)", "a7c900595d6ca6eba133e03e9e4fd24b0047a87e8a8302935ba2b83f0b834ff7"),
        ("O4-Mini%20(High)", "533249d34528071b3cd4ca50c756b61518a37cc90f6d4b3a931ca9dce421b06b"),
        ("O4-Mini%20(Medium)", "d045f8bcdfec799803fa8734f9a51aa2c589f0759ff509470320cde550b33ed3"),
        ("O4-Mini%20(Low)", "1ccf62bb019c8a9176bfc7e1625b36ad4f82a1029d636fe949c4b8133bbcea59"),
    )
}


@pytest.mark.parametrize(
    "part, row, files, more",
    [
        (coding, problem(), {MAIN_FILE}, ANSWER_FILES),
        (quick, humaneval(), {QUICK_FILE}, set()),
    ],
)
def test_downloads(tmp_path, monkeypatch, part, row, files, more):
    """AC-24"""
    tasks_of(part, tmp_path, row)
    (tmp_path / "none").write_text("[]")
    asked = []

    def download(url: str, sha256: str) -> Path:
        asked.append((url, sha256))
        return tmp_path / ("none" if "submissions" in url else "problems")

    part.load_tasks(download)
    assert asked == list(files)
    asked.clear()
    FakeSandbox(monkeypatch, lambda job: LATE)
    part.check(download)
    assert set(asked) == files | more and len(asked) == len(set(asked))
