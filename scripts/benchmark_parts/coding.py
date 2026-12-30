"""Coding, the main part: 75 hard contest problems of LiveCodeBench, from January to April 2025.

An answer is right if its program passes every test. The programs run in the sandbox of
scripts/sandbox.py. Prompts, tests and rules are those of LiveCodeBench (MIT license), so that its
published answers can show whether this grader decides in the same way.
"""

from __future__ import annotations

import base64
import json
import pickletools
import sys
import zlib
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent.parent))  # for a part loaded from its path
import sandbox

MAX_TOKENS = 24576  # the thinking limit of 16384, and room for the answer
SECONDS = 6.0  # for each test
MAX_UNPACKED_BYTES = 64 << 20

PROBLEMS = (
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/"
    "0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
    "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
)
# Their statements accept more than one answer, but their tests know only one.
SEVERAL_ANSWERS = {"abc396_e", "abc397_d", "arc190_a", "arc191_c", "arc195_c"}

# Published answers, together with what the grader of LiveCodeBench has said about them.
SUBMISSIONS = (
    "https://raw.githubusercontent.com/LiveCodeBench/submissions/"
    "6ca212e9c2039373f6e5069d37ffa9db66e23736/{}/Scenario.codegeneration_1_0.2_eval_all.json"
)
SUBMITTERS = {
    "O3%20(High)": "a7c900595d6ca6eba133e03e9e4fd24b0047a87e8a8302935ba2b83f0b834ff7",
    "O4-Mini%20(High)": "533249d34528071b3cd4ca50c756b61518a37cc90f6d4b3a931ca9dce421b06b",
    "O4-Mini%20(Medium)": "d045f8bcdfec799803fa8734f9a51aa2c589f0759ff509470320cde550b33ed3",
    "O4-Mini%20(Low)": "1ccf62bb019c8a9176bfc7e1625b36ad4f82a1029d636fe949c4b8133bbcea59",
}
WRONG_ANSWER = -2

SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and "
    "will generate a correct Python program that matches the specification and passes all tests."
)
STDIN_FORMAT = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
    "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
FUNCTION_FORMAT = (
    "You will use the following starter code to write the solution to the problem and enclose your "
    "code within delimiters."
)

# What LiveCodeBench runs before every solution. The starter code of LeetCode relies on it.
STAR_IMPORTS = (
    "string re datetime collections heapq bisect copy math random statistics itertools functools "
    "operator io sys json builtins typing"
).split()
IMPORTS = "\n".join(
    [f"from {name} import *" for name in STAR_IMPORTS]
    + [f"import {name}" for name in STAR_IMPORTS if name not in ("builtins", "typing")]
    + ["sys.setrecursionlimit(50000)"]
)


def load_tasks(download: Any) -> list[dict[str, Any]]:
    tasks = []
    with open(download(*PROBLEMS), encoding="utf-8") as file:
        for problem in map(json.loads, file):
            if problem["difficulty"] != "hard" or problem["question_id"] in SEVERAL_ANSWERS:
                continue
            info = {
                "public": problem["public_test_cases"],
                "private": problem["private_test_cases"],
                "function": json.loads(problem["metadata"]).get("func_name"),
            }
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": make_prompt(problem)},
            ]
            tasks.append({"id": problem["question_id"], "messages": messages, "info": info})
    return tasks


def make_prompt(problem: dict[str, Any]) -> str:
    starter = problem["starter_code"]
    return (
        f"### Question:\n{problem['question_content']}\n\n"
        f"### Format: {FUNCTION_FORMAT if starter else STDIN_FORMAT}\n"
        f"```python\n{starter or '# YOUR CODE HERE'}\n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )


def unpack_tests(packed: str) -> list[dict[str, str]]:
    """Decode the private tests: JSON as the only text of a pickle, which is never loaded."""
    allowed = {"PROTO", "FRAME", "MEMOIZE", "BINPUT", "LONG_BINPUT", "STOP"}
    strings = {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}
    try:
        unpacker = zlib.decompressobj()
        data = unpacker.decompress(base64.b64decode(packed), MAX_UNPACKED_BYTES + 1)
    except zlib.error as exc:
        raise ValueError(f"the tests cannot be unpacked: {exc}") from exc
    if len(data) > MAX_UNPACKED_BYTES:
        raise ValueError("the unpacked tests are too large")
    texts = []
    for operation, value, _ in pickletools.genops(data):
        if operation.name in strings:
            texts.append(value)
        elif operation.name not in allowed:
            raise ValueError(f"the tests contain the pickle operation {operation.name}")
    if len(texts) != 1:
        raise ValueError(f"the tests contain {len(texts)} texts instead of one")
    return json.loads(texts[0])


def extract_code(answer: str) -> str | None:
    """Return what is between the last two lines with ```."""
    lines = answer.split("\n")
    fences = [number for number, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return None
    return "\n".join(lines[fences[-2] + 1 : fences[-1]])


def same_output(output: str, expected: str) -> bool:
    """Compare line by line. Numbers may be written in another way, but are not rounded."""
    output, expected = output.strip(), expected.strip()
    # Before they are split: the output can be long enough to fill the memory with its pieces.
    if output.count("\n") != expected.count("\n"):
        return False
    return all(map(same_line, output.split("\n"), expected.split("\n")))


def same_line(line: str, expected: str) -> bool:
    line, expected = line.strip(), expected.strip()
    if line == expected:
        return True
    expected_parts = expected.split()
    parts = line.split(maxsplit=len(expected_parts))
    if len(parts) != len(expected_parts):
        return False
    try:
        return all(Decimal(a) == Decimal(b) for a, b in zip(parts, expected_parts))
    except InvalidOperation:
        return False


def without_tuples(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [without_tuples(item) for item in value]
    if isinstance(value, dict):
        return {key: without_tuples(item) for key, item in value.items()}
    return value


def make_job(code: str, function: str | None, given: str) -> sandbox.Job:
    if function is None:
        return sandbox.Job(code, SECONDS, stdin=given, prelude=IMPORTS)
    return sandbox.Job(
        code,
        SECONDS,
        prelude=IMPORTS,
        function=f"Solution().{function} if 'Solution' in globals() else {function}",
        calls=(json.dumps([json.loads(line) for line in given.split("\n")]),),
    )


async def judge(task: dict[str, Any], answer: str, run: sandbox.Run) -> dict[str, Any]:
    if (code := extract_code(answer)) is None:
        return {"correct": False, "detail": "no code block"}
    info = task["info"]
    tests = json.loads(info["public"]) + unpack_tests(info["private"])
    for number, test in enumerate(tests, 1):
        outcome = await run(make_job(code, info["function"], test["input"]))
        if problem := outcome.problem:
            pass
        elif info["function"] is None:
            problem = "" if same_output(outcome.output, test["output"]) else "wrong output"
        elif without_tuples(outcome.values[0]) != json.loads(test["output"]):
            problem = "wrong result"
        if problem:
            return {"correct": False, "detail": f"test {number} of {len(tests)}: {problem}"}
    return {"correct": True, "detail": f"passed all {len(tests)} tests"}


def grade(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    return sandbox.judge(partial(judge, task, answer["text"]) for task, answer in items)


def grader() -> str:
    return sandbox.identity()


def check(download: Any) -> list[dict[str, Any]]:
    """Grade published answers that LiveCodeBench has accepted, or rejected for a wrong output.

    Timeouts and errors are left out, because they also depend on the computer.
    """
    tasks = {task["id"]: task for task in load_tasks(download)}
    known, items = [], []
    for name, sha256 in SUBMITTERS.items():
        submissions = json.loads(download(SUBMISSIONS.format(name), sha256).read_bytes())
        for submission in submissions:
            if (task := tasks.get(submission["question_id"])) is None:
                continue
            accepted = submission["graded_list"][0]
            if accepted or json.loads(submission["metadata"][0]).get("error_code") == WRONG_ANSWER:
                source = name.replace("%20", " ")
                known.append({"task": task["id"], "source": source, "expected": accepted})
                items.append((task, {"text": submission["output_list"][0]}))
    return [row | result for row, result in zip(known, grade(items), strict=True)]
