"""Coding, the quick part: the 164 functions of HumanEval+, as in the measurements of 2026-12.

An answer is right if its function returns the same as the reference solution for every input. Both
run in the sandbox of scripts/sandbox.py, each in a process of its own.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent.parent))  # for a part loaded from its path
import sandbox

MAX_TOKENS = 10000
PROBLEMS = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/"
    "HumanEvalPlus.jsonl.gz",
    "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
)
REQUEST = (
    "Complete this Python function. Reply with the full function, including imports, "
    "in one Python code block."
)
FIND_ZERO = "HumanEval/32"  # finds a root of a polynomial, and there may be several

SECONDS = 90.0
LOADING_SECONDS = 5.0
CALL_SECONDS = 2.0  # at least, or CALL_FACTOR times as long as the reference solution
CALL_FACTOR = 5
REFERENCE_OUTPUT_BYTES = 512 << 20  # the results of HumanEval/15 have 150 MB


def load_tasks(download: Any) -> list[dict[str, Any]]:
    keys = ("prompt", "entry_point", "canonical_solution", "base_input", "plus_input", "atol")
    tasks = []
    with gzip.open(download(*PROBLEMS), "rt", encoding="utf-8") as file:
        for problem in map(json.loads, file):
            content = f"{REQUEST}\n\n```python\n{problem['prompt']}```"
            tasks.append(
                {
                    "id": problem["task_id"],
                    "messages": [{"role": "user", "content": content}],
                    "info": {key: problem[key] for key in keys},
                }
            )
    return tasks


def extract_code(answer: str) -> str:
    """Return the longest code block, or everything if there is none."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", answer, flags=re.DOTALL)
    return max(blocks, key=len) if blocks else answer


def same(value: Any, expected: Any, tolerance: float) -> bool:
    if isinstance(value, float) or isinstance(expected, float):
        try:
            return value == expected or math.isclose(
                value, expected, rel_tol=1e-7, abs_tol=tolerance
            )
        except (TypeError, OverflowError):
            return False
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(value, (list, tuple))
            and len(value) == len(expected)
            and all(same(a, b, tolerance) for a, b in zip(value, expected))
        )
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and value.keys() == expected.keys()
            and all(same(value[key], expected[key], tolerance) for key in expected)
        )
    return value == expected


def is_root(value: Any, coefficients: list[float]) -> bool:
    try:
        total = sum(c * math.pow(value, power) for power, c in enumerate(coefficients))
    except (TypeError, ValueError, OverflowError):
        return False
    return abs(total) <= 1e-4


async def judge(task: dict[str, Any], answer: str, run: sandbox.Run) -> dict[str, Any]:
    info = task["info"]
    prompt, name = info["prompt"], info["entry_point"]
    inputs = info["base_input"] + info["plus_input"]
    job = partial(
        sandbox.Job,
        seconds=SECONDS,
        prelude="__import__('sys').setrecursionlimit(5000)",
        module="solution",
        function=name,
        calls=tuple(map(json.dumps, inputs)),
    )
    reference = await run(
        job(prompt + info["canonical_solution"], output_bytes=REFERENCE_OUTPUT_BYTES)
    )
    if reference.problem:
        return {"correct": None, "detail": f"the reference solution failed: {reference.problem}"}

    limits = [max(CALL_SECONDS, CALL_FACTOR * seconds) for seconds in reference.seconds]
    # The model may rely on the imports and helper functions of the prompt without repeating them.
    code = prompt.split(f"def {name}")[0] + extract_code(answer)
    outcome = await run(
        job(
            code,
            limits=(LOADING_SECONDS, *limits),
            output_bytes=reference.output_bytes + sandbox.OUTPUT_BYTES,
        )
    )
    find_zero = task["id"] == FIND_ZERO
    tolerance = 1e-3 if find_zero else info["atol"] or 1e-6
    for number, (value, expected) in enumerate(zip(outcome.values, reference.values), 1):
        if not (
            same(value, expected, tolerance)
            or (find_zero and is_root(value, inputs[number - 1][0]))
        ):
            detail = f"input {number} of {len(inputs)}: wrong result"
            return {"correct": False, "detail": detail}
    if outcome.problem:
        detail = f"after {len(outcome.values)} of {len(inputs)} inputs: {outcome.problem}"
        return {"correct": False, "detail": detail}
    return {"correct": True, "detail": f"right for all {len(inputs)} inputs"}


def grade(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    return sandbox.judge(partial(judge, task, answer["text"]) for task, answer in items)


def grader() -> str:
    return sandbox.identity()


def check(download: Any) -> list[dict[str, Any]]:
    """Grade the reference solutions, and functions that return nothing."""
    known, items = [], []
    for task in load_tasks(download):
        info = task["info"]
        for source, body, expected in (
            ("reference solution", info["canonical_solution"], True),
            ("return None", "    return None\n", False),
        ):
            known.append({"task": task["id"], "source": source, "expected": expected})
            items.append((task, {"text": f"```python\n{info['prompt']}{body}```"}))
    return [row | result for row, result in zip(known, grade(items), strict=True)]
