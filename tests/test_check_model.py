"""Tests for scripts/check_model.py, which compares the architecture diagrams with the code.

Every test runs the script as a subprocess on a small project that matches its diagrams,
usually after one change. "AC-n" in a docstring is the acceptance criterion it covers.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_model.py"

SCHEDULER = """\
import enum


class RuntimeState(str, enum.Enum):
    STOPPED = "stopped"
    READY = "ready"


class Manager:
    slots: int = 1

    async def acquire(self):
        self.hidden = 1


class _Waiter:
    pass
"""

CONFIG = """\
from typing import Literal

Effort = Literal["low"]


class Settings:
    pass
"""

TYPES = """\
# Types

## `scheduler.py`

```mermaid
classDiagram
    class RuntimeState
    class Manager {
        +slots
        +acquire()
    }
```

## `config.py`

```mermaid
classDiagram
    class Settings
    Settings --> Manager
```
"""

STATES = """\
# States

```mermaid
stateDiagram-v2
    [*] --> STOPPED
    STOPPED --> READY : start
    READY --> STOPPED : stop
```
"""

CONFIG_SECTION = TYPES[TYPES.index("## `config.py`") :]
CONFIG_DIAGRAM = CONFIG_SECTION[CONFIG_SECTION.index("```mermaid") :]
STORE_CLASS = "\n\nclass Store:\n    pass\n"
PLANNED_STORE = "    class Store {\n        <<planned>>\n        +load()\n    }\n    Manager --> Store\n"
PLANNED_STATE = '    state "DRAINING «planned»" as DRAINING\n    READY --> DRAINING\n'


class Project:
    """A source folder and a model folder that match until a test changes them."""

    def __init__(self, folder: Path):
        self.source = folder / "code"
        self.model = folder / "diagrams"
        self.write("code/scheduler.py", SCHEDULER)
        self.write("code/config.py", CONFIG)
        self.write("diagrams/types.md", TYPES)
        self.write("diagrams/states.md", STATES)

    def path(self, name: str) -> Path:
        return self.source.parent / name

    def write(self, name: str, text: str) -> None:
        self.path(name).parent.mkdir(parents=True, exist_ok=True)
        self.path(name).write_text(text, encoding="utf-8")

    def replace(self, name: str, old: str, new: str) -> None:
        text = self.path(name).read_text(encoding="utf-8")
        assert text.count(old) == 1, f"{old!r} must occur exactly once in {name}"
        self.write(name, text.replace(old, new))

    def append(self, name: str, text: str) -> None:
        self.write(name, self.path(name).read_text(encoding="utf-8") + text)

    def add_to_scheduler_diagram(self, lines: str) -> None:
        self.replace("diagrams/types.md", "        +acquire()\n    }\n", "        +acquire()\n    }\n" + lines)

    def add_to_config_diagram(self, lines: str) -> None:
        self.replace("diagrams/types.md", "    Settings --> Manager\n", "    Settings --> Manager\n" + lines)

    def add_to_state_diagram(self, lines: str) -> None:
        self.replace("diagrams/states.md", "    READY --> STOPPED : stop\n", "    READY --> STOPPED : stop\n" + lines)

    def place(self, name: str, text: str, occurrence: int = 1) -> str:
        """The 'path:line:' prefix for the given occurrence of a line, compared without indentation."""
        lines = self.path(name).read_text(encoding="utf-8").split("\n")
        numbers = [number for number, line in enumerate(lines, 1) if line.strip() == text]
        return f"{self.path(name)}:{numbers[occurrence - 1]}:"

    def check(self) -> subprocess.CompletedProcess:
        return run("--source", self.source, "--model", self.model)


def run(*arguments, script: Path = SCRIPT, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *map(str, arguments)],
        capture_output=True,
        encoding="utf-8",
        cwd=cwd,
        timeout=30,
    )


def assert_match(result: subprocess.CompletedProcess) -> None:
    assert (result.returncode, result.stderr) == (0, "")
    assert len(result.stdout.splitlines()) == 1


def assert_problem(result: subprocess.CompletedProcess, *parts: str) -> None:
    """One line on stderr contains all the parts."""
    assert (result.returncode, result.stdout) == (1, "")
    assert any(all(part in line for part in parts) for line in result.stderr.splitlines()), result.stderr


def assert_only_problem(result: subprocess.CompletedProcess, *parts: str) -> None:
    """The single line on stderr contains all the parts, so no other check can hide a missing one."""
    assert_problem(result, *parts)
    assert len(result.stderr.splitlines()) == 1, result.stderr


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path.resolve())


def test_matching_project_reports_counts(project):
    """AC-1: underscore classes and type aliases need not be drawn."""
    result = project.check()
    assert_match(result)
    assert "3 public classes" in result.stdout
    assert "2 states" in result.stdout


def test_public_class_missing_from_the_diagrams(project):
    """AC-2"""
    project.append("code/config.py", "\n\nclass Extra:\n    pass\n")
    line = project.place("code/config.py", "class Extra:")
    assert_only_problem(project.check(), line, "Extra", "add", "## `config.py`")


@pytest.mark.parametrize(
    "code",
    [
        "try:\n    class Extra:\n        pass\nexcept ImportError:\n    pass\n",
        "try:\n    pass\nexcept ImportError:\n    class Extra:\n        pass\n",
        "if True:\n    pass\nelse:\n    class Extra:\n        pass\n",
        "with open('x'):\n    class Extra:\n        pass\n",
    ],
    ids=["try", "except", "else", "with"],
)
def test_class_in_a_module_level_block_counts(project, code):
    """AC-3"""
    project.append("code/config.py", code)
    assert_only_problem(project.check(), project.place("code/config.py", "class Extra:"), "Extra", "add")


@pytest.mark.parametrize("outer", ["def build():", "class _Outer:"])
def test_nested_class_does_not_count(project, outer):
    """AC-3"""
    project.append("code/config.py", f"\n\n{outer}\n    class Extra:\n        pass\n")
    assert_match(project.check())


def test_underscore_class_may_be_drawn(project):
    """AC-4"""
    project.add_to_scheduler_diagram("    class _Waiter\n")
    assert_match(project.check())


def test_drawn_underscore_class_must_exist(project):
    """AC-4"""
    project.add_to_scheduler_diagram("    class _Ghost\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "class _Ghost"), "_Ghost", "remove")


def test_type_alias_is_not_a_class(project):
    """AC-5"""
    project.add_to_config_diagram("    class Effort\n")
    line = project.place("diagrams/types.md", "class Effort")
    assert_only_problem(project.check(), line, "Effort", "no such class", "remove")


def test_drawn_class_must_exist(project):
    """AC-6"""
    project.add_to_scheduler_diagram("    class Ghost\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "class Ghost"), "Ghost", "remove")


def test_class_named_only_in_a_relation(project):
    """AC-6"""
    project.add_to_scheduler_diagram("    Manager --> Ghost\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "Manager --> Ghost"), "Ghost", "remove")


def test_relation_does_not_declare_a_class(project):
    """AC-6"""
    project.replace("diagrams/types.md", "    class Settings\n", "")
    result = project.check()
    assert_problem(result, project.place("diagrams/types.md", "Settings --> Manager"), "Settings", "add")
    assert_problem(result, project.place("code/config.py", "class Settings:"), "Settings", "add")


def test_class_declared_twice(project):
    """AC-7"""
    project.add_to_scheduler_diagram("    class Manager\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "class Manager"), "Manager", "remove")


def test_class_in_the_wrong_section_is_one_problem(project):
    """AC-8"""
    project.replace("diagrams/types.md", CONFIG_SECTION, "")
    project.add_to_scheduler_diagram("    class Settings\n    Settings --> Manager\n")
    line = project.place("diagrams/types.md", "class Settings")
    assert_only_problem(project.check(), line, "Settings", "move", "`config.py`")


def test_class_also_drawn_in_the_wrong_section(project):
    """AC-8"""
    project.add_to_scheduler_diagram("    class Settings\n")
    line = project.place("diagrams/types.md", "class Settings")
    assert_only_problem(project.check(), line, "Settings", "move", "`config.py`")


def test_module_without_public_classes_needs_no_section(project):
    """AC-9"""
    project.write("code/util.py", "def helper():\n    pass\n")
    assert_match(project.check())


def test_module_in_a_subfolder(project):
    """AC-9"""
    project.write("code/sub/store.py", "class Store:\n    pass\n")
    assert_only_problem(project.check(), f"{project.path('code/sub/store.py')}:1:", "Store", "add", "## `sub/store.py`")

    project.append("diagrams/types.md", "\n## `sub/store.py`\n\n```mermaid\nclassDiagram\n    class Store\n```\n")
    assert_match(project.check())


def test_same_class_name_in_two_modules(project):
    """AC-9"""
    project.write("code/sub/store.py", "class Settings:\n    pass\n")
    line = f"{project.path('code/sub/store.py')}:1:"
    assert_only_problem(project.check(), line, "Settings", "add", "## `sub/store.py`")


def test_section_of_a_missing_module(project):
    """AC-10"""
    project.append("diagrams/types.md", "\n## `gone.py`\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "## `gone.py`"), "gone.py", "remove")


def test_members_may_be_left_out(project):
    """AC-11"""
    project.replace("diagrams/types.md", "        +slots\n", "")
    assert_match(project.check())


@pytest.mark.parametrize("member, name", [("+release()", "release"), ("+hidden", "hidden")])
def test_drawn_member_must_be_in_the_class_body(project, member, name):
    """AC-11"""
    project.replace("diagrams/types.md", "        +slots\n", f"        +slots\n        {member}\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", member), "Manager", name, "remove")


@pytest.mark.parametrize("assignment", ["shared[0] = 1", "shared.size = 1"])
def test_changing_an_outer_object_does_not_define_a_member(project, assignment):
    """AC-11: only names assigned in the class body are members."""
    project.replace("code/scheduler.py", "    slots: int = 1\n", f"    slots: int = 1\n    {assignment}\n")
    project.replace("diagrams/types.md", "        +slots\n", "        +slots\n        +shared\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "+shared"), "Manager", "shared", "remove")


def test_planned_class(project):
    """AC-12"""
    project.add_to_config_diagram(PLANNED_STORE)
    assert_match(project.check())


def test_planned_module(project):
    """AC-12"""
    project.append("diagrams/types.md", f"\n## `store.py`\n\n```mermaid\nclassDiagram\n{PLANNED_STORE}```\n")
    assert_match(project.check())


def test_planned_class_excuses_only_its_own_section(project):
    """AC-10 and AC-12: a planned class elsewhere does not make a missing module a planned one."""
    project.add_to_config_diagram(PLANNED_STORE)
    project.append("diagrams/types.md", "\n## `gone.py`\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "## `gone.py`"), "gone.py", "remove")


@pytest.mark.parametrize("module", ["config.py", "scheduler.py"])
def test_planned_class_that_exists(project, module):
    """AC-13"""
    project.add_to_config_diagram(PLANNED_STORE)
    project.append(f"code/{module}", STORE_CLASS)
    line = project.place("diagrams/types.md", "class Store {")
    assert_only_problem(project.check(), line, "Store", "remove", "<<planned>>")


def test_planned_state(project):
    """AC-14"""
    project.add_to_state_diagram(PLANNED_STATE)
    assert_match(project.check())


def test_planned_state_that_exists(project):
    """AC-14"""
    project.add_to_state_diagram(PLANNED_STATE)
    project.replace("code/scheduler.py", '    READY = "ready"\n', '    READY = "ready"\n    DRAINING = "draining"\n')
    line = project.place("diagrams/states.md", 'state "DRAINING «planned»" as DRAINING')
    assert_only_problem(project.check(), line, "DRAINING", "remove", "«planned»")


@pytest.mark.parametrize("label", ["DRAINNG «planned»", "DRAINING <<planned>>"])
def test_wrong_declaration_of_a_planned_state(project, label):
    """AC-14: the message shows the right form."""
    project.add_to_state_diagram(PLANNED_STATE.replace("DRAINING «planned»", label))
    line = project.place("diagrams/states.md", f'state "{label}" as DRAINING')
    assert_only_problem(project.check(), line, 'state "DRAINING «planned»" as DRAINING')


def test_marker_in_an_unchecked_diagram(project):
    """AC-15"""
    project.write("diagrams/parts.md", "```mermaid\nflowchart TB\n    a[Store <<planned>>]\n```\n")
    assert_only_problem(project.check(), project.place("diagrams/parts.md", "a[Store <<planned>>]"), "planned", "use")


def test_marker_in_a_relation_label(project):
    """AC-15"""
    project.replace("diagrams/types.md", "Settings --> Manager", "Settings --> Manager : «planned»")
    line = project.place("diagrams/types.md", "Settings --> Manager : «planned»")
    assert_only_problem(project.check(), line, "planned", "use")


@pytest.mark.parametrize("line", ["READY --> STOPPED : «planned»", 'state "DRAINING «planned»" as DRAINING now'])
def test_marker_elsewhere_in_a_state_diagram(project, line):
    """AC-15"""
    project.add_to_state_diagram(f"    {line}\n")
    assert_only_problem(project.check(), project.place("diagrams/states.md", line), "planned", "use")


def test_marker_in_a_comment(project):
    """AC-15"""
    project.write("diagrams/parts.md", "```mermaid\nflowchart TB\n    %% Store <<planned>>\n    a --> b\n```\n")
    assert_match(project.check())


def test_state_missing_from_the_diagram(project):
    """AC-16"""
    project.replace("code/scheduler.py", '    READY = "ready"\n', '    READY = "ready"\n    STOPPING = "stopping"\n')
    assert_only_problem(project.check(), str(project.path("code/scheduler.py")), "STOPPING", "add")


def test_drawn_state_must_exist(project):
    """AC-16"""
    project.add_to_state_diagram("    READY --> PAUSED\n")
    assert_only_problem(project.check(), project.place("diagrams/states.md", "READY --> PAUSED"), "PAUSED", "remove")


def test_private_name_is_not_a_state(project):
    """AC-16"""
    project.replace("code/scheduler.py", '    READY = "ready"\n', '    READY = "ready"\n    _paused = 1\n')
    assert_match(project.check())


def test_states_are_compared_by_member_name(project):
    """AC-17"""
    project.write("diagrams/states.md", STATES.replace("STOPPED", "stopped").replace("READY", "ready"))
    result = project.check()
    assert_problem(result, project.place("diagrams/states.md", "[*] --> stopped"), " stopped:")
    assert_problem(result, str(project.path("code/scheduler.py")), " STOPPED:")


@pytest.mark.parametrize("order", [1, -1])
def test_state_diagrams_are_combined(project, order):
    """AC-18: only one of the two diagrams shows READY."""
    diagrams = [
        "```mermaid\nstateDiagram-v2\n    [*] --> STOPPED\n```\n",
        "```mermaid\nstateDiagram-v2\n    STOPPED --> READY : start\n    READY --> STOPPED : stop\n```\n",
    ]
    project.write("diagrams/states.md", "\n".join(diagrams[::order]))
    assert_match(project.check())


def test_no_state_diagram(project):
    """AC-18"""
    project.write("diagrams/states.md", "# States\n")
    assert_only_problem(project.check(), str(project.model), "no state diagram", "add")


def test_state_named_only_in_a_note(project):
    """AC-18"""
    project.add_to_state_diagram("    note right of GHOST : x\n")
    line = project.place("diagrams/states.md", "note right of GHOST : x")
    assert_only_problem(project.check(), line, "GHOST", "remove")


def test_runtime_state_not_found(project):
    """AC-19"""
    start, end = SCHEDULER.index("class RuntimeState"), SCHEDULER.index("class Manager")
    project.write("code/scheduler.py", SCHEDULER[:start] + SCHEDULER[end:])
    project.replace("diagrams/types.md", "    class RuntimeState\n", "")
    assert_only_problem(project.check(), f"{project.path('code/scheduler.py')}: ", "RuntimeState", "not found")


@pytest.mark.parametrize(
    "text, line",
    [
        ("```mermaid\nflowchart TB\n    a --> b\n", 1),
        ("```mermaid\n```\n", 1),
        ("```mermaid\n%% only a comment\n\n```\n", 1),
        ("```mermaid\nclassDiagrm\n    class Settings\n```\n", 2),
        ("~~~mermaid\nflowchart TB\n~~~\n", 1),
        ("- item\n\n  ```mermaid\n  flowchart TB\n  ```\n", 3),
        ("```Mermaid\nflowchart TB\n```\n", 1),
        ("```mermaid\nflowchart TB\n    a --> b\n\n```mermaid\nflowchart TB\n    c --> d\n```\n", 1),
    ],
    ids=["unclosed", "empty", "only-comment", "typo", "tildes", "indented", "upper-case", "unclosed-before-another"],
)
def test_block_that_cannot_be_checked(project, text, line):
    """AC-20"""
    project.write("diagrams/parts.md", text)
    assert_only_problem(project.check(), f"{project.path('diagrams/parts.md')}:{line}:")


@pytest.mark.parametrize(
    "line",
    [
        "clas Foo",
        "namespace x {",
        "Manager : +slots",
        'class _Waiter["x"]',
        "Manager --> RuntimeState state",
        "direction LR now",
    ],
)
def test_unsupported_line_in_a_class_diagram(project, line):
    """AC-21"""
    project.add_to_scheduler_diagram(f"    {line}\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", line), "unsupported", "remove")


def test_unclosed_class_body(project):
    """AC-21: the class itself is correct, so only its body can be the problem."""
    project.add_to_scheduler_diagram("    class _Waiter {\n")
    line = project.place("diagrams/types.md", "class _Waiter {")
    assert_only_problem(project.check(), line, "_Waiter", "never closed", "add")


@pytest.mark.parametrize("line", ["+acquire(ctx) Lease", "<<enumeration>>"])
def test_unsupported_member(project, line):
    """AC-21: a stereotype may only be the first line of the body."""
    project.replace("diagrams/types.md", "+acquire()", line)
    assert_only_problem(project.check(), project.place("diagrams/types.md", line), "unsupported", "remove")


def test_unsupported_stereotype(project):
    """AC-21"""
    project.replace("diagrams/types.md", "        +slots\n", "        <<service>> x\n        +slots\n")
    line = project.place("diagrams/types.md", "<<service>> x")
    assert_only_problem(project.check(), line, "unsupported", "remove")


@pytest.mark.parametrize("line", ["STOPPED -> READY", "STOPPED --> READY now", "direction LR now"])
def test_unsupported_line_in_a_state_diagram(project, line):
    """AC-21"""
    project.add_to_state_diagram(f"    {line}\n")
    assert_only_problem(project.check(), project.place("diagrams/states.md", line), "unsupported", "remove")


def test_text_after_the_diagram_type(project):
    """AC-21"""
    project.replace("diagrams/states.md", "stateDiagram-v2", "stateDiagram-v2 LR")
    line = project.place("diagrams/states.md", "stateDiagram-v2 LR")
    assert_only_problem(project.check(), line, "unsupported", "remove")


def test_class_diagram_without_classes(project):
    """AC-21"""
    project.append("diagrams/types.md", "\n```mermaid\nclassDiagram\n```\n")
    assert_only_problem(project.check(), project.place("diagrams/types.md", "classDiagram", occurrence=3))


def test_state_diagram_without_transitions(project):
    """AC-21"""
    project.append("diagrams/states.md", "\n```mermaid\nstateDiagram-v2\n```\n")
    assert_only_problem(project.check(), project.place("diagrams/states.md", "stateDiagram-v2", occurrence=2))


def test_supported_syntax(project):
    """AC-22"""
    enumeration = "    class RuntimeState {\n        <<enumeration>>\n    }\n"
    project.replace("diagrams/types.md", "    class RuntimeState\n", enumeration)
    project.add_to_config_diagram("    direction LR\n    %% a comment\n\n    Manager <|-- Settings\n")
    project.add_to_state_diagram("    direction LR\n    %% a comment\n\n    note left of READY : x\n")
    assert_match(project.check())


def test_class_diagram_before_any_module_heading(project):
    """AC-23"""
    project.write("diagrams/types.md", CONFIG_DIAGRAM + "\n" + TYPES.replace(CONFIG_SECTION, ""))
    assert_problem(project.check(), project.place("diagrams/types.md", "classDiagram"), "move", "heading")


def test_class_diagram_after_the_module_section(project):
    """AC-23"""
    project.replace("diagrams/types.md", CONFIG_DIAGRAM, "## Notes\n\n" + CONFIG_DIAGRAM)
    line = project.place("diagrams/types.md", "classDiagram", occurrence=2)
    assert_problem(project.check(), line, "move", "heading")


def test_module_heading_with_other_text(project):
    """AC-23: such a heading names no module."""
    project.replace("diagrams/types.md", "## `config.py`", "## `config.py` types")
    line = project.place("diagrams/types.md", "classDiagram", occurrence=2)
    assert_problem(project.check(), line, "move", "heading")


def test_subheading_stays_in_the_module_section(project):
    """AC-23"""
    project.replace("diagrams/types.md", CONFIG_DIAGRAM, "### Detail\n\n" + CONFIG_DIAGRAM)
    assert_match(project.check())


def test_quoted_fence_does_not_close_a_mermaid_block(project):
    """AC-20"""
    project.replace("diagrams/types.md", CONFIG_DIAGRAM, CONFIG_DIAGRAM.replace("\n```\n", "\n```>\n"))
    line = project.place("diagrams/types.md", "```mermaid", occurrence=2)
    assert_problem(project.check(), line, "never closed", "add")


@pytest.mark.parametrize(
    "block",
    [
        "```text\nclass Ghost\n## `gone.py`\n```\n",
        "```text\n> ```\n## `gone.py`\n```\n",
        "> ```text\n> class Ghost\n> ```\n",
        "````text\n```\n## `gone.py`\n````\n",
        "```class Ghost``` is only text.\n",
    ],
    ids=["plain", "quoted-fence-inside", "quoted-block", "longer-fence", "inline-code"],
)
def test_other_code_blocks_are_skipped(project, block):
    """AC-24: the config.py section after the block must still be read."""
    project.replace("diagrams/types.md", CONFIG_SECTION, block + "\n" + CONFIG_SECTION)
    assert_match(project.check())


def test_model_files_in_subfolders(project):
    """AC-24"""
    project.replace("diagrams/types.md", CONFIG_SECTION, "")
    project.write("diagrams/alt/types.md", CONFIG_SECTION)
    assert_match(project.check())


def test_all_problems_are_reported(project):
    """AC-25"""
    project.append("code/config.py", "\n\nclass Extra:\n    pass\n")
    project.replace("diagrams/types.md", "        +slots\n", "        +slots\n        +release()\n")
    project.replace("code/scheduler.py", '    READY = "ready"\n', '    READY = "ready"\n    STOPPING = "stopping"\n')
    result = project.check()
    assert_problem(result, project.place("code/config.py", "class Extra:"), "Extra")
    assert_problem(result, project.place("diagrams/types.md", "+release()"), "release")
    assert_problem(result, str(project.path("code/scheduler.py")), "STOPPING")


def assert_cannot_compare(result: subprocess.CompletedProcess, path: Path) -> None:
    assert (result.returncode, result.stdout) == (2, "")
    assert str(path) in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("folder", ["code", "diagrams"])
def test_missing_folder(project, folder):
    """AC-26"""
    shutil.rmtree(project.path(folder))
    assert_cannot_compare(project.check(), project.path(folder))


@pytest.mark.parametrize("folder", ["code", "diagrams"])
def test_folder_without_usable_files(project, folder):
    """AC-26"""
    shutil.rmtree(project.path(folder))
    project.write(f"{folder}/notes.txt", "")
    assert_cannot_compare(project.check(), project.path(folder))


def test_source_with_a_syntax_error(project):
    """AC-26"""
    project.append("code/config.py", "\ndef broken(:\n")
    assert_cannot_compare(project.check(), project.path("code/config.py"))


def test_unknown_option():
    """AC-26: the exit code table also names a wrong option."""
    result = run("--sources-of-truth", "x")
    assert (result.returncode, result.stdout) == (2, "")
    assert "Traceback" not in result.stderr


def test_source_is_not_executed(project):
    """AC-27"""
    project.write("code/config.py", "raise SystemExit(7)\nimport package_that_does_not_exist\n" + CONFIG)
    assert_match(project.check())


def test_default_folders_belong_to_the_repository_of_the_script(project):
    """Defaults and reported paths are relative to the repository, given paths to the working folder."""
    repository = project.path("repository")
    script = repository / "scripts" / "check_model.py"
    script.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, script)
    shutil.copytree(project.source, repository / "src" / "colab_serve")
    shutil.copytree(project.model, repository / "docs" / "model")
    assert_match(run(script=script, cwd=project.path(".")))
    assert_match(run("--source", "code", "--model", "diagrams", script=script, cwd=project.path(".")))

    project.append("repository/src/colab_serve/config.py", "\n\nclass Extra:\n    pass\n")
    result = run(script=script, cwd=project.path("."))
    assert_only_problem(result, "Extra")
    assert result.stderr.startswith("src/colab_serve/config.py:")
