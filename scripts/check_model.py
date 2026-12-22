"""Check that the architecture diagrams still match the code.

Usage: python scripts/check_model.py [--source DIR] [--model DIR]

The source is only parsed, never imported. Exit codes: 0 when the diagrams match,
1 when there are problems, 2 when the comparison could not be made.
"""

import argparse
import ast
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STATE_MODULE = "scheduler.py"
STATE_CLASS = "RuntimeState"

CLASS_MARKER = "<<planned>>"
STATE_MARKER = "«planned»"
START_OR_END = "[*]"

NAME = r"[^\W\d]\w*"
LABEL = r"(?:\s+:\s+\S.*)?"
ARROWS = ("<|--", "--|>", "<|..", "..|>", "*--", "--*", "o--", "--o", "-->", "<--", "..>", "<..", "--", "..")

# A fence may be indented or stand in a quote or list. Groups: what precedes it, the fence, the info string.
FENCE = re.compile(r"((?:[\s>*+-]|\d+[.)])*)(`{3,}|~{3,})([^`]*)")
MERMAID_INFO = re.compile(r"\s*mermaid\b", re.IGNORECASE)
HEADING = re.compile(r" {0,3}##?(?:\s.*)?")
MODULE_HEADING = re.compile(r"## `([^`]+\.py)`\s*")

DIRECTION = re.compile(r"direction\s+(?:TB|BT|LR|RL)")
CLASS = re.compile(rf"class\s+({NAME})(\s+\{{)?")
STEREOTYPE = re.compile(r"<<\w+>>")
MEMBER = re.compile(rf"[+\-#~]?({NAME})(?:\(\))?")
RELATION = re.compile(rf"({NAME})\s+(?:{'|'.join(map(re.escape, ARROWS))})\s+({NAME}){LABEL}")
STATE_NAME = rf"{NAME}|{re.escape(START_OR_END)}"
TRANSITION = re.compile(rf"({STATE_NAME})\s+-->\s+({STATE_NAME}){LABEL}")
NOTE = re.compile(rf"note\s+(?:left|right)\s+of\s+({NAME})\s+:\s+\S.*")
STATE_DECLARATION = re.compile(rf'state\s+"([^"]*)"\s+as\s+({NAME})')


class CannotCompare(Exception):
    """The input is unusable, so nothing can be said about the diagrams."""


@dataclass
class Problem:
    path: Path
    line: int | None
    name: str | None
    text: str


@dataclass
class SourceClass:
    line: int
    members: set[str] = field(default_factory=set)
    assigned: dict[str, int] = field(default_factory=dict)  # name -> line


@dataclass
class Section:
    path: Path
    line: int
    module: str


@dataclass
class Block:
    path: Path
    line: int
    section: Section | None
    lines: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class DrawnClass:
    name: str
    path: Path
    line: int
    section: Section | None
    planned: bool = False
    members: list[tuple[str, int]] = field(default_factory=list)

    @property
    def module(self) -> str | None:
        return self.section.module if self.section else None


@dataclass
class Mention:
    """A class named in a relation, or a state named in a state diagram."""

    name: str
    path: Path
    line: int


@dataclass
class Model:
    sections: list[Section] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    classes: list[DrawnClass] = field(default_factory=list)
    relation_ends: list[Mention] = field(default_factory=list)
    has_state_diagram: bool = False
    transition_ends: list[Mention] = field(default_factory=list)
    noted_states: list[Mention] = field(default_factory=list)
    planned_states: list[Mention] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)


Modules = dict[str, dict[str, SourceClass]]


# Files


def find_files(folder: Path, suffix: str) -> list[Path]:
    if not folder.is_dir():
        raise CannotCompare(f"{display(folder)}: not a folder")
    files = sorted(path for path in folder.rglob(f"*{suffix}") if path.is_file())
    if not files:
        raise CannotCompare(f"{display(folder)}: contains no {suffix} file")
    return files


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise CannotCompare(f"{display(path)}: cannot be read: {error}") from error


def display(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


# Source code


def read_source(folder: Path) -> Modules:
    """Map each module path, relative to the source folder, to the classes it defines."""
    return {
        path.relative_to(folder).as_posix(): read_module(path)
        for path in find_files(folder, ".py")
    }


def read_module(path: Path) -> dict[str, SourceClass]:
    try:
        tree = ast.parse(read_text(path))
    except (SyntaxError, ValueError) as error:
        raise CannotCompare(f"{display(path)}: cannot be parsed: {error}") from error
    classes: dict[str, SourceClass] = {}
    for node in statements_in(tree.body):
        if isinstance(node, ast.ClassDef):
            read_class_body(node, classes.setdefault(node.name, SourceClass(node.lineno)))
    return classes


def statements_in(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the statements of a body, including those inside if, try and with blocks."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With)):
            for part in ("body", "orelse", "finalbody"):
                yield from statements_in(getattr(node, part, []))
            for handler in getattr(node, "handlers", []):
                yield from statements_in(handler.body)


def read_class_body(node: ast.ClassDef, result: SourceClass) -> None:
    for statement in statements_in(node.body):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result.members.add(statement.name)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            names = [
                part.id
                for target in targets
                for part in ast.walk(target)
                if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)
            ]
            result.members.update(names)
            if statement.value is not None:
                result.assigned.update(dict.fromkeys(names, statement.lineno))


# Markdown


def read_model(folder: Path) -> Model:
    model = Model()
    for path in find_files(folder, ".md"):
        read_markdown(path, model)
    for block in model.blocks:
        read_diagram(block, model)
    return model


def read_markdown(path: Path, model: Model) -> None:
    """Collect the module sections and mermaid blocks of one file."""
    section: Section | None = None
    fence = ""  # the fence that opened the current code block; empty outside of code blocks
    fence_line = 0
    is_quoted = False  # whether that fence stands in a quote
    block: Block | None = None  # set while the current code block is a mermaid block

    def report_unclosed() -> None:
        text = "this code block is never closed; add a closing ``` line"
        model.problems.append(Problem(path, fence_line, None, text))

    for number, line in enumerate(read_text(path).split("\n"), 1):
        if block and not line.startswith("```"):
            block.lines.append((number, line))
            continue
        if block and closes(line, fence, is_quoted=False):
            model.blocks.append(block)
            fence, block = "", None
            continue
        if block:  # another code block starts here, so this one was left open
            report_unclosed()
            fence, block = "", None
        elif fence:
            if closes(line, fence, is_quoted):
                fence = ""
            continue

        if match := FENCE.fullmatch(line):
            fence, fence_line, is_quoted = match[2], number, ">" in match[1]
            if line.rstrip() == "```mermaid":
                block = Block(path, number, section)
            elif MERMAID_INFO.match(match[3]):
                text = "this mermaid block would not be checked; start it with ```mermaid at the start of the line"
                model.problems.append(Problem(path, number, None, text))
        elif HEADING.fullmatch(line):
            section = None
            if match := MODULE_HEADING.fullmatch(line):
                section = Section(path, number, match[1])
                model.sections.append(section)

    if fence:
        report_unclosed()


def closes(line: str, fence: str, is_quoted: bool) -> bool:
    text = line.lstrip(" \t>" if is_quoted else " \t").rstrip()
    return len(text) >= len(fence) and set(text) == {fence[0]}


# Diagrams


def read_diagram(block: Block, model: Model) -> None:
    lines = [(number, line.strip()) for number, line in block.lines]
    lines = [(number, line) for number, line in lines if line and not line.startswith("%%")]
    if not lines:
        text = "this mermaid block is empty; add a diagram or remove the block"
        model.problems.append(Problem(block.path, block.line, None, text))
        return

    (number, header), *body = lines
    kind = header.split()[0]
    if kind == "classDiagram":
        read_class_diagram(block, number, body, model)
    elif kind == "stateDiagram-v2":
        read_state_diagram(block, number, body, model)
    elif kind in ("flowchart", "sequenceDiagram"):
        for line_number, line in lines:
            if has_marker(line):
                reject(block, line_number, line, model)
        return
    else:
        text = f"unknown diagram type `{kind}`; use classDiagram, stateDiagram-v2, flowchart or sequenceDiagram"
        model.problems.append(Problem(block.path, number, None, text))
        return
    if header != kind:
        reject(block, number, header, model)


def has_marker(line: str) -> bool:
    return CLASS_MARKER in line or STATE_MARKER in line


def reject(block: Block, number: int, line: str, model: Model) -> None:
    """Report a line that the check does not understand, or a marker that it could not check."""
    if has_marker(line):
        text = (
            f"the planned marker in `{line}` cannot be checked here; use {CLASS_MARKER} only as the first line "
            f'of a class body, and {STATE_MARKER} only in `state "NAME {STATE_MARKER}" as NAME`'
        )
    else:
        text = f"unsupported line `{line}`; remove it or use the syntax of the other diagrams"
    model.problems.append(Problem(block.path, number, None, text))


def read_class_diagram(block: Block, header_line: int, body: list[tuple[int, str]], model: Model) -> None:
    if block.section is None:
        text = "this class diagram belongs to no module; move it under a heading such as ## `scheduler.py`"
        model.problems.append(Problem(block.path, header_line, None, text))

    has_class = False
    open_class: DrawnClass | None = None  # the class whose body is being read
    is_first = False  # whether the next line is the first one of that body
    for number, line in body:
        if open_class:
            if line == "}":
                open_class = None
            elif is_first and STEREOTYPE.fullmatch(line):
                open_class.planned = line == CLASS_MARKER
            elif match := MEMBER.fullmatch(line):
                open_class.members.append((match[1], number))
            else:
                reject(block, number, line, model)
            is_first = False
        elif match := CLASS.fullmatch(line):
            has_class = True
            drawn = DrawnClass(match[1], block.path, number, block.section)
            model.classes.append(drawn)
            if match[2]:
                open_class, is_first = drawn, True
        elif (match := RELATION.fullmatch(line)) and not has_marker(line):
            model.relation_ends += [Mention(name, block.path, number) for name in match.groups()]
        elif not DIRECTION.fullmatch(line):
            reject(block, number, line, model)

    if open_class:
        text = "the class body is never closed; add a line with }"
        model.problems.append(Problem(block.path, open_class.line, open_class.name, text))
    if not has_class:
        text = "this class diagram declares no class; add a `class Name` line or remove the diagram"
        model.problems.append(Problem(block.path, header_line, None, text))


def read_state_diagram(block: Block, header_line: int, body: list[tuple[int, str]], model: Model) -> None:
    model.has_state_diagram = True
    has_transition = False
    for number, line in body:
        if (match := STATE_DECLARATION.fullmatch(line)) and has_marker(line):
            label, name = match.groups()
            model.planned_states.append(Mention(name, block.path, number))
            if label != f"{name} {STATE_MARKER}":
                text = f'wrong declaration of a planned state; write `state "{name} {STATE_MARKER}" as {name}`'
                model.problems.append(Problem(block.path, number, name, text))
        elif has_marker(line):
            reject(block, number, line, model)
        elif match := TRANSITION.fullmatch(line):
            has_transition = True
            model.transition_ends += [
                Mention(name, block.path, number) for name in match.groups() if name != START_OR_END
            ]
        elif match := NOTE.fullmatch(line):
            model.noted_states.append(Mention(match[1], block.path, number))
        elif not DIRECTION.fullmatch(line):
            reject(block, number, line, model)

    if not has_transition:
        text = "this state diagram has no transition; add one such as `A --> B` or remove the diagram"
        model.problems.append(Problem(block.path, header_line, None, text))


# Comparison


def compare(modules: Modules, model: Model, source: Path, model_folder: Path) -> list[Problem]:
    return [
        *compare_sections(modules, model),
        *compare_classes(modules, model, source),
        *compare_relations(model),
        *compare_states(modules, model, source, model_folder),
    ]


def compare_sections(modules: Modules, model: Model) -> Iterator[Problem]:
    for section in model.sections:
        has_planned = any(drawn.planned and drawn.section is section for drawn in model.classes)
        if section.module not in modules and not has_planned:
            text = f"module `{section.module}` is not in the source; correct or remove this section"
            yield Problem(section.path, section.line, None, text)


def compare_classes(modules: Modules, model: Model, source: Path) -> Iterator[Problem]:
    drawn_in = {(drawn.module, drawn.name) for drawn in model.classes}
    seen: set[tuple[str, str]] = set()
    explained: set[str] = set()  # names whose problem already says where the class belongs

    for drawn in model.classes:
        if drawn.module is not None:
            if (drawn.module, drawn.name) in seen:
                text = f"declared more than once for `{drawn.module}`; remove this declaration"
                yield Problem(drawn.path, drawn.line, drawn.name, text)
                continue
            seen.add((drawn.module, drawn.name))

        owners = [module for module, classes in modules.items() if drawn.name in classes]
        belongs = headings([module for module in owners if (module, drawn.name) not in drawn_in] or owners)
        if drawn.planned:
            if owners:
                explained.add(drawn.name)
                text = f"already in the code; remove the {CLASS_MARKER} marker and draw it under {belongs}"
                yield Problem(drawn.path, drawn.line, drawn.name, text)
        elif not owners:
            text = f"no such class in the code; correct or remove it, or mark it {CLASS_MARKER}"
            yield Problem(drawn.path, drawn.line, drawn.name, text)
        elif drawn.module in owners:
            yield from compare_members(modules[drawn.module][drawn.name], drawn)
        elif drawn.module is not None:
            explained.add(drawn.name)
            text = f"not defined in `{drawn.module}`; move it under {belongs}"
            yield Problem(drawn.path, drawn.line, drawn.name, text)

    for module, name, code in public_classes(modules):
        if (module, name) not in drawn_in and name not in explained:
            text = f"missing from the class diagrams; add `class {name}` under {headings([module])}"
            yield Problem(source / module, code.line, name, text)


def public_classes(modules: Modules) -> list[tuple[str, str, SourceClass]]:
    return [
        (module, name, code)
        for module, classes in modules.items()
        for name, code in classes.items()
        if not name.startswith("_")
    ]


def headings(modules: list[str]) -> str:
    return " and ".join(f"the heading ## `{module}`" for module in modules)


def compare_members(code: SourceClass, drawn: DrawnClass) -> Iterator[Problem]:
    for member, line in drawn.members:
        if member not in code.members:
            text = "not defined in the body of this class; correct or remove it"
            yield Problem(drawn.path, line, f"{drawn.name}.{member}", text)


def compare_relations(model: Model) -> Iterator[Problem]:
    declared = {drawn.name for drawn in model.classes if drawn.section}
    for end in first_mentions(model.relation_ends):
        if end.name not in declared:
            text = (
                "used in a relation but declared in no module section; "
                f"add `class {end.name}` to its section or remove the relation"
            )
            yield Problem(end.path, end.line, end.name, text)


def first_mentions(mentions: list[Mention]) -> list[Mention]:
    first: dict[str, Mention] = {}
    for mention in mentions:
        first.setdefault(mention.name, mention)
    return list(first.values())


def runtime_states(modules: Modules) -> dict[str, int]:
    """Map each state to the line that defines it."""
    code = modules.get(STATE_MODULE, {}).get(STATE_CLASS)
    if code is None:
        return {}
    return {name: line for name, line in code.assigned.items() if not name.startswith("_")}


def compare_states(modules: Modules, model: Model, source: Path, model_folder: Path) -> Iterator[Problem]:
    if not model.has_state_diagram:
        yield Problem(model_folder, None, None, "there is no state diagram; add a stateDiagram-v2 block")

    states = runtime_states(modules)
    if not states:
        code = modules.get(STATE_MODULE, {}).get(STATE_CLASS)
        text = "not found, or it has no states; restore it or update scripts/check_model.py"
        yield Problem(source / STATE_MODULE, code.line if code else None, STATE_CLASS, text)
        return

    for state in model.planned_states:
        if state.name in states:
            text = f"already in {STATE_CLASS}; remove the {STATE_MARKER} marker"
            yield Problem(state.path, state.line, state.name, text)

    planned = {state.name for state in model.planned_states}
    for state in first_mentions(model.transition_ends + model.noted_states):
        if state.name not in states and state.name not in planned:
            text = f"not a member of {STATE_CLASS}; correct or remove it, or declare it as planned"
            yield Problem(state.path, state.line, state.name, text)

    connected = {state.name for state in model.transition_ends}
    for name, line in states.items():
        if model.has_state_diagram and name not in connected:
            text = "missing from the state diagram; add a transition that uses it"
            yield Problem(source / STATE_MODULE, line, name, text)


# Command line


def format_problem(problem: Problem) -> str:
    place = display(problem.path)
    if problem.line is not None:
        place += f":{problem.line}"
    return ": ".join(part for part in (place, problem.name, problem.text) if part)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check that the architecture diagrams match the code.")
    parser.add_argument("--source", type=Path, default=ROOT / "src" / "colab_serve", metavar="DIR")
    parser.add_argument("--model", type=Path, default=ROOT / "docs" / "model", metavar="DIR")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    source, model_folder = arguments.source.resolve(), arguments.model.resolve()
    try:
        modules = read_source(source)
        model = read_model(model_folder)
    except CannotCompare as error:
        print(error, file=sys.stderr)
        return 2

    problems = model.problems + compare(modules, model, source, model_folder)
    for problem in problems:
        print(format_problem(problem), file=sys.stderr)
    if problems:
        return 1
    print(
        f"The diagrams match the code: {len(public_classes(modules))} public classes, "
        f"{len(runtime_states(modules))} states."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
