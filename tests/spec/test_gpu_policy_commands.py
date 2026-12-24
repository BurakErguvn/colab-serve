"""What `colab-serve presets` and `colab-serve plan` say about the GPU policy."""

from __future__ import annotations

import pytest

import colab_serve.cli as cli

MATRIX_CELLS = {"T4", "L4", "A100", "G4", "-"}


def output(capsys, *argv) -> str:
    capsys.readouterr()
    assert cli.main(list(argv)) == 0
    return capsys.readouterr().out


def words(text) -> list[list[str]]:
    return [line.split() for line in text.splitlines() if line.split()]


def rows(lines, first) -> list[list[str]]:
    return [line for line in lines if line[0] == first]


def matrix_rest(lines, *head) -> list[str]:
    """What follows `head` on the only line that starts with it."""
    found = [line[len(head):] for line in lines if line[:len(head)] == list(head)]
    assert len(found) == 1, f"lines starting with {' '.join(head)}: {found}"
    return found[0]


# --------------------------------------------------------------------------- AC-25

def preset_row(text, name) -> str:
    found = [line for line in text.splitlines() if name in line and "->" in line]
    assert len(found) == 1, f"tier chain rows of {name}: {found}"
    return found[0]


def test_ac25_presets_show_l4_for_the_default_model_only(capsys):
    """The default model's chain starts at L4 and offers 2 to 8 slots."""
    text = output(capsys, "presets")
    qwen4 = preset_row(text, "qwen4-35b-a3b")
    assert "L4 -> A100 -> G4" in qwen4
    assert "2-8" in qwen4
    glm = preset_row(text, "glm-4.7-flash")
    assert "A100 -> G4" in glm
    assert "L4" not in glm


# --------------------------------------------------------------------------- AC-26

def plan(capsys, *options):
    text = output(capsys, "plan", *options)
    assert "Automatic Routing Matrix" in text
    lines = words(text)
    assert matrix_rest(lines, "CONTEXT") == ["32K", "64K", "128K"]
    # one row of GPUs only: nothing depends on the number of agents
    matrix = [line for line in lines if len(line) >= 3 and set(line[-3:]) <= MATRIX_CELLS]
    assert len(matrix) == 1, matrix
    return lines


def test_ac26_plan_of_the_default_model(capsys):
    """The tier rows show real slot sizes and the matrix shows the first GPU per context."""
    lines = plan(capsys)
    l4 = rows(lines, "L4")
    assert len(l4) == 1
    assert l4[0][:5] == ["L4", "UD-IQ4_XS", "2", "131072", "65536"]
    for name, sizes in (("A100", "393216 65536"), ("G4", "524288 65536")):
        found = rows(lines, name)
        assert len(found) == 1, name
        assert f" {sizes} " in f" {' '.join(found[0])} ", name
    assert matrix_rest(lines, "FIRST", "GPU") == ["L4", "L4", "-"]


@pytest.mark.parametrize("options", [["--quant", "UD-Q4_K_M"], ["--no-engram-offload"]],
                         ids=["large-quant", "no-engram-offload"])
def test_ac26_plan_without_an_l4(capsys, options):
    """Settings without an L4 tier have no L4 row and start with an A100."""
    lines = plan(capsys, *options)
    assert rows(lines, "L4") == []
    assert matrix_rest(lines, "FIRST", "GPU") == ["A100", "A100", "-"]


@pytest.mark.parametrize("options, first", [
    (["--preset", "gemma-4-12b"], ["L4", "L4", "-"]),
    (["--hf-repo", "unsloth/gpt-oss-120b-GGUF", "--model-id", "gpt-oss-120b"],
     ["G4", "G4", "-"]),
], ids=["gemma-4-12b", "g4-only-by-repo"])
def test_ac26_plan_of_other_presets(capsys, options, first):
    """The first GPU is L4 where the model runs on one, otherwise its cheapest tier."""
    lines = plan(capsys, *options)
    assert matrix_rest(lines, "FIRST", "GPU") == first
