"""The built-in models: their files, GPUs, thinking levels and sampling, and the commands for them."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from colab_serve import cli
from colab_serve.catalog import MODEL_PRESETS
from colab_serve.config import Settings
from colab_serve.models import build_public_models, normalize_chat_payload
from colab_serve.remote_bootstrap import render_bootstrap_script, select_gguf_files

# The expected values are written out on purpose: the catalog must not decide what is expected.
QWEN4 = "qwen4-35b-a3b"
NEMOTRON = "nemotron-cascade-3-30b"
MUSE = "muse-glimmer-1.5-30b"
NEMOTRON_REPO = "mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF"
MUSE_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
REPOS = {
    QWEN4: "unsloth/Qwen4-35B-A3B-GGUF",
    "qwen3.6-35b-a3b": "unsloth/Qwen3.6-35B-A3B-GGUF",
    "qwen3-coder-30b": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "glm-4.7-flash": "unsloth/GLM-4.7-Flash-GGUF",
    "gemma-4-26b-a4b": "unsloth/gemma-4-26B-A4B-it-GGUF",
    "gemma-4-31b": "unsloth/gemma-4-31B-it-GGUF",
    "gemma-4-12b": "unsloth/gemma-4-12b-it-GGUF",
    NEMOTRON: NEMOTRON_REPO,
    MUSE: MUSE_REPO,
}
# GPU: (file, slots)
LAYOUTS = {
    NEMOTRON: {"L4": ("IQ4_XS", 4), "A100": ("Q4_K_M", 6), "G4": ("Q4_K_M", 8)},
    MUSE: {"L4": ("INT4-Q4_K", 4), "A100": ("INT4-Q4_K", 6), "G4": ("INT4-Q4_K", 8)},
}


@pytest.fixture(autouse=True)
def _nothing_given(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def plan_rows(out: str) -> dict[str, list[str]]:
    """Return the cells of each GPU in the output of `plan`."""
    table = out.split("FALLBACK\n")[1].split("\n\n")[0]
    return {row.split()[0]: row.split() for row in table.splitlines()}


# --- The catalog and the GPUs --------------------------------------------------------------------


def test_the_presets_are_these_nine():
    assert {name: profile.hf_repo for name, profile in MODEL_PRESETS.items()} == REPOS
    assert Settings().model_id == QWEN4


@pytest.mark.parametrize("preset", [NEMOTRON, MUSE])
def test_layout_of_the_new_models(preset, capsys):
    tiers = Settings(preset=preset).gpu_tiers
    assert {name: (t.quant, t.parallel_slots) for name, t in tiers.items()} == LAYOUTS[preset]
    for tier in tiers.values():
        assert (tier.max_ctx_per_slot, tier.kv_cache_type) == (65_536, "q8_0")
        assert tier.offload_engram_cpu is False

    assert cli.main(["plan", "--preset", preset]) == 0
    out = capsys.readouterr().out
    assert {name: (row[1], int(row[2])) for name, row in plan_rows(out).items()} == LAYOUTS[preset]
    assert {row[4] for row in plan_rows(out).values()} == {"65536"}
    assert "FIRST GPU L4 L4 -" in " ".join(out.split())


@pytest.mark.parametrize(
    ("preset", "quant", "slots"),
    [
        (NEMOTRON, "Q4_K_S", 2),
        (NEMOTRON, "iq4_xs", 4),
        (NEMOTRON, "IQ3_M", 4),
        (NEMOTRON, "Q4_K_M", None),
        (MUSE, "int4-q4_k", 4),
        (MUSE, "Q8_0", None),
    ],
)
def test_the_l4_layout_depends_on_the_file(preset, quant, slots):
    l4 = Settings(preset=preset, default_quant=quant).gpu_tiers.get("L4")
    if slots is None:
        assert l4 is None
    else:
        assert l4 is not None
        assert (l4.parallel_slots, l4.max_ctx_per_slot, l4.kv_cache_type) == (slots, 65_536, "q8_0")


def test_the_l4_measurement_counts_only_for_the_repo_of_the_preset():
    tiers = Settings(preset=NEMOTRON).gpu_tiers
    assert "L4" not in Settings(preset=NEMOTRON, hf_repo="a/b").gpu_tiers
    by_repo = Settings(hf_repo=NEMOTRON_REPO)
    assert (by_repo.gpu_tiers, by_repo.model_id) == (tiers, NEMOTRON)
    # There is no Engram table to move, so this setting makes no difference.
    assert Settings(preset=NEMOTRON, enable_engram_offload=False).gpu_tiers == tiers


def test_the_presets_ask_for_files_that_their_repos_have():
    for preset in ("qwen3-coder-30b", "glm-4.7-flash", "gemma-4-31b", "gemma-4-12b"):
        assert {t.quant for t in Settings(preset=preset).gpu_tiers.values()} == {"Q4_K_M"}, preset
    for preset in ("gemma-4-26b-a4b", "qwen3.6-35b-a3b"):
        assert Settings(preset=preset).gpu_tiers["A100"].quant == "UD-Q4_K_M", preset


# --- Thinking levels and sampling ----------------------------------------------------------------


def sent(settings: Settings, **fields: Any) -> dict[str, Any]:
    """Return what llama-server gets for a chat request with these fields."""
    payload = {"model": settings.model_id, "messages": [{"role": "user", "content": "Hi"}], **fields}
    return normalize_chat_payload(payload, settings)[0]


NO_THINKING: list[dict[str, Any]] = [
    {"reasoning_effort": "off"},
    {"reasoning_effort": "none"},
    {"chat_template_kwargs": {"enable_thinking": False}},
]


@pytest.mark.parametrize(
    ("preset", "fields", "effort"),
    [
        *((NEMOTRON, fields, "off") for fields in NO_THINKING),
        *(
            (NEMOTRON, {"reasoning_effort": level}, "high")
            for level in ("minimal", "low", "medium", "high", "xhigh")
        ),
        (NEMOTRON, {"model": f"{NEMOTRON}:low"}, "high"),
        (NEMOTRON, {"model": f"{NEMOTRON}:off"}, "off"),
        (NEMOTRON, {}, "high"),
        *((MUSE, fields, "low") for fields in NO_THINKING),
        (MUSE, {"model": f"{MUSE}:off"}, "low"),
        *(
            (MUSE, {"reasoning_effort": level}, level)
            for level in ("low", "medium", "high", "xhigh")
        ),
        (MUSE, {}, "high"),
    ],
)
def test_only_levels_of_the_model_are_sent(preset, fields, effort):
    upstream = sent(Settings(preset=preset), **fields)
    assert upstream["reasoning_effort"] == effort
    assert upstream["chat_template_kwargs"] == {
        "enable_thinking": effort != "off",
        "reasoning_effort": effort,
    }


@pytest.mark.parametrize(
    ("preset", "levels"),
    [(NEMOTRON, ["off", "high"]), (MUSE, ["low", "medium", "high", "xhigh"])],
)
def test_model_list_shows_the_levels(preset, levels):
    models = build_public_models(Settings(preset=preset))
    assert [m["id"] for m in models] == [preset, *(f"{preset}:{level}" for level in levels)]
    assert {m["context_window"] for m in models} == {65_536}


NEMOTRON_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0}
MUSE_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0}
PENALTY = {
    "presence_penalty": 0.2,
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 1024,
}


@pytest.mark.parametrize(
    ("settings", "fields", "expected"),
    [
        ({"preset": NEMOTRON}, {"reasoning_effort": "high"}, NEMOTRON_SAMPLING),
        ({"preset": NEMOTRON}, {"reasoning_effort": "off"}, NEMOTRON_SAMPLING),
        ({"preset": MUSE}, {"reasoning_effort": "high"}, MUSE_SAMPLING),
        ({"preset": MUSE}, {"temperature": 0.2}, {**MUSE_SAMPLING, "temperature": 0.2}),
        ({"preset": MUSE, "enable_anti_loop": True}, {}, {**MUSE_SAMPLING, **PENALTY}),
    ],
)
def test_sampling_of_the_new_models(settings, fields, expected):
    upstream = sent(Settings(**settings, default_reasoning_budget=-1), **fields)
    for name in ("model", "messages", "reasoning_effort", "chat_template_kwargs"):
        del upstream[name]
    assert upstream == expected


# --- The files that are downloaded ---------------------------------------------------------------


@pytest.fixture
def vm() -> dict[str, Any]:
    """The names of the VM script, without running its `main()`."""
    names: dict[str, Any] = {"__name__": "vm"}
    exec(render_bootstrap_script(), names)
    return names


MUSE_MODEL = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GEMMA_MODEL = "gemma-4-12b-it-BF16.gguf"


@pytest.mark.parametrize(
    ("files", "quant", "selected"),
    [
        (
            [f"dflash-{MUSE_MODEL}", f"mmproj-{MUSE_MODEL}", MUSE_MODEL],
            "INT4-Q4_K",
            [MUSE_MODEL],
        ),
        ([f"DFlash-{MUSE_MODEL}", MUSE_MODEL], "INT4-Q4_K", [MUSE_MODEL]),
        ([GEMMA_MODEL, f"MTP/mtp-{GEMMA_MODEL}", "mmproj-BF16.gguf"], "BF16", [GEMMA_MODEL]),
        (["mmproj-BF16.gguf"], "BF16", []),
        (["BF16/mmproj-model.gguf", "BF16/model.gguf"], "BF16", ["BF16/model.gguf"]),
        ([f"mtp-variants/{GEMMA_MODEL}"], "BF16", [f"mtp-variants/{GEMMA_MODEL}"]),
    ],
)
def test_only_the_model_is_downloaded(vm, files, quant, selected):
    assert select_gguf_files(files, quant) == selected
    assert vm["select_gguf_files"](files, quant) == selected


def test_repo_without_a_model_file_is_an_error(vm, monkeypatch):
    api = SimpleNamespace(list_repo_files=lambda repo: ["mmproj-BF16.gguf"])
    hub = SimpleNamespace(HfApi=lambda token: api, snapshot_download=None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "")  # the script changes it
    vm.update(QUANT="BF16", HF_REPO="a/b")
    with pytest.raises(RuntimeError, match="No GGUF files matching quant 'BF16' found in a/b"):
        vm["download_model"]()


# --- Commands ------------------------------------------------------------------------------------

UNKNOWN = (
    "Unknown preset 'gpt-oss-20b'. Available presets: gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b, "
    "glm-4.7-flash, muse-glimmer-1.5-30b, nemotron-cascade-3-30b, qwen3-coder-30b, "
    "qwen3.6-35b-a3b, qwen4-35b-a3b. To run another GGUF repo, remove the preset and use "
    "--hf-repo with --model-id."
)


@pytest.mark.parametrize("source", ["flag", "environment", "dotenv"])
def test_removed_preset_is_explained(source, monkeypatch, capsys):
    argv = ["plan"]
    if source == "flag":
        argv += ["--preset", "gpt-oss-20b"]
    elif source == "environment":
        monkeypatch.setenv("COLAB_SERVE_PRESET", "gpt-oss-20b")
    else:
        Path(".env").write_text("COLAB_SERVE_PRESET=gpt-oss-20b\n")
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", f"colab-serve: error: {UNKNOWN}\n")


def test_flag_replaces_a_removed_preset(capsys):
    Path(".env").write_text("COLAB_SERVE_PRESET=gpt-oss-20b\n")
    assert cli.main(["plan", "--preset", "glm-4.7-flash"]) == 0
    assert "unsloth/GLM-4.7-Flash-GGUF" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("repo", "model_id", "gpus"),
    [
        ("Devstral-Small-2-24B-Instruct-2512-GGUF", "devstral-small", ["L4", "A100", "G4"]),
        ("gpt-oss-20b-GGUF", "gpt-oss-20b", ["T4", "L4", "A100", "G4"]),
        ("Devstral-2-123B-Instruct-2512-GGUF", "devstral-2-123b", ["G4"]),
        ("gpt-oss-120b-GGUF", "gpt-oss-120b", ["G4"]),
        ("Llama-4-Scout-17B-16E-Instruct-GGUF", "llama-4-scout", ["G4"]),
    ],
)
def test_removed_models_still_run_from_their_repo(repo, model_id, gpus, capsys):
    assert cli.main(["plan", "--hf-repo", f"unsloth/{repo}", "--model-id", model_id]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"Model:     {model_id} (")
    assert f"unsloth/{repo}\n" in out
    assert list(plan_rows(out)) == gpus


def test_presets_are_aligned(capsys):
    assert cli.main(["presets"]) == 0
    header, _, *rows = capsys.readouterr().out.splitlines()
    assert [row.split()[0] for row in rows] == list(MODEL_PRESETS)
    column = header.index("HF REPO")
    for row in rows:
        assert row[column - 1] == " "
        assert row[column:] == REPOS[row.split()[0]]


@pytest.mark.parametrize("command", [["serve"], ["plan"], ["service", "install"]])
def test_help_does_not_count_the_presets(command, capsys):
    with pytest.raises(SystemExit) as done:
        cli.main([*command, "--help"])
    assert done.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "`colab-serve presets`" in out and "12 presets" not in out
