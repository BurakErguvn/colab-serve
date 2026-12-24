"""Tests for curated 2026 model catalog, custom GGUF inference, and model-aware tier selection."""

from __future__ import annotations

import time

import pytest

from colab_serve.catalog import MODEL_PRESETS, resolve_model_profile
from colab_serve.cli import main as cli_main
from colab_serve.config import Settings
from colab_serve.models import build_public_models, normalize_chat_payload
from colab_serve.scheduler import ColabRuntimeManager
from colab_serve.tier_selector import build_tiers_for_profile, select_tier_for_demand
from tests.test_scheduler import FakeRuntimeBackend


def test_all_presets_build_valid_tiers():
    assert len(MODEL_PRESETS) == 9
    for preset_id, profile in MODEL_PRESETS.items():
        tiers = build_tiers_for_profile(profile)
        assert len(tiers) >= 1, f"Preset {preset_id} has no eligible tiers"
        for name, cfg in tiers.items():
            # Fallback tiers must only point to other physically eligible tiers
            for fb in cfg.fallback_tiers:
                assert fb in tiers
                assert fb != name

    # Verify upward fallback on cheapest tier when A100 hits temporary 503 capacity
    qwen_tiers = build_tiers_for_profile(MODEL_PRESETS["qwen4-35b-a3b"])
    assert list(qwen_tiers.keys()) == ["L4", "A100", "G4"]
    assert qwen_tiers["L4"].fallback_tiers == ["A100", "G4"]
    assert qwen_tiers["A100"].fallback_tiers == ["L4", "G4"]
    assert qwen_tiers["G4"].fallback_tiers == ["A100", "L4"]


def test_qwen4_default_tier_progression():
    settings = Settings(preset="qwen4-35b-a3b")
    tiers = settings.gpu_tiers
    assert list(tiers.keys()) == ["L4", "A100", "G4"]
    assert "T4" not in tiers

    assert select_tier_for_demand(tiers, 1, 32768) == "L4"
    assert select_tier_for_demand(tiers, 2, 131072) == "L4"
    assert select_tier_for_demand(tiers, 4, 65536) == "A100"
    assert select_tier_for_demand(tiers, 8, 65536) == "G4"
    assert select_tier_for_demand(tiers, 1, 200_000) == "L4"


def test_borderline_l4_models_route_to_a100_first():
    for preset_id in (
        "qwen3.6-35b-a3b",
        "qwen3-coder-30b",
        "glm-4.7-flash",
        "gemma-4-26b-a4b",
        "gemma-4-31b",
    ):
        tiers = build_tiers_for_profile(MODEL_PRESETS[preset_id])
        assert list(tiers.keys()) == ["A100", "G4"], f"{preset_id} should skip cramped L4"
        assert tiers["A100"].max_ctx_per_slot == 65536


def test_compact_models_use_t4_and_scale_up():
    for model in (
        {"preset": "gemma-4-12b"},
        {"hf_repo": "unsloth/gpt-oss-20b-GGUF", "model_id": "gpt-oss-20b"},
    ):
        settings = Settings(**model)
        tiers = settings.gpu_tiers
        assert list(tiers.keys()) == ["T4", "L4", "A100", "G4"]
        assert select_tier_for_demand(tiers, 1, 32768) == "L4"
        assert select_tier_for_demand(tiers, 4, 65536) in {"L4", "A100"}
        assert select_tier_for_demand(tiers, 8, 65536) == "G4"


def test_large_models_restrict_to_g4_and_skip_coalesce_delay():
    for repo, model_id in (
        ("unsloth/gpt-oss-120b-GGUF", "gpt-oss-120b"),
        ("unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF", "llama-4-scout"),
        ("unsloth/Devstral-2-123B-Instruct-2512-GGUF", "devstral-2-123b"),
    ):
        settings = Settings(hf_repo=repo, model_id=model_id, burst_coalesce_seconds=5.0)
        assert list(settings.gpu_tiers.keys()) == ["G4"]
        assert settings.gpu_tiers["G4"].fallback_tiers == []


async def test_single_tier_model_short_circuits_coalesce_immediately():
    settings = Settings(
        hf_repo="unsloth/gpt-oss-120b-GGUF",
        model_id="gpt-oss-120b",
        burst_coalesce_seconds=5.0,
    )
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(settings, backend)

    t0 = time.monotonic()
    async with await mgr.acquire(estimated_ctx=32768) as lease:
        elapsed = time.monotonic() - t0
        assert lease.tier_name == "G4"
        # Must NOT wait the 5.0s coalesce window since G4 is already the highest eligible tier
        assert elapsed < 1.0
    await mgr.shutdown()


def test_muse_reasoning_efforts_support_medium():
    settings = Settings(preset="muse-glimmer-1.5-30b", enable_anti_loop=True)
    models = build_public_models(settings)
    ids = [m["id"] for m in models]
    assert "muse-glimmer-1.5-30b" in ids
    assert "muse-glimmer-1.5-30b:medium" in ids
    assert "muse-glimmer-1.5-30b:off" not in ids

    upstream, _, effort = normalize_chat_payload(
        {"model": "muse-glimmer-1.5-30b", "reasoning_effort": "medium", "messages": [{"role": "user", "content": "hi"}]},
        settings,
    )
    assert effort == "medium"
    assert upstream["reasoning_effort"] == "medium"
    # Reasoning models receive anti-loop DRY + mild presence_penalty defaults when enabled
    assert upstream["dry_multiplier"] == 0.8
    assert upstream["presence_penalty"] == 0.2

    settings_no_antiloop = Settings(preset="muse-glimmer-1.5-30b", enable_anti_loop=False)
    upstream_plain, _, _ = normalize_chat_payload(
        {"model": "muse-glimmer-1.5-30b", "reasoning_effort": "medium", "messages": [{"role": "user", "content": "hi"}]},
        settings_no_antiloop,
    )
    assert "dry_multiplier" not in upstream_plain
    assert "presence_penalty" not in upstream_plain


def test_custom_unknown_hf_gguf_auto_infers_tiers():
    # 70B dense at Q4 (~40.6 GB) -> G4 only (avoids 40GB A100 OOM)
    llama70 = Settings(
        hf_repo="bartowski/Llama-3.3-70B-Instruct-GGUF",
        model_id="llama-3.3-70b",
        default_quant="Q4_K_M",
    )
    assert list(llama70.gpu_tiers.keys()) == ["G4"]

    # Small 7B model at Q4 (~4.1 GB) -> fits on T4, but L4 is requested first
    tiny7 = Settings(
        hf_repo="someone/TinyCoder-7B-Instruct-GGUF",
        model_id="tinycoder-7b",
        default_quant="Q4_K_M",
    )
    assert "T4" in tiny7.gpu_tiers
    assert select_tier_for_demand(tiny7.gpu_tiers, 1, 32768) == "L4"

    # MoE 30B-A3B custom repo (~17.4 GB) -> skips cramped T4/L4, starts on A100
    moe30 = resolve_model_profile(
        hf_repo="someone/CustomMoE-30B-A3B-GGUF",
        model_id="custom-moe-30b",
        quant="Q4_K_M",
    )
    assert moe30.is_moe is True
    assert moe30.active_params_b == 3.0
    moe_tiers = build_tiers_for_profile(moe30)
    assert list(moe_tiers.keys()) == ["A100", "G4"]


def test_unknown_preset_raises_helpful_error():
    with pytest.raises(ValueError, match="Available presets:"):
        Settings(preset="does-not-exist")


def test_cli_presets_and_plan_commands(capsys):
    assert cli_main(["presets"]) == 0
    out_presets = capsys.readouterr().out
    assert "qwen4-35b-a3b" in out_presets
    assert "nemotron-cascade-3-30b" in out_presets
    assert "muse-glimmer-1.5-30b" in out_presets

    assert cli_main(["plan", "--preset", "gemma-4-12b"]) == 0
    out_plan = capsys.readouterr().out
    assert "T4" in out_plan and "G4" in out_plan
    assert "Automatic Routing Matrix" in out_plan
