"""The size of a slot and the tier table of every preset.

A tier's slot is its total context divided by its number of slots, and the
default model additionally has a measured L4 layout.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from colab_serve.config import GPUTierConfig, Settings
from colab_serve.remote_bootstrap import adapt_params_for_vram, render_bootstrap_script
from tests.spec.cancelled_support import Upstream, serving
from tests.spec.gpu_policy_support import CATALOG, K, lease, release, table

QWEN4 = "qwen4-35b-a3b"
VRAM_MIB = {"T4": 15360, "L4": 23034, "A100": 40960, "G4": 97887}


def preset(name, **kw):
    return Settings(_env_file=None, preset=name, **kw)


# --------------------------------------------------------------------------- AC-1

def plain_tier(**kw):
    fields = dict(name="L4", colab_gpu="L4", quant="x", parallel_slots=2, total_ctx=131072)
    fields.update(kw)
    return GPUTierConfig(**fields)


@pytest.mark.parametrize("given", [{}, {"max_ctx_per_slot": 131072}], ids=["absent", "given"])
def test_ac1_slot_is_total_context_divided_by_slots(given):
    """The slot size is derived from total context and slot count; a given value is ignored."""
    assert plain_tier(**given).max_ctx_per_slot == 65536


def test_ac1_slot_size_is_rounded_down():
    """The slot size is the integer division of the total context by the slot count."""
    assert plain_tier(parallel_slots=3, total_ctx=100000).max_ctx_per_slot == 33333


def test_ac1_slot_size_is_a_read_only_property_and_not_a_field():
    """The slot size cannot be stored or assigned separately."""
    assert "max_ctx_per_slot" not in GPUTierConfig.model_fields
    tier = plain_tier()
    with pytest.raises((AttributeError, ValueError)):
        tier.max_ctx_per_slot = 131072


@pytest.mark.parametrize("given", [{}, {"max_ctx_per_slot": 131072}], ids=["absent", "given"])
def test_ac1_environment_tier_table_cannot_set_the_slot_size(monkeypatch, given):
    """A tier table from the environment yields the derived slot size, with or without the key."""
    tiers = {"L4": {"name": "L4", "colab_gpu": "L4", "quant": "x", "parallel_slots": 2,
                    "total_ctx": 131072, **given}}
    monkeypatch.setenv("COLAB_SERVE_GPU_TIERS", json.dumps(tiers))
    settings = Settings(_env_file=None)
    assert list(settings.gpu_tiers) == ["L4"]
    assert settings.gpu_tiers["L4"].max_ctx_per_slot == 65536


# --------------------------------------------------------------------------- AC-2

async def listed_context_windows(app) -> list[int]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await asyncio.wait_for(client.get("/v1/models"), 1)
    assert response.status_code == 200
    entries = response.json()["data"]
    assert entries, "no model is listed"
    return [entry["context_window"] for entry in entries]


@pytest.mark.parametrize("options, window, unavailable, gpu", [
    ({"preset": QWEN4}, 65536, set(), "L4"),
    ({"preset": "nemotron-cascade-3-30b"}, 65536, set(), "L4"),
    # the T4 slot is smaller than the reported one
    ({"gpu_tiers": table(T4=56 * K, L4=64 * K)}, 65536, {"L4"}, "T4"),
    ({"gpu_tiers": table({"G4": 3}, G4=72 * K)}, 73728, set(), "G4"),
], ids=["qwen4", "nemotron", "small-slot-on-t4", "large-slot-on-g4"])
async def test_ac2_model_list_reports_the_largest_slot(options, window, unavailable, gpu):
    """Every listed model reports the largest configured slot, with and without a GPU."""
    async with serving(Upstream(), **options) as (app, m, b):
        closed = await listed_context_windows(app)
        assert set(closed) == {window}
        assert b.calls == []

        b.quota_fail = unavailable
        item = await lease(m)
        assert item.tier_name == gpu
        await release(item)
        assert set(await listed_context_windows(app)) == {window}


# --------------------------------------------------------------------------- AC-3

@pytest.mark.parametrize("name", CATALOG)
def test_ac3_preset_tier_table(name):
    """Each preset has exactly these tiers, slot counts and slot sizes, with q8_0 KV cache."""
    tiers = preset(name).gpu_tiers
    expected = CATALOG[name]
    assert set(tiers) == set(expected)
    for gpu, (slots, per_slot) in expected.items():
        tier = tiers[gpu]
        where = f"{name} {gpu}"
        assert tier.parallel_slots == slots, where
        assert tier.total_ctx == slots * per_slot, where
        assert tier.max_ctx_per_slot == per_slot, where
        assert tier.kv_cache_type == "q8_0", where
        assert tier.offload_engram_cpu == (name == QWEN4 and gpu == "L4"), where


def test_ac3_default_model_quantizations_and_fallback_order():
    """The default model uses a smaller quantization on L4 and falls back cheaper tiers first."""
    tiers = preset(QWEN4).gpu_tiers
    assert {name: tier.quant for name, tier in tiers.items()} == {
        "L4": "UD-IQ4_XS", "A100": "UD-Q4_K_M", "G4": "UD-Q4_K_M"}
    assert {name: list(tier.fallback_tiers) for name, tier in tiers.items()} == {
        "L4": ["A100", "G4"], "A100": ["L4", "G4"], "G4": ["A100", "L4"]}


# --------------------------------------------------------------------------- AC-4

WITH_L4 = {"L4", "A100", "G4"}
NO_L4 = {"A100", "G4"}


@pytest.mark.parametrize("options, expected", [
    ({"default_quant": "UD-IQ4_XS"}, WITH_L4),
    ({"default_quant": "ud-iq4_xs"}, WITH_L4),
    ({"default_quant": "IQ4_XS"}, WITH_L4),
    ({"default_quant": "UD-Q3_K_XL"}, WITH_L4),
    ({"default_quant": "UD-IQ2_M"}, {"T4", *WITH_L4}),
    ({"default_quant": "UD-Q4_K_M"}, NO_L4),
    ({"default_quant": "Q4_0"}, NO_L4),
    ({"default_quant": "UD-Q5_K_XL"}, NO_L4),
    ({"default_quant": "XYZ"}, NO_L4),
    ({"enable_engram_offload": False}, NO_L4),
    ({"default_quant": "UD-IQ4_XS", "enable_engram_offload": False}, NO_L4),
    ({"default_quant": "UD-IQ2_M", "enable_engram_offload": False}, {"T4", *NO_L4}),
], ids=[
    "iq4_xs", "iq4_xs-lowercase", "iq4_xs-short", "q3", "iq2", "q4_k_m", "q4_0", "q5",
    "unknown", "no-engram", "no-engram-iq4_xs", "no-engram-iq2",
])
def test_ac4_quantization_and_engram_decide_the_tiers(options, expected):
    """L4 needs a quantization up to IQ4_XS and the Engram offload; its layout never changes."""
    tiers = preset(QWEN4, **options).gpu_tiers
    assert set(tiers) == expected
    if "L4" in expected:
        l4 = tiers["L4"]
        assert (l4.parallel_slots, l4.total_ctx) == (2, 131072)
        assert l4.kv_cache_type == "q8_0"
        assert l4.offload_engram_cpu is True


def test_ac4_very_small_quantization_keeps_its_t4_tier():
    """Where the model also runs on a T4, that tier stays and is L4's first fallback."""
    tiers = preset(QWEN4, default_quant="UD-IQ2_M").gpu_tiers
    assert (tiers["T4"].parallel_slots, tiers["T4"].total_ctx) == (2, 131072)
    assert list(tiers["L4"].fallback_tiers) == ["T4", "A100", "G4"]


# --------------------------------------------------------------------------- AC-5

def test_ac5_qwen4_from_another_repository_has_no_l4():
    """The L4 exception belongs to the preset, not to any model with Qwen4 in its name."""
    settings = Settings(_env_file=None, hf_repo="bartowski/Qwen4-35B-A3B-GGUF",
                        model_id="my-qwen4", default_quant="UD-IQ4_XS")
    assert sorted(settings.gpu_tiers) == ["A100", "G4"]


# --------------------------------------------------------------------------- AC-6

@pytest.fixture(scope="module")
def vm_adapt():
    """`adapt_params_for_vram` as it exists in the script that runs on the VM."""
    namespace = {"__name__": "vm_script"}
    exec(render_bootstrap_script(), namespace)
    return namespace["adapt_params_for_vram"]


@pytest.fixture(params=["module", "vm-script"])
def adapt(request):
    if request.param == "module":
        return adapt_params_for_vram
    return request.getfixturevalue("vm_adapt")


@pytest.mark.parametrize("name", CATALOG)
def test_ac6_vm_limits_leave_every_tier_unchanged(adapt, name):
    """Neither copy of the VM limits reduces the slots or context of any preset tier."""
    for gpu, (slots, per_slot) in CATALOG[name].items():
        engram = name == QWEN4 and gpu == "L4"
        result = adapt(VRAM_MIB[gpu], slots, slots * per_slot, engram)
        assert tuple(result)[:2] == (slots, slots * per_slot), f"{name} {gpu}"


def test_ac6_default_model_on_l4_keeps_engram_in_ram(adapt):
    """On an L4 the VM keeps two slots, 131072 context and the Engram table in RAM."""
    assert tuple(adapt(VRAM_MIB["L4"], 2, 131072, True)) == (2, 131072, True)
