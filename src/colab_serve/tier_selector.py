"""Model-aware automatic GPU tier builder and runtime demand selector."""

from __future__ import annotations

import math

from colab_serve.catalog import (
    ORDERED_GPU_SPECS,
    GPUHardwareSpec,
    ModelProfile,
    quant_bytes_per_param,
)
from colab_serve.config import GPUTierConfig

MIN_VIABLE_CTX_TOKENS = 16384
L4_MIN_FREE_VRAM_GB = 6.0
CTX_GRANULARITY = 8192
MAX_TOTAL_CTX_POOL = 524288
MAX_PER_SLOT_CTX = 262144
MEASURED_SLOT_CTX = 65536


def _round_down_ctx(tokens: int) -> int:
    return (tokens // CTX_GRANULARITY) * CTX_GRANULARITY


def _effective_weights_gb(profile: ModelProfile, quant: str) -> float:
    """Scale profile's VRAM weight estimate when a different quant is selected."""
    default_bpp = quant_bytes_per_param(profile.default_quant)
    target_bpp = quant_bytes_per_param(quant)
    if default_bpp <= 0:
        return profile.vram_weights_gb
    return round(profile.vram_weights_gb * (target_bpp / default_bpp), 2)


def _measured_l4_slots(profile: ModelProfile, quant: str) -> int | None:
    """Return the slots that `quant` was measured with on an L4, or None if it was not measured.

    A file that is certainly smaller than all measured ones gets the slots of the smallest.
    """
    measured = profile.measured_l4_slots
    if not measured:
        return None
    for name, slots in measured.items():
        if quant.upper() in {name, name.removeprefix("UD-")}:
            return slots
    smallest = min(measured, key=quant_bytes_per_param)
    if quant_bytes_per_param(quant) < quant_bytes_per_param(smallest):
        return measured[smallest]
    return None


def compute_gpu_tier_config(
    profile: ModelProfile,
    gpu: GPUHardwareSpec,
    quant_override: str | None = None,
    allow_measured_l4: bool = True,
) -> GPUTierConfig | None:
    """Compute a safe, bandwidth- and VRAM-balanced GPUTierConfig for (profile, gpu).

    Returns None if the model cannot physically fit on `gpu` with a viable KV cache.
    """
    if quant_override:
        quant = quant_override
    elif profile.compact_quant and gpu.usable_vram_gb < (profile.vram_weights_gb + 6.0):
        quant = profile.compact_quant
    else:
        quant = profile.default_quant

    weights_gb = _effective_weights_gb(profile, quant)

    # Decide whether an offloadable table (e.g. Qwen4's 20B Engram) stays in VRAM or host RAM
    keep_table_in_vram = (
        profile.offloadable_table_gb > 0
        and gpu.usable_vram_gb >= (weights_gb + profile.offloadable_table_gb + 6.0)
    )
    offload_engram_cpu = (profile.offloadable_table_gb > 0) and (not keep_table_in_vram)
    vram_for_weights = weights_gb + (profile.offloadable_table_gb if keep_table_in_vram else 0.0)

    activation_headroom_gb = 1.4 if gpu.usable_vram_gb <= 24.0 else 2.2
    free_vram_gb = gpu.usable_vram_gb - vram_for_weights - activation_headroom_gb

    def tier(parallel_slots: int, total_ctx: int) -> GPUTierConfig:
        return GPUTierConfig(
            name=gpu.name,
            colab_gpu=gpu.colab_gpu,
            high_mem=gpu.high_mem,
            quant=quant,
            parallel_slots=parallel_slots,
            total_ctx=total_ctx,
            offload_engram_cpu=offload_engram_cpu,
            kv_cache_type="q8_0",
            fallback_tiers=[],
            rank=gpu.rank,
            est_cu_per_hour=gpu.est_cu_per_hour,
        )

    if gpu.name == "L4" and allow_measured_l4:
        measured_slots = _measured_l4_slots(profile, quant)
        if measured_slots is not None:
            return tier(measured_slots, measured_slots * MEASURED_SLOT_CTX)

    # Skip cramped L4 allocations (tight VRAM headroom or forced CPU table offload), so that
    # models which were never measured there start on A100+ with full Q4 quality.
    if gpu.name == "L4" and (free_vram_gb < L4_MIN_FREE_VRAM_GB or offload_engram_cpu):
        return None

    # Check minimum viable 16K context fit
    min_kv_gb = (MIN_VIABLE_CTX_TOKENS * profile.kv_kb_per_token_q8) / (1024.0 * 1024.0)
    if free_vram_gb < min_kv_gb:
        return None

    # Total KV token budget that fits safely in free VRAM
    raw_max_tokens = int((free_vram_gb * 1024.0 * 1024.0) / max(4.0, profile.kv_kb_per_token_q8))
    vram_token_budget = _round_down_ctx(min(raw_max_tokens, MAX_TOTAL_CTX_POOL))
    if vram_token_budget < MIN_VIABLE_CTX_TOKENS:
        return None

    # Bandwidth-aware max efficient concurrency
    bpp = quant_bytes_per_param(quant)
    active_gb = max(1.5, profile.active_params_b * bpp)
    # Large dense models (>40B active) have a lower acceptable tok/s floor so 1-2 agents still run
    min_tok_s_per_agent = 6.0 if profile.active_params_b > 40.0 else 12.0
    bw_slots = int(math.floor((gpu.bandwidth_gbps * 1.35) / (active_gb * min_tok_s_per_agent)))
    bw_slots = max(1, min(bw_slots, gpu.max_slots_cap))

    # VRAM-aware slot cap: each concurrent slot needs a useful coding context window
    target_slot_ctx = 32768 if gpu.name == "T4" else 65536
    vram_slots = max(1, vram_token_budget // target_slot_ctx)

    parallel_slots = max(1, min(bw_slots, vram_slots, gpu.max_slots_cap))

    # The pool is at least what a single request can use: practical ceiling and native context
    if gpu.name == "T4":
        tier_slot_cap = 65536
    elif gpu.name == "L4":
        tier_slot_cap = 131072
    elif gpu.name == "A100":
        tier_slot_cap = 131072
    else:
        tier_slot_cap = MAX_PER_SLOT_CTX

    min_total_ctx = min(tier_slot_cap, profile.max_native_ctx, vram_token_budget)
    min_total_ctx = max(MIN_VIABLE_CTX_TOKENS, _round_down_ctx(min_total_ctx))

    desired_total_ctx = min(
        vram_token_budget,
        parallel_slots * 65536 if parallel_slots >= 2 else min_total_ctx,
        MAX_TOTAL_CTX_POOL,
    )
    total_ctx = max(min_total_ctx, _round_down_ctx(desired_total_ctx))
    total_ctx = min(total_ctx, vram_token_budget, MAX_TOTAL_CTX_POOL)

    return tier(parallel_slots, total_ctx)


def build_tiers_for_profile(
    profile: ModelProfile,
    quant_override: str | None = None,
    allow_measured_l4: bool = True,
) -> dict[str, GPUTierConfig]:
    """Build all physically eligible Colab GPU tiers and safe fallback chains for `profile`.

    `allow_measured_l4=False` is for a setup that differs from the one measured on an L4.
    """
    eligible: list[GPUTierConfig] = []
    for gpu in ORDERED_GPU_SPECS:
        cfg = compute_gpu_tier_config(profile, gpu, quant_override, allow_measured_l4)
        if cfg is not None:
            eligible.append(cfg)

    if not eligible:
        raise ValueError(
            f"Model '{profile.preset_id}' (~{profile.vram_weights_gb} GB @ {quant_override or profile.default_quant}) "
            "exceeds the usable VRAM of all supported single-GPU Colab tiers (max G4 96GB). "
            "Try a smaller quantization (e.g. --quant IQ3_XS or IQ2_M) or a smaller model."
        )

    # Wire fallback_tiers: try cheaper eligible tiers first, then next higher eligible tiers
    # (so temporary 503 capacity shortages on the cheapest tier seamlessly fail over upward)
    result: dict[str, GPUTierConfig] = {}
    for idx, tier in enumerate(eligible):
        cheaper = [t.name for t in reversed(eligible[:idx])]
        higher = [t.name for t in eligible[idx + 1 :]]
        result[tier.name] = tier.model_copy(update={"fallback_tiers": cheaper + higher})
    return result


def largest_slot_ctx(tiers: dict[str, GPUTierConfig]) -> int:
    """Return the longest context that a request can get on any of the tiers."""
    return max(t.max_ctx_per_slot for t in tiers.values())


def select_tier_for_demand(
    tiers: dict[str, GPUTierConfig],
    concurrent_requests: int,
    max_required_ctx: int,
) -> str:
    """Pick the tier to request first: the cheapest one that suffices, but T4 only as a last resort.

    A running GPU is never replaced, and a T4 would make later agents wait for its few slots.
    """
    if not tiers:
        raise ValueError("No eligible GPU tiers configured.")

    ordered = sorted(tiers.values(), key=lambda t: (t.name == "T4", t.rank))
    # A length that no slot can hold must not pull the choice to a more expensive tier.
    required_ctx = min(max_required_ctx, largest_slot_ctx(tiers))
    fitting = [t for t in ordered if t.max_ctx_per_slot >= required_ctx]
    for tier in fitting:
        if tier.parallel_slots >= concurrent_requests:
            return tier.name
    return max(fitting, key=lambda t: t.parallel_slots).name
