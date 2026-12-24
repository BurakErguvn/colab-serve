"""Curated 2026 open-source GGUF model catalog and Colab GPU hardware profiles."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Physical hardware characteristics of a Google Colab GPU tier."""

    name: str
    colab_gpu: str
    usable_vram_gb: float
    host_ram_gb: float
    bandwidth_gbps: float
    high_mem: bool
    est_cu_per_hour: float
    rank: int
    max_slots_cap: int


COLAB_GPU_SPECS: dict[str, GPUHardwareSpec] = {
    "T4": GPUHardwareSpec(
        name="T4",
        colab_gpu="T4",
        usable_vram_gb=14.5,
        host_ram_gb=51.0,
        bandwidth_gbps=320.0,
        high_mem=True,
        est_cu_per_hour=1.3,
        rank=0,
        max_slots_cap=2,
    ),
    "L4": GPUHardwareSpec(
        name="L4",
        colab_gpu="L4",
        usable_vram_gb=22.5,
        host_ram_gb=53.0,
        bandwidth_gbps=300.0,
        high_mem=False,
        est_cu_per_hour=1.8,
        rank=1,
        max_slots_cap=4,
    ),
    "A100": GPUHardwareSpec(
        name="A100",
        colab_gpu="A100",
        # Conservative 40GB planning floor; remote bootstrap upgrades dynamically if 80GB is assigned
        usable_vram_gb=38.0,
        host_ram_gb=167.0,
        bandwidth_gbps=1550.0,
        high_mem=True,
        est_cu_per_hour=7.0,
        rank=2,
        max_slots_cap=6,
    ),
    "G4": GPUHardwareSpec(
        name="G4",
        colab_gpu="G4",
        usable_vram_gb=92.0,
        host_ram_gb=176.0,
        bandwidth_gbps=1800.0,
        # G4 only exists in a single 176GB shape; colab-cli sends shape=hm if --high-mem is passed, which Colab rejects
        high_mem=False,
        est_cu_per_hour=10.0,
        rank=3,
        max_slots_cap=12,
    ),
}

ORDERED_GPU_SPECS: tuple[GPUHardwareSpec, ...] = tuple(
    sorted(COLAB_GPU_SPECS.values(), key=lambda g: g.rank)
)

# Against endless thinking loops. Off by default, because it damages generated code.
THINKING_ANTI_LOOP_SAMPLING: dict[str, Any] = {
    "presence_penalty": 0.2,
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 1024,
}

QWEN4_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
}

QWEN4_NON_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 1.5,
}


@dataclass(frozen=True)
class ModelProfile:
    """Architectural and memory profile used for model-aware automatic GPU tier selection."""

    preset_id: str
    hf_repo: str
    family: str
    description: str
    total_params_b: float
    active_params_b: float
    vram_weights_gb: float
    kv_kb_per_token_q8: float
    max_native_ctx: int
    default_quant: str
    compact_quant: str | None = None
    offloadable_table_gb: float = 0.0
    engram_offload_tensor: str | None = None
    # `compact_quant` was measured on an L4 with 2 slots of 64K and the offloadable table in host
    # RAM, so the general L4 rules, which would skip that GPU, do not apply to it.
    measured_on_l4: bool = False
    supports_reasoning: bool = False
    reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str = "high"
    sampling_thinking: dict[str, Any] = field(default_factory=dict)
    sampling_non_thinking: dict[str, Any] = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return self.active_params_b < self.total_params_b * 0.75


MODEL_PRESETS: dict[str, ModelProfile] = {
    "qwen4-35b-a3b": ModelProfile(
        preset_id="qwen4-35b-a3b",
        hf_repo="unsloth/Qwen4-35B-A3B-GGUF",
        family="qwen4",
        description="Qwen4 35B MoE + 20B Engram (3.8B active, hybrid linear/sparse attention, 1M ctx)",
        total_params_b=35.0,
        active_params_b=3.8,
        vram_weights_gb=18.0,
        offloadable_table_gb=12.0,
        engram_offload_tensor="per_layer_token_embd=CPU",
        measured_on_l4=True,
        kv_kb_per_token_q8=10.0,
        max_native_ctx=1048576,
        default_quant="UD-Q4_K_M",
        compact_quant="UD-IQ4_XS",
        supports_reasoning=True,
        reasoning_efforts=("off", "low", "high", "xhigh"),
        default_reasoning_effort="high",
        sampling_thinking=dict(QWEN4_THINKING_SAMPLING),
        sampling_non_thinking=dict(QWEN4_NON_THINKING_SAMPLING),
    ),
    "qwen3.6-35b-a3b": ModelProfile(
        preset_id="qwen3.6-35b-a3b",
        hf_repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        family="qwen3",
        description="Qwen3.6 35B MoE (3B active, hybrid thinking, multilingual coding)",
        total_params_b=35.0,
        active_params_b=3.0,
        vram_weights_gb=19.0,
        kv_kb_per_token_q8=16.0,
        max_native_ctx=262144,
        default_quant="UD-Q4_K_M",
        compact_quant="UD-IQ4_XS",
        supports_reasoning=True,
        reasoning_efforts=("off", "low", "high"),
        default_reasoning_effort="high",
    ),
    "qwen3-coder-30b": ModelProfile(
        preset_id="qwen3-coder-30b",
        hf_repo="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        family="qwen3",
        description="Qwen3-Coder 30.5B MoE (3.3B active, repo-scale agentic coding)",
        total_params_b=30.5,
        active_params_b=3.3,
        vram_weights_gb=17.5,
        kv_kb_per_token_q8=24.0,
        max_native_ctx=262144,
        default_quant="UD-Q4_K_M",
        supports_reasoning=False,
    ),
    "glm-4.7-flash": ModelProfile(
        preset_id="glm-4.7-flash",
        hf_repo="unsloth/GLM-4.7-Flash-GGUF",
        family="glm",
        description="Z.ai GLM-4.7-Flash 30B MoE (3B active, long-horizon agentic workflows)",
        total_params_b=30.0,
        active_params_b=3.0,
        vram_weights_gb=17.5,
        kv_kb_per_token_q8=16.0,
        max_native_ctx=131072,
        default_quant="UD-Q4_K_M",
        supports_reasoning=True,
        reasoning_efforts=("off", "low", "high"),
        default_reasoning_effort="high",
    ),
    "gemma-4-26b-a4b": ModelProfile(
        preset_id="gemma-4-26b-a4b",
        hf_repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        family="gemma4",
        description="Google Gemma 4 26B MoE (4B active, QAT, fast reasoning & coding)",
        total_params_b=26.0,
        active_params_b=4.0,
        vram_weights_gb=16.0,
        kv_kb_per_token_q8=24.0,
        max_native_ctx=262144,
        default_quant="UD-Q4_K_M",
        supports_reasoning=True,
        reasoning_efforts=("off", "low", "high"),
        default_reasoning_effort="high",
    ),
    "gemma-4-31b": ModelProfile(
        preset_id="gemma-4-31b",
        hf_repo="unsloth/gemma-4-31B-it-GGUF",
        family="gemma4",
        description="Google Gemma 4 31B Dense (high-accuracy reasoning & multimodal coding)",
        total_params_b=31.0,
        active_params_b=31.0,
        vram_weights_gb=18.5,
        kv_kb_per_token_q8=32.0,
        max_native_ctx=262144,
        default_quant="UD-Q4_K_M",
        supports_reasoning=True,
        reasoning_efforts=("off", "low", "high"),
        default_reasoning_effort="high",
    ),
    "gemma-4-12b": ModelProfile(
        preset_id="gemma-4-12b",
        hf_repo="unsloth/gemma-4-12b-it-GGUF",
        family="gemma4",
        description="Google Gemma 4 12B Dense (lightweight, fits on every Colab GPU)",
        total_params_b=12.0,
        active_params_b=12.0,
        vram_weights_gb=7.5,
        kv_kb_per_token_q8=24.0,
        max_native_ctx=131072,
        default_quant="UD-Q4_K_M",
        supports_reasoning=True,
        reasoning_efforts=("off", "low", "high"),
        default_reasoning_effort="high",
    ),
    "devstral-small": ModelProfile(
        preset_id="devstral-small",
        hf_repo="unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
        family="devstral",
        description="Mistral Devstral Small 2 24B Dense (SWE agent & codebase editing)",
        total_params_b=24.0,
        active_params_b=24.0,
        vram_weights_gb=14.5,
        kv_kb_per_token_q8=40.0,
        max_native_ctx=131072,
        default_quant="UD-Q4_K_M",
        supports_reasoning=False,
    ),
    "devstral-2-123b": ModelProfile(
        preset_id="devstral-2-123b",
        hf_repo="unsloth/Devstral-2-123B-Instruct-2512-GGUF",
        family="devstral",
        description="Mistral Devstral 2 123B Dense (frontier SWE agent, G4 96GB tier)",
        total_params_b=123.0,
        active_params_b=123.0,
        vram_weights_gb=71.0,
        kv_kb_per_token_q8=88.0,
        max_native_ctx=262144,
        default_quant="UD-Q4_K_M",
        supports_reasoning=False,
    ),
    "gpt-oss-20b": ModelProfile(
        preset_id="gpt-oss-20b",
        hf_repo="unsloth/gpt-oss-20b-GGUF",
        family="gpt_oss",
        description="OpenAI gpt-oss-20b MoE (3.6B active, MXFP4/Q4, fits on every Colab GPU)",
        total_params_b=21.0,
        active_params_b=3.6,
        vram_weights_gb=12.0,
        kv_kb_per_token_q8=18.0,
        max_native_ctx=131072,
        default_quant="Q4_K_M",
        supports_reasoning=True,
        reasoning_efforts=("low", "medium", "high"),
        default_reasoning_effort="medium",
    ),
    "gpt-oss-120b": ModelProfile(
        preset_id="gpt-oss-120b",
        hf_repo="unsloth/gpt-oss-120b-GGUF",
        family="gpt_oss",
        description="OpenAI gpt-oss-120b MoE (5.1B active, high reasoning, G4 96GB tier)",
        total_params_b=117.0,
        active_params_b=5.1,
        vram_weights_gb=65.0,
        kv_kb_per_token_q8=28.0,
        max_native_ctx=131072,
        default_quant="Q4_K_M",
        supports_reasoning=True,
        reasoning_efforts=("low", "medium", "high"),
        default_reasoning_effort="medium",
    ),
    "llama-4-scout": ModelProfile(
        preset_id="llama-4-scout",
        hf_repo="unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
        family="llama4",
        description="Meta Llama 4 Scout 109B MoE (17B active, long-context, G4 96GB tier)",
        total_params_b=109.0,
        active_params_b=17.0,
        vram_weights_gb=60.0,
        kv_kb_per_token_q8=40.0,
        max_native_ctx=262144,
        default_quant="UD-Q4_K_M",
        supports_reasoning=False,
    ),
}


def quant_bytes_per_param(quant: str | None) -> float:
    """Approximate VRAM bytes per parameter for a GGUF quant tag."""
    if not quant:
        return 0.58
    q = quant.upper()
    if "BF16" in q or "F16" in q:
        return 2.05
    if "Q8" in q or "FP8" in q:
        return 1.08
    if "Q6" in q:
        return 0.84
    if "Q5" in q:
        return 0.72
    if "IQ4_XS" in q or "Q4_0" in q:
        return 0.54
    if "Q4" in q or "IQ4" in q or "MXFP4" in q or "NVFP4" in q:
        return 0.58
    if "Q3" in q or "IQ3" in q:
        return 0.46
    if "Q2" in q or "IQ2" in q:
        return 0.35
    if "Q1" in q or "IQ1" in q or "TQ1" in q:
        return 0.25
    return 0.58


def infer_custom_model_profile(
    hf_repo: str,
    model_id: str,
    quant: str | None = None,
    enable_reasoning: bool = False,
) -> ModelProfile:
    """Infer a realistic ModelProfile from an arbitrary Hugging Face GGUF repo name."""
    probe = f"{model_id} {hf_repo}"

    # Look for MoE active marker like "-A3B" or "-A4B" or "-A22B"
    active_match = re.search(r"[-_ ]a(\d+(?:\.\d+)?)b\b", probe, re.IGNORECASE)
    # Look for total parameter marker like "70B", "32B", "7B", "14B" (excluding the A<N>B token)
    cleaned_for_total = re.sub(r"[-_ ]a\d+(?:\.\d+)?b\b", " ", probe, flags=re.IGNORECASE)
    total_matches = re.findall(r"(?:^|[-_/ ])(\d+(?:\.\d+)?)b\b", cleaned_for_total, re.IGNORECASE)

    # Also handle Llama-4-Scout style "17B-16E" (17B active * ~6.4x experts ≈ 109B)
    expert_match = re.search(r"(\d+(?:\.\d+)?)b[-_ ](\d+)e\b", probe, re.IGNORECASE)

    if expert_match:
        active_b = float(expert_match.group(1))
        experts = int(expert_match.group(2))
        total_b = round(active_b * max(2.0, experts * 0.4), 1)
    else:
        total_b = max((float(m) for m in total_matches), default=32.0)
        active_b = float(active_match.group(1)) if active_match else total_b

    eff_quant = quant or "Q4_K_M"
    bpp = quant_bytes_per_param(eff_quant)
    vram_weights_gb = round(total_b * bpp, 1)

    # Conservative GQA KV cache estimate at q8_0 (~1.0–1.5 KB per billion total params, capped)
    kv_kb = max(12.0, min(96.0, round(total_b * 0.9, 1)))

    efforts: tuple[str, ...] = ("off", "low", "high") if enable_reasoning else ()
    return ModelProfile(
        preset_id=model_id,
        hf_repo=hf_repo,
        family="custom",
        description=f"Custom GGUF ({total_b:g}B total, {active_b:g}B active, ~{vram_weights_gb:g} GB @ {eff_quant})",
        total_params_b=total_b,
        active_params_b=active_b,
        vram_weights_gb=vram_weights_gb,
        kv_kb_per_token_q8=kv_kb,
        max_native_ctx=131072,
        default_quant=eff_quant,
        supports_reasoning=enable_reasoning,
        reasoning_efforts=efforts,
        default_reasoning_effort="high",
    )


def resolve_model_profile(
    *,
    preset: str | None = None,
    hf_repo: str | None = None,
    model_id: str | None = None,
    quant: str | None = None,
    enable_reasoning: bool | None = None,
) -> ModelProfile:
    """Resolve a ModelProfile from an explicit preset, matching repo/id, or custom inference."""
    if preset:
        key = preset.strip().lower()
        if key not in MODEL_PRESETS:
            available = ", ".join(sorted(MODEL_PRESETS))
            raise ValueError(f"Unknown preset '{preset}'. Available presets: {available}")
        return MODEL_PRESETS[key]

    # Match by model_id or hf_repo against known presets
    if model_id and model_id.strip().lower() in MODEL_PRESETS:
        matched = MODEL_PRESETS[model_id.strip().lower()]
        if not hf_repo or hf_repo == matched.hf_repo:
            return matched

    if hf_repo:
        for prof in MODEL_PRESETS.values():
            if prof.hf_repo.lower() == hf_repo.strip().lower():
                return prof

    # Fallback: infer profile for arbitrary custom HF GGUF repo
    resolved_repo = hf_repo or MODEL_PRESETS["qwen4-35b-a3b"].hf_repo
    resolved_id = model_id or resolved_repo.split("/")[-1].lower().removesuffix("-gguf")
    return infer_custom_model_profile(
        hf_repo=resolved_repo,
        model_id=resolved_id,
        quant=quant,
        enable_reasoning=bool(enable_reasoning) if enable_reasoning is not None else False,
    )
