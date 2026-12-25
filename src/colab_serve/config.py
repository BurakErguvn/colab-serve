"""Configuration models and dynamic GPU tier definitions for colab-serve."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, PrivateAttr
from pydantic_settings import BaseSettings, SettingsConfigDict

from colab_serve.catalog import ModelProfile, resolve_model_profile

ReasoningEffort = Literal["off", "low", "medium", "high", "xhigh"]

# llama-server reads a thinking budget as a 32-bit integer.
MAX_REASONING_BUDGET = 2**31 - 1

# The settings that choose the model and how it is served. The preset supplies those that are given
# neither as a flag, nor in the environment, nor in `.env`.
MODEL_FIELDS = (
    "preset",
    "hf_repo",
    "model_id",
    "upstream_model_alias",
    "default_quant",
    "enable_reasoning_controls",
    "enable_engram_offload",
    "enable_anti_loop",
    "default_reasoning_effort",
    "default_reasoning_budget",
    "gpu_tiers",
    "llama_cpp_version",
)


def clean_project_id(value: str | None) -> str | None:
    """Return a Google Cloud project ID without surrounding spaces, or None if it cannot be one."""
    value = (value or "").strip()
    return value if re.fullmatch(r"[a-z0-9.:-]+", value) else None


def check_llama_cpp_version(value: str | None) -> str | None:
    """Return a llama.cpp release without surrounding spaces, or None if none is given."""
    version = (value or "").strip()
    if version and not re.fullmatch(r"b[0-9]+", version):
        raise ValueError(
            f"COLAB_SERVE_LLAMA_CPP_VERSION={value} is not a llama.cpp release such as b13689. "
            "Leave it unset for the newest release."
        )
    return version or None


def check_default_reasoning_budget(value: int) -> int:
    """Refuse 0: it could be meant as "no limit" or as "no thinking"."""
    if value == 0:
        raise ValueError(
            "COLAB_SERVE_DEFAULT_REASONING_BUDGET has to be -1 (no limit) or at least 1. "
            "To turn thinking off, set COLAB_SERVE_DEFAULT_REASONING_EFFORT=off."
        )
    return value


class GPUTierConfig(BaseModel):
    """Hardware and llama-server serving profile for a Colab GPU tier."""

    name: str
    colab_gpu: str
    high_mem: bool = False
    quant: str
    parallel_slots: int
    total_ctx: int
    offload_engram_cpu: bool = True
    kv_cache_type: str = "q8_0"
    fallback_tiers: list[str] = Field(default_factory=list)
    rank: int = 0
    est_cu_per_hour: float = 0.0

    @property
    def max_ctx_per_slot(self) -> int:
        """Context of one request: llama-server divides the total equally among the slots."""
        return self.total_ctx // self.parallel_slots


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables (COLAB_SERVE_*) or .env."""

    model_config = SettingsConfigDict(
        env_prefix="COLAB_SERVE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = None

    idle_timeout_seconds: float = 600.0
    burst_coalesce_seconds: float = 2.5
    quota_cooldown_seconds: float = 900.0
    allocation_timeout_seconds: float | None = 180.0

    # A streaming client that has received nothing for this long gets an SSE comment, so that no
    # timeout on the way closes the connection. The first one fixes the status at 200, and later
    # errors arrive inside the stream. 0 turns this off.
    sse_keepalive_seconds: float = Field(default=10.0, ge=0, allow_inf_nan=False)

    # Stopping the service. Both waits start at the stop signal and share one deadline, which has
    # to stay 5s below the service manager's stop timeout (45s, see service.py).
    graceful_shutdown_seconds: int = Field(default=30, ge=0)
    shutdown_timeout_seconds: float = Field(default=40.0, gt=0, allow_inf_nan=False)
    shutdown_usage_timeout_seconds: float = Field(default=5.0, ge=0, allow_inf_nan=False)

    # Sessions left behind by a crashed colab-serve. How often to look for them while no GPU is
    # active (0: only when the service starts), and where the records of our sessions are kept.
    orphan_check_seconds: float = Field(default=300.0, ge=0, allow_inf_nan=False)
    state_dir: str = "~/.local/state/colab-serve"

    # Project whose Colab API quota is used; without it no GPU is requested. GOOGLE_CLOUD_PROJECT is
    # not read, so that a project meant for something else is never used unnoticed.
    google_cloud_project: Annotated[str | None, AfterValidator(clean_project_id)] = None

    colab_binary: str = "colab"
    colab_auth: Literal["oauth2", "adc"] = "oauth2"
    colab_config_path: str | None = None
    session_prefix: str = "cserve"
    ssh_identity_path: str = "~/.ssh/id_ed25519"
    remote_port: int = 18080
    local_tunnel_port: int = 18080

    # Preset or custom Hugging Face GGUF settings (default preset: qwen4-35b-a3b)
    preset: str | None = None
    model_id: str = "qwen4-35b-a3b"
    hf_repo: str = "unsloth/Qwen4-35B-A3B-GGUF"
    default_quant: str | None = None
    hf_token: str | None = None
    enable_reasoning_controls: bool = True
    enable_anti_loop: bool = False
    enable_engram_offload: bool = True
    default_reasoning_effort: ReasoningEffort = "high"
    # Tokens after which thinking ends and the answer begins, for requests that set no budget of
    # their own. It stops endless thinking loops. -1: no limit.
    default_reasoning_budget: Annotated[int, AfterValidator(check_default_reasoning_budget)] = (
        Field(default=16384, ge=-1, le=MAX_REASONING_BUDGET)
    )
    default_context_per_agent: int = 65536
    upstream_model_alias: str = "Qwen4-35B-A3B"

    gpu_tiers: dict[str, GPUTierConfig] = Field(default_factory=dict)

    # llama.cpp release that runs on the GPU, for example b13689. None: the newest one.
    llama_cpp_version: Annotated[str | None, AfterValidator(check_llama_cpp_version)] = None

    _model_profile: ModelProfile | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self.recompute_profile_and_tiers(explicit_fields=set(self.model_fields_set))

    def recompute_profile_and_tiers(self, explicit_fields: set[str] | None = None) -> None:
        """Resolve ModelProfile and compute model-aware eligible Colab GPU tiers."""
        from colab_serve.tier_selector import build_tiers_for_profile

        explicit = explicit_fields or set()
        profile = resolve_model_profile(
            preset=self.preset,
            hf_repo=self.hf_repo if ("hf_repo" in explicit or not self.preset) else None,
            model_id=self.model_id if ("model_id" in explicit or not self.preset) else None,
            quant=self.default_quant,
            enable_reasoning=(
                self.enable_reasoning_controls if "enable_reasoning_controls" in explicit else None
            ),
        )
        self._model_profile = profile

        if "hf_repo" not in explicit:
            self.hf_repo = profile.hf_repo
        if "model_id" not in explicit:
            self.model_id = profile.preset_id
        if "upstream_model_alias" not in explicit:
            self.upstream_model_alias = (
                "Qwen4-35B-A3B" if profile.preset_id == "qwen4-35b-a3b" else self.model_id
            )
        if "enable_reasoning_controls" not in explicit or not profile.supports_reasoning:
            self.enable_reasoning_controls = profile.supports_reasoning
        if "default_reasoning_effort" not in explicit and profile.supports_reasoning:
            self.default_reasoning_effort = profile.default_reasoning_effort  # type: ignore[assignment]
        if "enable_engram_offload" not in explicit:
            self.enable_engram_offload = profile.engram_offload_tensor is not None

        if "gpu_tiers" not in explicit or not self.gpu_tiers:
            self.gpu_tiers = build_tiers_for_profile(
                profile,
                quant_override=self.default_quant,
                # Measured with the files of this repo only, and with the table, if any, in host RAM.
                allow_measured_l4=(self.enable_engram_offload or not profile.offloadable_table_gb)
                and self.hf_repo.strip().lower() == profile.hf_repo.lower(),
            )

    @property
    def model_profile(self) -> ModelProfile:
        assert self._model_profile is not None
        return self._model_profile

    @property
    def expanded_ssh_identity(self) -> Path:
        return Path(self.ssh_identity_path).expanduser()

    def effective_quant(self, tier: GPUTierConfig) -> str:
        """Return the quant tag to download for a given tier (honoring global override)."""
        return self.default_quant or tier.quant
