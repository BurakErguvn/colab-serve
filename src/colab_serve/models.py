"""OpenAI-compatible model registry, reasoning effort normalization, and context estimation."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from colab_serve.config import ReasoningEffort, Settings

EFFORT_LEVELS: tuple[ReasoningEffort, ...] = ("off", "low", "high", "xhigh")

# Official Qwen4-35B-A3B sampling profiles
THINKING_SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
}

NON_THINKING_SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 1.5,
}


def build_public_models(settings: Settings) -> list[dict[str, Any]]:
    """Build the OpenAI `/v1/models` list dynamically from Settings."""
    max_ctx = max((t.max_ctx_per_slot for t in settings.gpu_tiers.values()), default=262144)
    owner = settings.hf_repo.split("/")[0] if "/" in settings.hf_repo else "colab-serve"

    base_entry: dict[str, Any] = {
        "id": settings.model_id,
        "object": "model",
        "created": 1764547200,
        "owned_by": owner,
        "context_window": max_ctx,
    }
    if not settings.enable_reasoning_controls:
        return [base_entry]

    base_entry["reasoning_efforts"] = list(EFFORT_LEVELS)
    entries = [base_entry]
    for effort in EFFORT_LEVELS:
        entries.append(
            {
                "id": f"{settings.model_id}:{effort}",
                "object": "model",
                "created": 1764547200,
                "owned_by": owner,
                "context_window": max_ctx,
                "default_reasoning_effort": effort,
            }
        )
    return entries


def _is_qwen_model(settings: Settings) -> bool:
    return "qwen" in settings.model_id.lower() or "qwen" in settings.hf_repo.lower()


def _normalize_effort_value(raw: Any) -> ReasoningEffort | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in {"none", "off", "false", "0", "disabled"}:
        return "off"
    if val in {"minimal", "low"}:
        return "low"
    if val in {"medium", "default", "high"}:
        return "high"
    if val in {"xhigh", "max"}:
        return "xhigh"
    return None


def resolve_reasoning_effort(payload: dict[str, Any], settings: Settings) -> ReasoningEffort:
    """Resolve target reasoning effort with explicit caller priority."""
    # 1. Explicit top-level OpenAI reasoning_effort
    explicit = _normalize_effort_value(payload.get("reasoning_effort"))
    if explicit is not None:
        return explicit

    # 2. Explicit nested chat_template_kwargs
    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("enable_thinking") is False:
            return "off"
        nested_effort = _normalize_effort_value(ctk.get("reasoning_effort"))
        if nested_effort is not None:
            return nested_effort

    # 3. Convenience model alias (e.g. <model_id>:xhigh)
    model_id = str(payload.get("model", "")).strip()
    prefix = f"{settings.model_id}:"
    if model_id.startswith(prefix):
        suffix_effort = _normalize_effort_value(model_id[len(prefix) :])
        if suffix_effort is not None:
            return suffix_effort

    # 4. Configured default
    return settings.default_reasoning_effort


def _count_text_chars(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, str):
        return len(obj)
    if isinstance(obj, (int, float, bool)):
        return len(str(obj))
    if isinstance(obj, list):
        return sum(_count_text_chars(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_count_text_chars(k) + _count_text_chars(v) for k, v in obj.items())
    try:
        return len(json.dumps(obj))
    except Exception:
        return 0


def estimate_required_context(payload: dict[str, Any]) -> int:
    """Estimate total context tokens (prompt + tools + output headroom) for routing."""
    chars = 0
    if "messages" in payload:
        chars += _count_text_chars(payload["messages"])
    if "prompt" in payload:
        chars += _count_text_chars(payload["prompt"])
    if "tools" in payload:
        chars += _count_text_chars(payload["tools"])
    if "functions" in payload:
        chars += _count_text_chars(payload["functions"])

    # Conservative ~3.5 chars per token heuristic for code + multilingual text
    estimated_prompt_tokens = math.ceil(chars / 3.5) + 256

    output_tokens = payload.get("max_completion_tokens") or payload.get("max_tokens")
    if isinstance(output_tokens, int) and output_tokens > 0:
        output_headroom = output_tokens
    else:
        output_headroom = 4096

    return estimated_prompt_tokens + output_headroom


def normalize_chat_payload(
    payload: dict[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], int, str | None]:
    """Normalize an incoming OpenAI chat completion payload for llama-server.

    Returns:
        (upstream_payload, estimated_ctx_tokens, resolved_effort_or_none)
    """
    upstream = copy.deepcopy(payload)
    estimated_ctx = estimate_required_context(upstream)

    resolved_effort: str | None = None
    if settings.enable_reasoning_controls:
        effort = resolve_reasoning_effort(upstream, settings)
        resolved_effort = effort
        thinking_enabled = effort != "off"

        ctk = upstream.get("chat_template_kwargs")
        if not isinstance(ctk, dict):
            ctk = {}
        else:
            ctk = dict(ctk)

        ctk["enable_thinking"] = thinking_enabled
        ctk["reasoning_effort"] = effort
        if "preserve_thinking" in upstream and "preserve_thinking" not in ctk:
            ctk["preserve_thinking"] = bool(upstream.pop("preserve_thinking"))
        upstream["chat_template_kwargs"] = ctk
        upstream["reasoning_effort"] = effort

        # Apply Qwen4 recommended sampling defaults only for Qwen models when absent
        if _is_qwen_model(settings):
            defaults = THINKING_SAMPLING_DEFAULTS if thinking_enabled else NON_THINKING_SAMPLING_DEFAULTS
            for key, default_val in defaults.items():
                if key not in upstream or upstream[key] is None:
                    upstream[key] = default_val

    upstream["model"] = settings.upstream_model_alias
    return upstream, estimated_ctx, resolved_effort


def normalize_completion_payload(
    payload: dict[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], int]:
    """Normalize legacy /v1/completions payload for llama-server."""
    upstream = copy.deepcopy(payload)
    estimated_ctx = estimate_required_context(upstream)
    upstream["model"] = settings.upstream_model_alias
    return upstream, estimated_ctx
