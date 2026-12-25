"""Model registry, request bodies for llama-server, reasoning effort, and context estimation."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from fastapi import HTTPException

from colab_serve.catalog import (
    QWEN4_NON_THINKING_SAMPLING,
    QWEN4_THINKING_SAMPLING,
    THINKING_ANTI_LOOP_SAMPLING,
)
from colab_serve.config import MAX_REASONING_BUDGET, Settings
from colab_serve.tier_selector import largest_slot_ctx

DEFAULT_EFFORT_LEVELS: tuple[str, ...] = ("off", "low", "high", "xhigh")

# Room kept free for the reply when choosing a GPU, whatever `max_tokens` the client asks for
REPLY_RESERVE_TOKENS = 4096

# Fields of all endpoints that end up in the prompt
PROMPT_FIELDS = ("messages", "prompt", "system", "instructions", "input", "tools", "functions")

# Names that clients use for the thinking budget; the first one that is given counts.
# `thinking.budget_tokens` comes after them.
REASONING_BUDGET_FIELDS = (
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "reasoning_budget",
    "max_thinking_tokens",
)

# Ends the thinking that a budget cuts off. Without such a sentence, answers can get much worse.
REASONING_BUDGET_MESSAGE = "\n\nThinking limit reached. I will now give the final answer.\n"

# Re-exported for convenience and tests
THINKING_SAMPLING_DEFAULTS: dict[str, Any] = dict(QWEN4_THINKING_SAMPLING)
NON_THINKING_SAMPLING_DEFAULTS: dict[str, Any] = dict(QWEN4_NON_THINKING_SAMPLING)


def build_public_models(settings: Settings) -> list[dict[str, Any]]:
    """Build the OpenAI `/v1/models` list dynamically from Settings & ModelProfile."""
    max_ctx = largest_slot_ctx(settings.gpu_tiers)
    owner = settings.hf_repo.split("/")[0] if "/" in settings.hf_repo else "colab-serve"
    profile = settings.model_profile

    base_entry: dict[str, Any] = {
        "id": settings.model_id,
        "object": "model",
        "created": 1764547200,
        "owned_by": owner,
        "context_window": max_ctx,
    }
    if not settings.enable_reasoning_controls:
        return [base_entry]

    efforts = profile.reasoning_efforts or DEFAULT_EFFORT_LEVELS
    base_entry["reasoning_efforts"] = list(efforts)
    entries = [base_entry]
    for effort in efforts:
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


def _normalize_effort_value(raw: Any, allowed: tuple[str, ...] = DEFAULT_EFFORT_LEVELS) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in {"none", "off", "false", "0", "disabled"}:
        return "off" if "off" in allowed else allowed[0]
    if val in {"minimal", "low"}:
        # Any level but "off" asks for thinking, also if the model has no "low".
        return "low" if "low" in allowed else next(e for e in allowed if e != "off")
    if val == "medium":
        if "medium" in allowed:
            return "medium"
        return "high" if "high" in allowed else allowed[-1]
    if val in {"default", "high"}:
        return "high" if "high" in allowed else allowed[-1]
    if val in {"xhigh", "max"}:
        return "xhigh" if "xhigh" in allowed else allowed[-1]
    return None


def resolve_reasoning_effort(payload: dict[str, Any], settings: Settings, *preferred: Any) -> str:
    """Resolve target reasoning effort with explicit caller priority.

    The first of the `preferred` values that names a level comes before everything in `payload`.
    """
    allowed = settings.model_profile.reasoning_efforts or DEFAULT_EFFORT_LEVELS

    for value in (*preferred, payload.get("reasoning_effort")):
        explicit = _normalize_effort_value(value, allowed)
        if explicit is not None:
            return explicit

    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("enable_thinking") is False:
            return "off" if "off" in allowed else allowed[0]
        nested_effort = _normalize_effort_value(ctk.get("reasoning_effort"), allowed)
        if nested_effort is not None:
            return nested_effort

    model_id = str(payload.get("model", "")).strip()
    prefix = f"{settings.model_id}:"
    if model_id.startswith(prefix):
        suffix_effort = _normalize_effort_value(model_id[len(prefix) :], allowed)
        if suffix_effort is not None:
            return suffix_effort

    default = _normalize_effort_value(settings.default_reasoning_effort, allowed)
    return default or allowed[-1]


def _client_reasoning_budget(payload: dict[str, Any]) -> int | None:
    """Return the thinking budget that the client asks for, or None.

    An invalid one is refused here: llama-server would silently ignore a string, and other errors
    would only appear after a GPU was opened.
    """
    given = [(name, payload.get(name)) for name in REASONING_BUDGET_FIELDS]
    thinking = payload.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type", "enabled") == "enabled":
        given.append(("thinking.budget_tokens", thinking.get("budget_tokens")))

    name, budget = next((item for item in given if item[1] is not None), ("", None))
    if budget is None:
        return None
    if type(budget) is not int or not -1 <= budget <= MAX_REASONING_BUDGET:  # a bool is an int
        raise HTTPException(
            status_code=400,
            detail=f"{name} must be an integer from -1 (no limit) to {MAX_REASONING_BUDGET}",
        )
    return budget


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


def estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    """Estimate the length of the prompt, tool definitions included, from its characters."""
    chars = sum(_count_text_chars(payload.get(name)) for name in PROMPT_FIELDS)
    return math.ceil(chars / 3.5) + 256


def estimate_required_context(payload: dict[str, Any]) -> int:
    """Return the smallest per-slot context (in tokens) a GPU needs to serve this request.

    This is the estimated prompt plus room for a reply, enlarged so that both fill at most 90%
    of the slot. `max_tokens` and `max_completion_tokens` are ignored on purpose: many clients
    send a large fixed value, and llama-server accepts any value as long as the prompt fits.
    """
    # ceil(needed / 0.9) in integers: a rounding error here would move the exact slot limits.
    needed = estimate_prompt_tokens(payload) + REPLY_RESERVE_TOKENS
    return (needed * 10 + 8) // 9


def too_long_error(
    payload: dict[str, Any], estimated_ctx: int, settings: Settings
) -> dict[str, Any] | None:
    """Return the error for a request that is certainly too long for every GPU, or else None.

    The estimate can be far too high, so there is a wide margin: up to twice the largest slot,
    llama-server decides. The message contains the words that llama-server uses for the same error.
    """
    slot_ctx = largest_slot_ctx(settings.gpu_tiers)
    if estimated_ctx <= 2 * slot_ctx:
        return None
    tokens = estimate_prompt_tokens(payload)
    return {
        "error": {
            "code": 400,
            "type": "exceed_context_size_error",
            "message": (
                f"request (about {tokens} tokens) exceeds the available context size "
                f"({slot_ctx} tokens) of every GPU that can run this model"
            ),
            "n_prompt_tokens": tokens,
            "n_ctx": slot_ctx,
        }
    }


def _add_controls(
    target: dict[str, Any],
    client: dict[str, Any],
    settings: Settings,
    budget: int | None,
    *preferred_efforts: Any,
) -> str | None:
    """Add the reasoning effort, sampling defaults and thinking budget to `target`.

    `client` holds what the client asks for, and may be `target` itself. Returns the effort.
    """
    profile = settings.model_profile

    resolved_effort: str | None = None
    if settings.enable_reasoning_controls:
        effort = resolve_reasoning_effort(client, settings, *preferred_efforts)
        resolved_effort = effort
        thinking_enabled = effort != "off"

        ctk = client.get("chat_template_kwargs")
        if not isinstance(ctk, dict):
            ctk = {}
        else:
            ctk = dict(ctk)

        ctk["enable_thinking"] = thinking_enabled
        ctk["reasoning_effort"] = effort
        if "preserve_thinking" in target and "preserve_thinking" not in ctk:
            ctk["preserve_thinking"] = bool(target.pop("preserve_thinking"))
        target["chat_template_kwargs"] = ctk
        target["reasoning_effort"] = effort

        # Apply profile-specific recommended sampling defaults only when absent
        if thinking_enabled:
            defaults = dict(profile.sampling_thinking)
            if settings.enable_anti_loop:
                defaults.update(THINKING_ANTI_LOOP_SAMPLING)
        else:
            defaults = dict(profile.sampling_non_thinking)

        for key, default_val in defaults.items():
            if client.get(key) is None:
                target[key] = default_val

    if (
        budget is None
        and resolved_effort not in (None, "off")
        and client.get("grammar") is None  # llama-server fails with a grammar and a budget
        and settings.default_reasoning_budget > 0
    ):
        budget = settings.default_reasoning_budget
    if budget is not None:
        target["reasoning_budget_tokens"] = budget
        if budget > 0:
            message = client.get("reasoning_budget_message")
            target["reasoning_budget_message"] = (
                REASONING_BUDGET_MESSAGE if message is None else message
            )
    return resolved_effort


def normalize_chat_payload(
    payload: dict[str, Any],
    settings: Settings,
    *preferred_efforts: Any,
) -> tuple[dict[str, Any], int, str | None]:
    """Normalize an incoming OpenAI chat completion payload for llama-server.

    Returns the upstream payload, the smallest slot context it needs, and the reasoning effort.
    Raises HTTPException (400) if the thinking budget of the client is invalid.
    """
    upstream = copy.deepcopy(payload)
    estimated_ctx = estimate_required_context(upstream)
    budget = _client_reasoning_budget(upstream)
    effort = _add_controls(upstream, upstream, settings, budget, *preferred_efforts)
    upstream["model"] = settings.upstream_model_alias
    return upstream, estimated_ctx, effort


def normalize_responses_payload(
    payload: dict[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], int, str | None]:
    """Normalize an OpenAI /v1/responses payload; see normalize_chat_payload().

    `reasoning` must not stay: its effort would win over ours in llama-server.
    """
    reasoning = payload.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    rest = {name: value for name, value in payload.items() if name != "reasoning"}
    return normalize_chat_payload(rest, settings, effort)


def normalize_messages_payload(
    payload: dict[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], int, str | None]:
    """Normalize an Anthropic /v1/messages payload; see normalize_chat_payload().

    llama-server knows only a few fields of such a body. It takes all others from `extra_params`,
    which win over the body.
    """
    upstream = copy.deepcopy(payload)
    estimated_ctx = estimate_required_context(upstream)

    def pop_object(name: str) -> dict[str, Any]:
        value = upstream.pop(name, None)
        return value if isinstance(value, dict) else {}

    extra = pop_object("extra_params")
    budget = _client_reasoning_budget(upstream)
    if budget is None:
        budget = _client_reasoning_budget(extra)
    efforts = (
        "off" if pop_object("thinking").get("type") == "disabled" else None,
        pop_object("output_config").get("effort"),
        upstream.pop("reasoning_effort", None),
        extra.pop("reasoning_effort", None),
    )
    if template_kwargs := pop_object("chat_template_kwargs"):
        nested = extra.get("chat_template_kwargs")
        extra["chat_template_kwargs"] = (
            nested | template_kwargs if isinstance(nested, dict) else template_kwargs
        )

    names = ("model", "temperature", "top_p", "top_k", "grammar", "reasoning_budget_message")
    client = extra | {name: upstream[name] for name in names if upstream.get(name) is not None}
    effort = _add_controls(extra, client, settings, budget, *efforts)
    if extra:
        upstream["extra_params"] = extra
    upstream["model"] = settings.upstream_model_alias
    return upstream, estimated_ctx, effort


def normalize_completion_payload(
    payload: dict[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], int]:
    """Normalize legacy /v1/completions payload for llama-server.

    Returns the upstream payload and the smallest slot context it needs.
    """
    upstream = copy.deepcopy(payload)
    estimated_ctx = estimate_required_context(upstream)
    upstream["model"] = settings.upstream_model_alias
    return upstream, estimated_ctx
