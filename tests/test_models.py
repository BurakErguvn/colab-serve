"""Tests for OpenAI model normalization, reasoning effort, sampling defaults, and custom GGUFs."""

from colab_serve.cli import build_parser
from colab_serve.config import Settings
from colab_serve.models import (
    NON_THINKING_SAMPLING_DEFAULTS,
    THINKING_SAMPLING_DEFAULTS,
    build_public_models,
    estimate_required_context,
    normalize_chat_payload,
)


def test_default_effort_and_thinking_sampling():
    settings = Settings(default_reasoning_effort="high")
    payload = {
        "model": settings.model_id,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    upstream, est_ctx, effort = normalize_chat_payload(payload, settings)

    assert effort == "high"
    assert upstream["model"] == settings.upstream_model_alias
    assert upstream["reasoning_effort"] == "high"
    assert upstream["chat_template_kwargs"]["enable_thinking"] is True
    assert upstream["chat_template_kwargs"]["reasoning_effort"] == "high"
    for k, v in THINKING_SAMPLING_DEFAULTS.items():
        assert upstream[k] == v
    assert est_ctx > 4096


def test_none_and_off_effort_switch_sampling_to_non_thinking():
    settings = Settings()
    payload = {
        "model": settings.model_id,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Quick answer"}],
    }
    upstream, _, effort = normalize_chat_payload(payload, settings)

    assert effort == "off"
    assert upstream["reasoning_effort"] == "off"
    assert upstream["chat_template_kwargs"]["enable_thinking"] is False
    for k, v in NON_THINKING_SAMPLING_DEFAULTS.items():
        assert upstream[k] == v


def test_model_alias_sets_effort_unless_explicitly_overridden():
    settings = Settings()

    upstream1, _, effort1 = normalize_chat_payload(
        {"model": "qwen4-35b-a3b:xhigh", "messages": [{"role": "user", "content": "Hard bug"}]},
        settings,
    )
    assert effort1 == "xhigh"
    assert upstream1["chat_template_kwargs"]["enable_thinking"] is True

    upstream2, _, effort2 = normalize_chat_payload(
        {
            "model": "qwen4-35b-a3b:xhigh",
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Override"}],
        },
        settings,
    )
    assert effort2 == "low"
    assert upstream2["reasoning_effort"] == "low"


def test_caller_sampling_overrides_are_preserved():
    settings = Settings(enable_anti_loop=True)
    payload = {
        "model": settings.model_id,
        "reasoning_effort": "high",
        "temperature": 0.2,
        "top_p": 0.5,
        "preserve_thinking": True,
        "messages": [{"role": "user", "content": "Deterministic"}],
    }
    upstream, _, _ = normalize_chat_payload(payload, settings)

    assert upstream["temperature"] == 0.2
    assert upstream["top_p"] == 0.5
    assert upstream["top_k"] == 20
    assert upstream["presence_penalty"] == 0.2
    assert upstream["dry_multiplier"] == 0.8
    assert upstream["dry_base"] == 1.75
    assert upstream["dry_allowed_length"] == 2
    assert upstream["dry_penalty_last_n"] == 1024
    assert upstream["chat_template_kwargs"]["preserve_thinking"] is True
    assert "preserve_thinking" not in upstream


def test_anti_loop_can_be_disabled_or_overridden():
    settings_off = Settings(enable_anti_loop=False)
    upstream_off, _, _ = normalize_chat_payload(
        {"model": settings_off.model_id, "messages": [{"role": "user", "content": "Hi"}]},
        settings_off,
    )
    assert upstream_off["presence_penalty"] == 0.0
    assert "dry_multiplier" not in upstream_off

    settings_on = Settings(enable_anti_loop=True)
    upstream_override, _, _ = normalize_chat_payload(
        {
            "model": settings_on.model_id,
            "presence_penalty": 0.0,
            "dry_multiplier": 0.0,
            "messages": [{"role": "user", "content": "Hi"}],
        },
        settings_on,
    )
    assert upstream_override["presence_penalty"] == 0.0
    assert upstream_override["dry_multiplier"] == 0.0


def test_custom_non_qwen_gguf_without_reasoning_controls():
    settings = Settings(
        model_id="llama-3.3-70b",
        hf_repo="bartowski/Llama-3.3-70B-Instruct-GGUF",
        default_quant="Q4_K_M",
        enable_reasoning_controls=False,
        upstream_model_alias="llama-3.3-70b",
    )
    models = build_public_models(settings)
    assert [m["id"] for m in models] == ["llama-3.3-70b"]
    assert models[0]["owned_by"] == "bartowski"

    upstream, _, effort = normalize_chat_payload(
        {"model": "llama-3.3-70b", "messages": [{"role": "user", "content": "Hi"}]},
        settings,
    )
    assert effort is None
    assert upstream["model"] == "llama-3.3-70b"
    assert "chat_template_kwargs" not in upstream
    assert "reasoning_effort" not in upstream
    assert "presence_penalty" not in upstream

    # Global quant override applies across all eligible GPU tiers (70B @ Q4 -> G4 only)
    assert list(settings.gpu_tiers.keys()) == ["G4"]
    assert settings.effective_quant(settings.gpu_tiers["G4"]) == "Q4_K_M"


def test_cli_parser_supports_custom_gguf_flags():
    parser = build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--hf-repo",
            "bartowski/Llama-3.3-70B-Instruct-GGUF",
            "--model-id",
            "llama-3.3-70b",
            "--quant",
            "Q4_K_M",
            "--no-reasoning",
            "--no-engram-offload",
        ]
    )
    assert args.hf_repo == "bartowski/Llama-3.3-70B-Instruct-GGUF"
    assert args.model_id == "llama-3.3-70b"
    assert args.quant == "Q4_K_M"
    assert args.no_reasoning is True
    assert args.no_engram_offload is True


def test_context_estimation_scales_with_messages_tools_and_max_tokens():
    small = estimate_required_context({"messages": [{"role": "user", "content": "hi"}]})
    large_text = "x" * 350_000
    large = estimate_required_context(
        {
            "messages": [{"role": "user", "content": large_text}],
            "max_completion_tokens": 16384,
        }
    )
    assert small < 10_000
    assert large > 110_000
