"""The sampling fields that reach llama-server, compared in full: an extra field is an error too."""

from __future__ import annotations

import os

import pytest

from colab_serve.config import Settings
from colab_serve.models import normalize_chat_payload, normalize_completion_payload

SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
)
# Written out on purpose: the constants of the source code must not decide what is expected.
QWEN = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
QWEN_OFF = {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}
PENALTY = {
    "presence_penalty": 0.2,
    "dry_multiplier": 0.8,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 1024,
}
GLM = {"preset": "glm-4.7-flash"}
CUSTOM = {
    "hf_repo": "bartowski/Llama-3.3-70B-Instruct-GGUF",
    "model_id": "llama-3.3-70b",
    "enable_reasoning_controls": True,
}


@pytest.fixture(autouse=True)
def _nothing_given(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def sent(settings: Settings, effort: str, **fields) -> dict:
    """Return the sampling fields that llama-server gets for a request with these fields."""
    payload = {
        "model": settings.model_id,
        "reasoning_effort": effort,
        "messages": [{"role": "user", "content": "Hi"}],
        **fields,
    }
    upstream = normalize_chat_payload(payload, settings)[0]
    return {name: upstream[name] for name in SAMPLING_FIELDS if name in upstream}


@pytest.mark.parametrize("effort", ["low", "high", "xhigh"])
def test_qwen_thinks_without_a_penalty(effort):
    assert sent(Settings(), effort) == QWEN


@pytest.mark.parametrize(
    "model, effort", [(GLM, "high"), ({"preset": "gemma-4-12b"}, "high"), (CUSTOM, "high")]
)
def test_other_models_get_no_sampling_fields(model, effort):
    assert sent(Settings(**model), effort) == {}


@pytest.mark.parametrize("enabled", [False, True])
def test_setting_changes_nothing_with_thinking_off(enabled):
    assert sent(Settings(enable_anti_loop=enabled), "off") == QWEN_OFF
    assert sent(Settings(**GLM, enable_anti_loop=enabled), "off") == {}


@pytest.mark.parametrize(
    "model, expected",
    [
        ({}, {**QWEN, **PENALTY}),
        (GLM, PENALTY),
        (CUSTOM, PENALTY),
        ({**CUSTOM, "enable_reasoning_controls": False}, {}),
    ],
    ids=["qwen", "glm", "custom", "no-reasoning-controls"],
)
def test_penalty_turned_on(model, expected):
    assert sent(Settings(**model, enable_anti_loop=True), "high") == expected


@pytest.mark.parametrize(
    "enabled, fields, expected",
    [
        (
            False,
            {"dry_multiplier": 0.5, "presence_penalty": 0.3},
            {**QWEN, "dry_multiplier": 0.5, "presence_penalty": 0.3},
        ),
        (False, {"presence_penalty": None}, QWEN),
        (
            True,
            {"dry_multiplier": 0, "presence_penalty": 0},
            {**QWEN, **PENALTY, "dry_multiplier": 0, "presence_penalty": 0},
        ),
        (True, {"dry_multiplier": None, "presence_penalty": None}, {**QWEN, **PENALTY}),
    ],
)
def test_values_of_the_client_are_kept(enabled, fields, expected):
    assert sent(Settings(enable_anti_loop=enabled), "high", **fields) == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_legacy_completions_get_no_sampling_fields(enabled):
    settings = Settings(enable_anti_loop=enabled)
    upstream = normalize_completion_payload({"prompt": "Hi"}, settings)[0]
    assert not set(SAMPLING_FIELDS) & set(upstream)
