"""The thinking budget of a request: the fields of the client, the default, and the closing sentence.

"AC-n" in a docstring is the acceptance criterion that the test covers.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from colab_serve import cli
from colab_serve.config import Settings
from colab_serve.models import normalize_chat_payload, normalize_completion_payload
from colab_serve.service import systemd_unit_path
from tests.test_environment_settings import (  # noqa: F401  (the first three are fixtures)
    _nothing_given,
    give,
    install,
    serve,
    write_file,
)
from tests.test_sse_keepalive import CHAT_BODY, running

BUDGET, MESSAGE = "reasoning_budget_tokens", "reasoning_budget_message"
# Written out on purpose: the constants of the source code must not decide what is expected.
SENTENCE = "\n\nThinking limit reached. I will now give the final answer.\n"
CODER = {"preset": "qwen3-coder-30b"}  # does not think
GRAMMAR = {"grammar": 'root ::= "a"'}


def sent(fields: dict[str, Any], default: int | None = -1, **settings: Any) -> dict[str, Any]:
    """Return what llama-server gets; a default of None leaves the setting out."""
    if default is not None:
        settings["default_reasoning_budget"] = default
    payload = {
        "reasoning_effort": "high",
        "messages": [{"role": "user", "content": "Hi"}],
        **fields,
    }
    return normalize_chat_payload(payload, Settings(**settings))[0]


# --- The fields of the client ---------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"reasoning_budget_tokens": 500},
        {"thinking_budget_tokens": 500},
        {"reasoning_budget": 500},
        {"max_thinking_tokens": 500},
        {"thinking": {"type": "enabled", "budget_tokens": 500}},
        {"thinking": {"budget_tokens": 500}},
    ],
)
def test_every_field_of_the_client(fields):
    """AC-1"""
    upstream = sent(fields)
    assert upstream[BUDGET] == 500
    assert {name: upstream[name] for name in fields} == fields  # the client's own stay


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"reasoning_budget_tokens": 100, "max_thinking_tokens": 900}, 100),
        ({"reasoning_budget": None, "max_thinking_tokens": 900}, 900),
        ({"reasoning_budget_tokens": None, "max_thinking_tokens": 900}, 900),
        ({"reasoning_budget": 0, "max_thinking_tokens": 900}, 0),
        # Each field before the next one.
        ({"thinking_budget_tokens": 2, "reasoning_budget_tokens": 1}, 1),
        ({"reasoning_budget": 3, "thinking_budget_tokens": 2}, 2),
        ({"max_thinking_tokens": 4, "reasoning_budget": 3}, 3),
        ({"thinking": {"budget_tokens": 5}, "max_thinking_tokens": 4}, 4),
        # Only the field that counts is checked.
        ({"reasoning_budget_tokens": 100, "max_thinking_tokens": "x"}, 100),
    ],
)
def test_first_field_counts(fields, expected):
    """AC-2"""
    assert sent(fields)[BUDGET] == expected


@pytest.mark.parametrize(
    "thinking",
    [
        {"type": "disabled", "budget_tokens": 500},
        "x",
        {"type": "enabled"},
        {"type": "enabled", "budget_tokens": None},
    ],
)
def test_thinking_without_a_budget(thinking):
    """AC-3"""
    assert BUDGET not in sent({"thinking": thinking})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "fields, name",
    [
        *(
            ({"max_thinking_tokens": value}, "max_thinking_tokens")
            for value in ("500", 5.0, True, -2, 2147483648)
        ),
        ({"thinking": {"budget_tokens": "x"}}, "thinking.budget_tokens"),
    ],
)
async def test_invalid_budget_opens_no_gpu(fields, name, stream):
    """AC-4"""
    async with running(warm=False) as env:
        call = env.call(body={**CHAT_BODY, "stream": stream, **fields})
        await call.finish()
        assert call.status == 400
        assert call.headers["content-type"] == "application/json"
        assert name in call.body.decode()
        assert env.backend.n("create") == 0
        assert env.upstream.requests == []


@pytest.mark.parametrize("budget", [-1, 0, 1, 2147483647])
def test_limits_of_a_valid_budget(budget):
    """AC-4"""
    assert sent({"max_thinking_tokens": budget})[BUDGET] == budget


@pytest.mark.parametrize(
    "fields, settings", [({"reasoning_effort": "off"}, {}), ({}, CODER), (GRAMMAR, {})]
)
def test_budget_of_the_client_is_always_sent(fields, settings):
    """AC-5"""
    assert sent({"reasoning_budget": 500, **fields}, **settings)[BUDGET] == 500


# --- The default ----------------------------------------------------------------------------


def test_setting(monkeypatch):
    """AC-6"""
    for value in (2000, 1, -1):
        monkeypatch.setenv("COLAB_SERVE_DEFAULT_REASONING_BUDGET", str(value))
        assert Settings().default_reasoning_budget == value
    for text in ("0", "-2", "many", "2147483648"):
        monkeypatch.setenv("COLAB_SERVE_DEFAULT_REASONING_BUDGET", text)
        with pytest.raises(ValidationError, match="(?i)default_reasoning_budget"):
            Settings()


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, 2000),
        ({"max_thinking_tokens": 300}, 300),
        ({"reasoning_budget": -1}, -1),
        ({"max_tokens": 100}, 2000),
        ({"grammar": None}, 2000),  # AC-8
        ({"reasoning_budget": None}, 2000),
    ],
)
def test_default_unless_the_client_has_a_budget(fields, expected):
    """AC-7"""
    upstream = sent(fields, 2000)
    assert upstream[BUDGET] == expected
    assert upstream.get("max_tokens") == fields.get("max_tokens")


@pytest.mark.parametrize(
    "fields, default, settings",
    [
        ({"reasoning_effort": "off"}, 2000, {}),
        ({}, 2000, {"enable_reasoning_controls": False}),
        ({}, 2000, CODER),
        (GRAMMAR, 2000, {}),
        ({}, -1, {}),
    ],
    ids=["off", "no-controls", "coder", "grammar", "no-default"],
)
def test_requests_without_the_default(fields, default, settings):
    """AC-8"""
    assert not {BUDGET, MESSAGE} & sent(fields, default, **settings).keys()


def test_legacy_completions_get_no_budget():
    """AC-8"""
    settings = Settings(default_reasoning_budget=2000)
    upstream = normalize_completion_payload({"prompt": "Hi"}, settings)[0]
    assert not {BUDGET, MESSAGE} & upstream.keys()


def test_nothing_set():
    """AC-11"""
    upstream = sent({}, None)
    assert (upstream[BUDGET], upstream[MESSAGE]) == (16384, SENTENCE)


# --- The setting and the commands -----------------------------------------------------------


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("value", [2000, -1])
def test_service_gets_the_setting(give, install, platform, value):  # noqa: F811
    """AC-14"""
    for source in ("environment", "dotenv"):
        give(source, {"DEFAULT_REASONING_BUDGET": str(value)})
        assert serve().default_reasoning_budget == value, source
        assert install(platform).settings().default_reasoning_budget == value, source
    give("environment", {})
    assert install(platform).settings().default_reasoning_budget == 16384


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("own", ["3000", "0"])
def test_given_file_wins_over_the_environment(give, install, platform, own):  # noqa: F811
    """AC-14: also over a value of the environment that is wrong."""
    write_file("given.env", {"DEFAULT_REASONING_BUDGET": "2000"})
    give("environment", {"DEFAULT_REASONING_BUDGET": own})
    service = install(platform, "--env-file", "given.env")
    assert service.settings().default_reasoning_budget == 2000


@pytest.mark.parametrize("value", ["0", "-2", "many"])
def test_wrong_setting_does_not_stop_stop(give, capsys, monkeypatch, value):  # noqa: F811
    """AC-14: only the commands that use the setting refuse a wrong value."""

    def answer(url: str, **_: Any) -> httpx.Response:
        return httpx.Response(200, json={}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", answer)  # a real colab-serve may be running here
    monkeypatch.setattr(httpx, "post", answer)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0))

    def assert_refused(*command: str) -> None:
        assert cli.main(command) == 1, command
        assert "default_reasoning_budget" in capsys.readouterr().err.lower(), command
        assert not systemd_unit_path().exists()

    for source in ("environment", "dotenv"):
        give(source, {"DEFAULT_REASONING_BUDGET": value})
        for command in (["stop"], ["status"], ["presets"], ["service", "status"]):
            assert cli.main(command) == 0, (source, command)
            assert capsys.readouterr().err == "", (source, command)
        for command in (["serve"], ["plan"], ["service", "install"]):
            assert_refused(*command)
    give("environment", {})
    write_file("given.env", {"DEFAULT_REASONING_BUDGET": value})
    assert_refused("service", "install", "--env-file", "given.env")


# --- The closing sentence, and other fields -------------------------------------------------


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, SENTENCE),
        ({"reasoning_budget": 500}, SENTENCE),
        ({"reasoning_budget": 500, MESSAGE: "x"}, "x"),
        ({"reasoning_budget": 500, MESSAGE: ""}, ""),
        ({"reasoning_budget": 500, MESSAGE: None}, SENTENCE),
        ({MESSAGE: "x"}, "x"),
    ],
)
def test_closing_sentence(fields, expected):
    """AC-9"""
    assert sent(fields, 2000)[MESSAGE] == expected


@pytest.mark.parametrize("budget", [0, -1])
def test_no_closing_sentence(budget):
    """AC-9"""
    assert MESSAGE not in sent({"reasoning_budget": budget}, 2000)


def test_penalties_of_the_client():
    """AC-10"""
    fields = {
        "dry_multiplier": 0.5,
        "presence_penalty": 0.1,
        "dry_sequence_breakers": ["\n", "{"],
    }
    upstream = sent(fields)
    names = {name for name in upstream if name.startswith("dry_")} | {"presence_penalty"}
    assert {name: upstream[name] for name in names} == fields
