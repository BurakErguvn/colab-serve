"""The endpoints for Claude Code (/v1/messages) and Codex (/v1/responses).

"AC-n" in a docstring is the acceptance criterion that the test covers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import pytest
from fastapi import HTTPException

from colab_serve.colab_driver import ColabDriverError
from colab_serve.config import Settings
from colab_serve.models import (
    estimate_prompt_tokens,
    normalize_messages_payload,
    normalize_responses_payload,
)
from colab_serve.server import _MAX_EVENT_BYTES
from tests.test_cut_streams import END, HEAD, chunk, separately, server_log
from tests.test_sse_keepalive import (  # noqa: F401  (the first one is a fixture)
    _clean_environment,
    CHAT,
    CHAT_BODY,
    SILENCE,
    Call,
    Env,
    leave,
    leaving,
    plain_response,
    running,
    until,
)

BUDGET, MESSAGE = "reasoning_budget_tokens", "reasoning_budget_message"
# Written out on purpose: the constants of the source code must not decide what is expected.
SENTENCE = "\n\nThinking limit reached. I will now give the final answer.\n"
LOST = "502 Upstream stream error: the connection to the model was lost before the answer was complete"
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
CODER = {"preset": "qwen3-coder-30b"}  # does not think
MUSE = {"preset": "muse-glimmer-1.5-30b"}  # always thinks
USER = {"role": "user", "content": "hi"}


def event(name: str) -> bytes:
    return f'event: {name}\ndata: {{"type":"{name}"}}\n\n'.encode()


@dataclass(frozen=True)
class Protocol:
    path: str
    prompt: str  # the field that must be there
    signal: bytes
    first: bytes
    last: bytes

    def __str__(self) -> str:
        return self.path

    @property
    def body(self) -> dict[str, Any]:
        return {self.prompt: [USER], "stream": True}

    def failure(self, message: str, *, lost: bool = False) -> tuple[str, dict[str, Any]]:
        """The event that tells the client about an error."""
        if self is MESSAGES:
            kind = "api_error" if lost else "invalid_request_error"
            return "error", {"type": "error", "error": {"type": kind, "message": message}}
        error = {"code": "server_error" if lost else "invalid_prompt", "message": message}
        response = {"id": "resp_error", "object": "response", "status": "failed", "error": error}
        return "response.failed", {"type": "response.failed", "response": response}


MESSAGES = Protocol(
    "/v1/messages",
    "messages",
    b'event: ping\ndata: {"type": "ping"}\n\n',
    event("message_start"),
    event("message_stop"),
)
RESPONSES = Protocol(
    "/v1/responses",
    "input",
    b'event: keepalive\ndata: {"type": "keepalive"}\n\n',
    event("response.created"),
    event("response.completed"),
)
both = pytest.mark.parametrize("protocol", [MESSAGES, RESPONSES], ids=str)


class RecordingReader:
    """The upstream's side of a connection; keeps the request bodies."""

    def __init__(self, reader: asyncio.StreamReader, bodies: list[Any]) -> None:
        self._reader, self._bodies = reader, bodies

    async def readexactly(self, length: int) -> bytes:
        data = await self._reader.readexactly(length)
        self._bodies.append(json.loads(data))
        return data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reader, name)


@asynccontextmanager
async def serving(steps: Any = (), **settings: Any) -> AsyncIterator[tuple[Env, list[Any]]]:
    """`running` with the defaults of these tests; also gives the bodies the upstream receives."""
    defaults = {"sse_keepalive_seconds": 5, "default_reasoning_budget": -1}
    async with running(steps, **(defaults | settings)) as env:
        bodies: list[Any] = []
        answer = env.upstream.answer
        env.upstream.answer = lambda reader, writer: answer(RecordingReader(reader, bodies), writer)
        yield env, bodies


def request(
    env: Env, path: str, body: Any, headers: dict[str, str] | None = None, query: bytes = b""
) -> Call:
    more = [(name.lower().encode(), value.encode()) for name, value in (headers or {}).items()]

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        headers = scope["headers"] + more
        await env.app(scope | {"query_string": query, "headers": headers}, receive, send)

    return Call(app, path, body)


async def finish(env: Env, call: Call, requests: int = 1) -> bytes:
    await call.finish()
    await env.assert_no_leak()
    assert len(env.upstream.requests) == requests
    return call.body


async def body_of(protocol: Protocol, steps: list[Any], **settings: Any) -> bytes:
    async with serving(steps, **settings) as (env, _):
        call = request(env, protocol.path, protocol.body)
        body = await finish(env, call)
        assert call.status == 200
        return body


def assert_ends_with(body: bytes, before: bytes, failure: tuple[str, dict[str, Any]]) -> None:
    """The body is `before` and one named event, with no other byte."""
    assert body.startswith(before), body
    name, data, *rest = body[len(before) :].split(b"\n")
    assert rest == [b"", b""], body
    assert data.startswith(b"data: "), body
    assert (name.decode(), json.loads(data[len(b"data: ") :])) == (f"event: {failure[0]}", failure[1])


# --- Requests -------------------------------------------------------------------------------


@both
@pytest.mark.parametrize("stream", [True, False])
async def test_request_and_answer(protocol, stream):
    """AC-1"""
    answer = protocol.first + protocol.last if stream else b'{"x":  "\xc4\x9f"}'
    steps = [HEAD, chunk(answer), END] if stream else [plain_response(200, answer)]
    async with serving(steps, api_key="secret") as (env, bodies):
        headers = {"X-Api-Key": "secret", "Anthropic-Beta": "b"}
        call = request(
            env, protocol.path, protocol.body | {"stream": stream}, headers, b"beta=true"
        )
        assert await finish(env, call) == answer
        assert call.status == 200
        head = env.upstream.requests[0].lower()
        assert head.startswith(f"post {protocol.path} http/1.1\r\n")
        for word in ("x-api-key", "authorization", "anthropic", "secret"):
            assert word not in head
        assert bodies[0]["stream"] is stream
        assert bodies[0][protocol.prompt] == [USER]


@both
async def test_upstream_error_is_passed_on(protocol):
    """AC-1"""
    body = b'{"error":{"code":400,"message":"m","type":"x"}}'
    async with serving([plain_response(400, body)]) as (env, _):
        call = request(env, protocol.path, protocol.body)
        assert await finish(env, call) == body
        assert call.status == 400


@pytest.mark.parametrize(
    "protocol, body, field",
    [
        (MESSAGES, {"input": [USER]}, "messages"),
        (RESPONSES, {"messages": [USER]}, "input"),
        (MESSAGES, [], "messages"),
        (RESPONSES, [], "input"),
        (RESPONSES, RESPONSES.body | {"previous_response_id": "r1"}, "previous_response_id"),
        (RESPONSES, RESPONSES.body | {"previous_response_id": ""}, "previous_response_id"),
        (MESSAGES, MESSAGES.body | {"thinking": {"budget_tokens": "x"}}, "thinking.budget_tokens"),
        (MESSAGES, MESSAGES.body | {"extra_params": {"reasoning_budget": "x"}}, "reasoning_budget"),
        (RESPONSES, RESPONSES.body | {"max_thinking_tokens": "x"}, "max_thinking_tokens"),
    ],
)
async def test_invalid_request_opens_no_gpu(protocol, body, field):
    """AC-2, AC-10"""
    async with serving(warm=False) as (env, _):
        call = request(env, protocol.path, body)
        await finish(env, call, requests=0)
        assert call.status == 400
        assert field in json.loads(call.body)["detail"]
        assert env.backend.n("create") == 0


async def test_null_previous_response():
    """AC-2"""
    async with serving([HEAD, chunk(RESPONSES.last), END]) as (env, _):
        call = request(env, "/v1/responses", RESPONSES.body | {"previous_response_id": None})
        assert await finish(env, call) == RESPONSES.last
        assert call.status == 200


@pytest.mark.parametrize("path, body", [("/v1/messages", MESSAGES.body), (CHAT, CHAT_BODY)])
@pytest.mark.parametrize(
    "headers, status",
    [
        ({"x-api-key": "k"}, 200),
        ({"authorization": "Bearer k"}, 200),
        ({"authorization": "Bearer no", "x-api-key": "k"}, 200),
        ({"authorization": "Bearer k", "x-api-key": "no"}, 200),
        ({"x-api-key": "no"}, 401),
        ({"authorization": "Bearer no"}, 401),
        ({"authorization": "k"}, 401),
        ({}, 401),
    ],
)
async def test_api_key(path, body, headers, status):
    """AC-3"""
    async with serving([HEAD, chunk(b"data: x\n\n"), END], api_key="k") as (env, _):
        call = request(env, path, body, headers)
        await finish(env, call, requests=int(status == 200))
        assert call.status == status


async def test_every_protected_endpoint_takes_both_keys():
    """AC-3"""
    async with serving(api_key="k") as (env, _):
        for headers, status in (({"x-api-key": "k"}, 200), ({"x-api-key": "no"}, 401)):
            call = request(env, "/admin/prewarm", {}, headers)
            await call.finish()
            assert call.status == status


def test_estimate_counts_the_fields_of_both_protocols():
    """AC-4"""
    assert estimate_prompt_tokens({"system": "x" * 3500, "messages": []}) == 1256
    assert estimate_prompt_tokens({"instructions": "x" * 3500, "input": "y" * 3500}) == 2256


@pytest.mark.parametrize(
    "protocol, field", [(MESSAGES, "system"), (RESPONSES, "instructions"), (RESPONSES, "input")]
)
async def test_too_long_prompt_opens_no_gpu(protocol, field):
    """AC-4"""
    async with serving(warm=False) as (env, _):
        call = request(env, protocol.path, protocol.body | {field: "x" * 2_000_000})
        await finish(env, call, requests=0)
        assert call.status == 400
        assert json.loads(call.body)["error"]["type"] == "exceed_context_size_error"
        assert env.backend.n("create") == 0


@pytest.mark.parametrize("path", ["/v1/messages/count_tokens", "/v1/responses/input_tokens"])
async def test_nothing_counts_tokens(path):
    """AC-20"""
    async with serving(warm=False) as (env, _):
        call = request(env, path, MESSAGES.body | RESPONSES.body)
        await finish(env, call, requests=0)
        assert call.status == 404
        assert env.backend.n("create") == 0


# --- Bodies ---------------------------------------------------------------------------------

CLAUDE_CODE = {
    "model": "claude-x",
    "max_tokens": 32000,
    "stream": True,
    "system": "S",
    "messages": [USER],
    "metadata": {"user_id": "u"},
    "thinking": {"type": "adaptive"},
    "output_config": {"effort": "max"},
}
CODEX = {
    "model": "m",
    "input": [USER],
    "instructions": "I",
    "reasoning": {"effort": "medium", "summary": "auto"},
    "max_output_tokens": 50,
    "store": False,
}


def level(effort: str) -> dict[str, Any]:
    kwargs = {"enable_thinking": effort != "off", "reasoning_effort": effort}
    return {"chat_template_kwargs": kwargs, "reasoning_effort": effort}


def without(body: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: value for name, value in body.items() if name not in names}


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **({"default_reasoning_budget": -1} | values))


def messages(fields: dict[str, Any], **values: Any) -> dict[str, Any]:
    return normalize_messages_payload({"messages": [USER], **fields}, settings(**values))[0]


def extra(fields: dict[str, Any], **values: Any) -> dict[str, Any]:
    return messages(fields, **values)["extra_params"]


def responses(fields: dict[str, Any], **values: Any) -> dict[str, Any]:
    return normalize_responses_payload({"input": [USER], **fields}, settings(**values))[0]


async def test_whole_messages_body():
    """AC-5"""
    async with serving([HEAD, chunk(MESSAGES.last), END]) as (env, bodies):
        await finish(env, request(env, "/v1/messages", CLAUDE_CODE))
        assert bodies == [
            without(CLAUDE_CODE, "thinking", "output_config")
            | {
                "model": env.app.state.settings.upstream_model_alias,
                "extra_params": level("xhigh") | SAMPLING,
            }
        ]


async def test_whole_responses_body():
    """AC-8"""
    async with serving([plain_response(200, b"{}")]) as (env, bodies):
        await finish(env, request(env, "/v1/responses", CODEX))
        assert bodies == [
            without(CODEX, "reasoning")
            | {"model": env.app.state.settings.upstream_model_alias}
            | level("high")
            | SAMPLING
        ]


@pytest.mark.parametrize(
    "fields, effort, values",
    [
        ({"thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}, "off", {}),
        ({"thinking": {"type": "disabled"}, "output_config": {"effort": "high"}}, "low", MUSE),
        ({}, "high", {}),
        ({"thinking": {"type": "adaptive"}}, "high", {}),
        ({"output_config": {"effort": "ultra"}}, "high", {}),
        ({"output_config": {"effort": ["max"]}}, "high", {}),
        ({"output_config": None, "thinking": "x"}, "high", {}),
        ({"output_config": {"effort": "medium"}}, "high", {}),
        ({"model": "qwen4-35b-a3b:low"}, "low", {}),
        ({"model": "qwen4-35b-a3b:low", "output_config": {"effort": "ultra"}}, "low", {}),
        ({"model": "qwen4-35b-a3b:low", "output_config": {"effort": "max"}}, "xhigh", {}),
        ({"output_config": {"effort": "low"}, "reasoning_effort": "max"}, "low", {}),
        ({"reasoning_effort": "low"}, "low", {}),
        ({"chat_template_kwargs": {"enable_thinking": False}}, "off", {}),
        ({"extra_params": {"chat_template_kwargs": {"enable_thinking": False}}}, "off", {}),
    ],
)
def test_effort_of_messages(fields, effort, values):
    """AC-6"""
    body = messages(fields, **values)
    assert body["extra_params"] | level(effort) == body["extra_params"]
    controls = {"thinking", "output_config", "chat_template_kwargs", "reasoning_effort"}
    assert not controls & body.keys()


@pytest.mark.parametrize(
    "fields, effort",
    [
        ({"reasoning": {"effort": "none"}}, "off"),
        ({"reasoning": {"effort": "low"}, "reasoning_effort": "high"}, "low"),
        ({"reasoning": {"effort": "ultra"}, "reasoning_effort": "low"}, "low"),
        ({"reasoning": None, "model": "qwen4-35b-a3b:low"}, "low"),
        ({"reasoning": "x"}, "high"),
    ],
)
def test_effort_of_responses(fields, effort):
    """AC-8"""
    body = responses(fields)
    assert body | level(effort) == body
    assert "reasoning" not in body


def test_sampling_of_the_client():
    """AC-7"""
    given = {"top_k": 5, "min_p": 0.1, "reasoning_effort": "max"}
    body = messages({"temperature": 0.2, "extra_params": given})
    assert body["temperature"] == 0.2
    assert body["extra_params"] == level("xhigh") | {
        "top_k": 5,
        "min_p": 0.1,
        "top_p": 0.95,
        "presence_penalty": 0.0,
    }
    assert given == {"top_k": 5, "min_p": 0.1, "reasoning_effort": "max"}  # left alone


def test_sampling_that_llama_server_ignores():
    """AC-7: only three names count outside of `extra_params`, and null is no value."""
    body = messages({"presence_penalty": 0.5, "top_p": None, "top_k": 0})
    assert body["presence_penalty"] == 0.5
    assert body["extra_params"] == level("high") | without(SAMPLING, "top_k")


def test_template_arguments_of_the_client():
    """AC-7"""
    fields = {
        "chat_template_kwargs": {"a": 1, "b": 1},
        "extra_params": {"chat_template_kwargs": {"b": 2, "c": 2}},
    }
    expected = {"a": 1, "b": 1, "c": 2}
    assert extra(fields)["chat_template_kwargs"] == expected | level("high")["chat_template_kwargs"]
    assert extra(fields, **CODER) == {"chat_template_kwargs": expected}


def test_model_that_does_not_think():
    """AC-9"""
    body = messages(CLAUDE_CODE, **CODER)
    alias = settings(**CODER).upstream_model_alias
    assert body == without(CLAUDE_CODE, "thinking", "output_config") | {"model": alias}
    assert responses(CODEX, **CODER) == without(CODEX, "reasoning") | {"model": alias}


GRAMMAR = {"grammar": 'root ::= "a"'}


@pytest.mark.parametrize(
    "fields, default, budget, message",
    [
        ({"thinking": {"type": "enabled", "budget_tokens": 2000}}, -1, 2000, SENTENCE),
        ({"extra_params": {"reasoning_budget": 300}}, -1, 300, SENTENCE),
        ({}, 1000, 1000, SENTENCE),
        ({"extra_params": GRAMMAR}, 1000, None, None),
        (GRAMMAR, 1000, None, None),
        ({"thinking": {"type": "disabled"}}, 1000, None, None),
        # What the body says comes before `extra_params`, whatever the names are.
        (
            {"max_thinking_tokens": 5, "extra_params": {"reasoning_budget_tokens": 6}},
            1000,
            5,
            SENTENCE,
        ),
        ({"reasoning_budget": 0}, 1000, 0, None),
        ({"reasoning_budget": -1}, 1000, -1, None),
        # llama-server would not see the sentence outside of `extra_params`.
        ({MESSAGE: "x"}, 1000, 1000, "x"),
        ({MESSAGE: ""}, 1000, 1000, ""),
        ({"extra_params": {MESSAGE: "x"}}, 1000, 1000, "x"),
    ],
)
def test_budget_of_messages(fields, default, budget, message):
    """AC-10"""
    params = extra(fields, default_reasoning_budget=default)
    assert (params.get(BUDGET), params.get(MESSAGE)) == (budget, message)
    assert BUDGET not in messages(fields, default_reasoning_budget=default)


def test_budget_of_a_model_that_does_not_think():
    """AC-10"""
    fields = {"thinking": {"type": "enabled", "budget_tokens": 2000}}
    expected = {BUDGET: 2000, MESSAGE: SENTENCE}
    assert extra(fields, default_reasoning_budget=1000, **CODER) == expected


def test_budget_of_responses():
    """AC-10"""
    body = responses({"max_thinking_tokens": 400}, default_reasoning_budget=1000)
    assert (body[BUDGET], body[MESSAGE]) == (400, SENTENCE)
    body = responses({}, default_reasoning_budget=1000)
    assert (body[BUDGET], body[MESSAGE]) == (1000, SENTENCE)
    assert BUDGET not in responses({"reasoning": {"effort": "none"}}, default_reasoning_budget=1000)
    with pytest.raises(HTTPException, match="max_thinking_tokens"):
        responses({"max_thinking_tokens": "x"})


# --- Keepalives -----------------------------------------------------------------------------


@both
async def test_keepalives(protocol):
    """AC-11"""
    answer, last = asyncio.Event(), asyncio.Event()
    steps = [answer, HEAD, chunk(protocol.first), last, chunk(protocol.last), END]
    async with serving(steps, sse_keepalive_seconds=0.1) as (env, _):
        call = request(env, protocol.path, protocol.body)
        await until(lambda: protocol.signal in call.body)
        answer.set()
        await until(lambda: call.body.endswith(protocol.first + protocol.signal))
        last.set()
        body = await finish(env, call)
        assert call.status == 200
        assert call.headers["content-type"].split(";")[0] == "text/event-stream"
        assert body.startswith(protocol.signal)
        assert body.replace(protocol.signal, b"") == protocol.first + protocol.last


@both
async def test_no_keepalive_inside_an_event(protocol):
    """AC-12"""
    parts = [chunk(protocol.first[:10]), 0.35, chunk(protocol.first[10:]), chunk(protocol.last)]
    body = await body_of(protocol, [HEAD, *parts, END], sse_keepalive_seconds=0.1)
    assert protocol.first in body
    assert body.replace(protocol.signal, b"") == protocol.first + protocol.last


@both
async def test_zero_turns_keepalives_off(protocol):
    """AC-12"""
    steps = [HEAD, chunk(protocol.first), 0.2, chunk(protocol.last), END]
    async with serving(steps, warm=False, sse_keepalive_seconds=0) as (env, _):
        call = request(env, protocol.path, protocol.body)
        env.start_gpu(after=0.3)
        assert await finish(env, call) == protocol.first + protocol.last


# --- Errors inside a stream -----------------------------------------------------------------


@both
async def test_late_start_failure(protocol, caplog):
    """AC-13"""
    async with serving(warm=False, sse_keepalive_seconds=0.1) as (env, _):
        env.backend.fail["bootstrap"] = ColabDriverError("no GPU")
        call = request(env, protocol.path, protocol.body)
        await until(lambda: call.body)
        env.backend.gates["bootstrap"].set()
        body = (await finish(env, call, requests=0)).replace(protocol.signal, b"")
        assert call.status == 200
        assert_ends_with(body, b"", protocol.failure("503 no GPU"))
    assert any("503" in message for message in server_log(caplog))


@both
@pytest.mark.parametrize(
    "status, answer, message",
    [
        (400, b'{"error":{"code":400,"message":"m","type":"exceed_context_size_error"}}', "400 m"),
        (500, b"oops", "500 Upstream error"),
    ],
)
async def test_late_upstream_error(protocol, status, answer, message):
    """AC-13"""
    respond = asyncio.Event()
    steps = [respond, plain_response(status, answer)]
    async with serving(steps, sse_keepalive_seconds=0.1) as (env, _):
        call = request(env, protocol.path, protocol.body)
        await until(lambda: call.body)
        respond.set()
        body = (await finish(env, call)).replace(protocol.signal, b"")
        assert_ends_with(body, b"", protocol.failure(message))


@both
async def test_cut_stream(protocol, caplog):
    """AC-14"""
    first = protocol.first
    for sent, before in ((first, first), (first[:10], first[:10] + b"\n\n")):
        caplog.clear()
        body = await body_of(protocol, [HEAD, chunk(sent)])
        assert_ends_with(body, before, protocol.failure(LOST, lost=True))
        assert any("502" in message for message in server_log(caplog, logging.WARNING))


LLAMA_ERROR = {"code": 500, "message": "m", "type": "server_error"}


def cuts(protocol: Protocol) -> list[tuple[Protocol, list[bytes]]]:
    first, last = protocol.first, protocol.last
    crlf = last.replace(b"\n", b"\r\n")
    return [
        (protocol, parts)
        for parts in (
            [first, last],
            [first + last],
            [first, last[:12], last[12:]],
            [first, last[:-1], last[-1:]],
            [first, crlf],
            [first, crlf[:-1], crlf[-1:]],
            [first, last.replace(b": ", b":")],
            [bytes([byte]) for byte in first[-3:] + last],
        )
    ]


@pytest.mark.parametrize(
    "protocol, parts",
    [
        *cuts(MESSAGES),
        *cuts(RESPONSES),
        (RESPONSES, [RESPONSES.first, event("response.incomplete")]),
        (RESPONSES, [RESPONSES.first, event("response.failed")]),
        (MESSAGES, [MESSAGES.first, b"event: error\ndata: %b\n\n" % json.dumps(LLAMA_ERROR).encode()]),
    ],
)
async def test_nothing_follows_the_end_of_an_answer(protocol, parts):
    """AC-15"""
    assert await body_of(protocol, [HEAD, *separately(*parts)]) == b"".join(parts)


@both
async def test_long_last_event(protocol):
    """AC-15: the last event of /v1/responses repeats the whole answer."""
    data = json.dumps({"x": "x" * 3 * _MAX_EVENT_BYTES}).encode()
    last = protocol.last.split(b"\n")[0] + b"\ndata: " + data + b"\n\n"
    size = 1 << 18
    parts = [chunk(last[n : n + size]) for n in range(0, len(last), size)]
    assert await body_of(protocol, [HEAD, *parts]) == last


def delta(protocol: Protocol, text: str) -> bytes:
    name = "content_block_delta" if protocol is MESSAGES else "response.output_text.delta"
    data = {"type": name, "delta": {"type": "text_delta", "text": text}}
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


@both
async def test_text_that_only_looks_like_the_end(protocol):
    """AC-16"""
    name = protocol.last.split(b"\n")[0].decode()
    for sent in (
        delta(protocol, f"{name}\n\n"),
        delta(protocol, 'data: {"error": {"message": "m"}}\n\n'),
        delta(protocol, "data: [DONE]"),
        b": " + protocol.last,  # a comment, then data without a name
        protocol.first + b"data: [DONE]\n\n",
        protocol.last.replace(b"\ndata", b"x\ndata"),
    ):
        body = await body_of(protocol, [HEAD, chunk(sent)])
        assert_ends_with(body, sent, protocol.failure(LOST, lost=True))


@both
@pytest.mark.parametrize("cut_last", [0, 1])
async def test_nothing_is_added_to_a_stream_that_ends_normally(protocol, cut_last, caplog):
    """AC-16"""
    sent = protocol.first[: len(protocol.first) - cut_last]
    assert await body_of(protocol, [HEAD, chunk(sent), END]) == sent
    assert server_log(caplog) == []


@pytest.mark.parametrize("ending", [[END], []], ids=["complete", "cut"])
@pytest.mark.parametrize(
    "error, message",
    [
        (LLAMA_ERROR, "500 m"),
        (LLAMA_ERROR | {"code": "x"}, "500 m"),
        (LLAMA_ERROR | {"code": True}, "500 m"),
        (LLAMA_ERROR | {"code": 400}, "400 m"),
        (LLAMA_ERROR | {"code": 502}, "502 m"),
        ("x", "500 Upstream error"),
    ],
)
async def test_error_of_llama_server_in_responses(error, message, ending, caplog):
    """AC-17"""
    sent = RESPONSES.first + b"data: " + json.dumps({"error": error}).encode() + b"\n\n"
    body = await body_of(RESPONSES, [HEAD, chunk(sent), *ending])
    assert_ends_with(body, sent, RESPONSES.failure(message))
    assert any(message in line for line in server_log(caplog))


async def test_error_of_llama_server_before_other_events():
    """AC-17"""
    error = b'data: {"error": {"code": 500, "message": "m"}}\n\n'
    for more, before in ((RESPONSES.first[:10], b"\n\n"), (RESPONSES.first, b"")):
        for ending in ([END], []):
            body = await body_of(RESPONSES, [HEAD, chunk(error + more), *ending])
            assert_ends_with(body, error + more + before, RESPONSES.failure("500 m"))
    sent = error + event("response.failed")
    for ending in ([END], []):
        assert await body_of(RESPONSES, [HEAD, chunk(sent), *ending]) == sent


async def test_error_of_llama_server_in_messages():
    """AC-17"""
    sent = MESSAGES.first + b"event: error\ndata: %b\n\n" % json.dumps(LLAMA_ERROR).encode()
    assert await body_of(MESSAGES, [HEAD, chunk(sent), END]) == sent


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "path, body, header",
    [
        ("/v1/messages", MESSAGES.body, "false"),
        ("/v1/responses", RESPONSES.body, None),
        (CHAT, CHAT_BODY, None),
    ],
)
async def test_missing_gpu_is_not_worth_a_retry(path, body, header, stream):
    """AC-18"""
    async with serving(warm=False, sse_keepalive_seconds=0) as (env, _):
        env.backend.fail["bootstrap"] = ColabDriverError("no GPU")
        env.backend.gates["bootstrap"].set()
        call = request(env, path, body | {"stream": stream})
        await finish(env, call, requests=0)
        assert (call.status, json.loads(call.body)) == (503, {"detail": "no GPU"})
        assert call.headers.get("x-should-retry") == header


@both
async def test_upstream_503_may_be_retried(protocol):
    """AC-18"""
    async with serving([plain_response(503, b"{}")], sse_keepalive_seconds=0) as (env, _):
        call = request(env, protocol.path, protocol.body)
        assert await finish(env, call) == b"{}"
        assert call.status == 503
        assert "x-should-retry" not in call.headers


# --- Clients that leave ---------------------------------------------------------------------


@both
@leaving
@pytest.mark.parametrize("interval", [0.1, 5])
async def test_leaving_while_the_gpu_starts(protocol, how, interval, caplog):
    """AC-19"""
    async with serving(warm=False, sse_keepalive_seconds=interval) as (env, _):
        call = request(env, protocol.path, protocol.body)
        await asyncio.wait_for(env.backend.reached["bootstrap"].wait(), 5)
        if interval < 1:
            await until(lambda: call.body)
        await leave(call, how)
        await env.assert_no_leak()
        assert env.manager.get_status()["queued"] == 0
        assert call.body.replace(protocol.signal, b"") == b""
        assert env.upstream.requests == []
    assert server_log(caplog) == []


@both
@leaving
async def test_leaving_during_the_answer(protocol, how, caplog):
    """AC-19"""
    async with serving([HEAD, chunk(protocol.first), SILENCE]) as (env, _):
        call = request(env, protocol.path, protocol.body)
        await until(lambda: call.body == protocol.first)
        await leave(call, how)
        await env.assert_no_leak()
        await until(lambda: env.upstream.closed_by_client == 1)
        assert call.body == protocol.first
        assert len(env.upstream.requests) == 1
    assert server_log(caplog) == []
