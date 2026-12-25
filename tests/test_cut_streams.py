"""Streams that lose their connection to the GPU: the client must not take a part for the whole.

The upstream answers with chunked encoding, as llama-server does. Its connection is cut unless
END comes first: closing it after a response without a length would look like a normal end.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import struct
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from colab_serve.server import _MAX_EVENT_BYTES, _EventTracker
from tests.test_sse_keepalive import (
    CHAT,
    CHAT_BODY,
    DONE,
    E1,
    E2,
    KEEPALIVE,
    SILENCE,
    Call,
    Env,
    leave,
    leaving,
    running,
    until,
)

END = b"0\r\n\r\n"
UPSTREAM_ERROR = b'data: {"error":{"code":500,"message":"x","type":"server_error"}}\n\n'
CRLF_EVENT = b'data: {"a":1}\r\n\r\n'

LOST = {
    "message": "502 Upstream stream error: the connection to the model was lost "
    "before the answer was complete",
    "type": "server_error",
    "code": 502,
}
UNEXPECTED = {"message": "500 Internal Server Error", "type": "server_error", "code": 500}


def head(content_type: str | None = "text/event-stream") -> bytes:
    line = f"Content-Type: {content_type}\r\n" if content_type is not None else ""
    return f"HTTP/1.1 200 OK\r\n{line}Transfer-Encoding: chunked\r\n\r\n".encode()


HEAD = head()


def chunk(data: bytes) -> bytes:
    return b"%x\r\n%b\r\n" % (len(data), data)


def content_event(content: str) -> bytes:
    data = {"choices": [{"delta": {"content": content}}]}
    return b"data: " + json.dumps(data).encode() + b"\n\n"


def separately(*parts: bytes) -> list[Any]:
    """Upstream steps that make each part arrive on its own."""
    return [step for part in parts for step in (chunk(part), 0.03)]


def assert_ends_with_error(body: bytes, before: bytes, error: dict[str, Any] = LOST) -> None:
    """The body is `before` and one error event, with no other byte."""
    assert body.startswith(before), body
    event = body[len(before) :]
    assert event.startswith(b"data: ") and event.endswith(b"\n\n"), body
    assert event.count(b"\n") == 2, body
    assert json.loads(event[len(b"data: ") :]) == {"error": error}


def server_log(caplog: pytest.LogCaptureFixture, level: int = logging.WARNING) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "colab_serve.server" and r.levelno == level
    ]


async def finish(env: Env, call: Call) -> bytes:
    """Wait until the response ends as a complete one does."""
    await call.finish()
    assert call.status == 200
    assert call.messages[-1][1] == {"type": "http.response.body", "body": b"", "more_body": False}
    await env.assert_no_leak()
    assert len(env.upstream.requests) == 1
    return call.body


async def body_of(steps: list[Any], **settings: Any) -> bytes:
    async with running(steps, **({"sse_keepalive_seconds": 5} | settings)) as env:
        return await finish(env, env.call())


def fail_reading(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Raise an error instead of the second chunk of an upstream response."""
    read = httpx.Response.aiter_bytes

    async def aiter_bytes(self: httpx.Response, *args: Any) -> Any:
        async for data in read(self, *args):
            yield data
            raise error

    monkeypatch.setattr(httpx.Response, "aiter_bytes", aiter_bytes)


# --- The error event ------------------------------------------------------------------------


@pytest.mark.parametrize("interval", [5, 0])
@pytest.mark.parametrize(
    "path, body", [(CHAT, CHAT_BODY), ("/v1/completions", {"prompt": "x", "stream": True})]
)
async def test_cut_stream_ends_with_an_error(path, body, interval):
    async with running([HEAD, chunk(E1)], sse_keepalive_seconds=interval) as env:
        call = env.call(path, body)
        assert_ends_with_error(await finish(env, call), E1)


async def test_reset_connection(caplog):
    """httpx has no text for this error, so the log must name its type."""
    async with running([HEAD, chunk(E1), SILENCE], sse_keepalive_seconds=5) as env:
        writers: list[asyncio.StreamWriter] = []
        answer = env.upstream.answer

        async def remember_writer(reader: Any, writer: Any) -> None:
            writers.append(writer)
            await answer(reader, writer)

        env.upstream.answer = remember_writer
        call = env.call()
        await until(lambda: call.body == E1)
        upstream_socket = writers[0].get_extra_info("socket")
        upstream_socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        writers[0].transport.abort()
        assert_ends_with_error(await finish(env, call), E1)
    assert any("502" in message for message in server_log(caplog))
    assert any("ReadError" in message for message in server_log(caplog))


@pytest.mark.parametrize("error", [httpx.ReadTimeout("x"), httpx.DecodingError("x")])
async def test_any_httpx_error_while_reading(error, monkeypatch, caplog):
    fail_reading(monkeypatch, error)
    assert_ends_with_error(await body_of([HEAD, chunk(E1), SILENCE]), E1)
    assert any("502" in message for message in server_log(caplog))
    assert any(type(error).__name__ in message for message in server_log(caplog))


async def test_unexpected_error_hides_its_text(monkeypatch, caplog):
    fail_reading(monkeypatch, KeyError("secret"))
    body = await body_of([HEAD, chunk(E1), SILENCE])
    assert_ends_with_error(body, E1, UNEXPECTED)
    assert b"secret" not in body
    assert any("500" in message for message in server_log(caplog))
    assert any(r.exc_info and "secret" in str(r.exc_info[1]) for r in caplog.records)


async def test_cut_before_the_first_event_is_not_sent_again():
    async with running([HEAD, 0.1], sse_keepalive_seconds=5) as env:
        call = env.call()
        await until(lambda: env.upstream.requests)
        env.manager.active_session.tunnel.process = SimpleNamespace(returncode=1)
        assert_ends_with_error(await finish(env, call), b"")
        assert env.backend.n("reconnect") == 0


async def test_no_error_while_reading_sends_a_request_again(monkeypatch):
    """Not even one that would mean, before the answer, that the request was never received."""
    fail_reading(monkeypatch, httpx.ConnectError("x"))
    tunnel_ended = asyncio.Event()
    async with running([HEAD, tunnel_ended, chunk(E1), SILENCE], sse_keepalive_seconds=5) as env:
        call = env.call()
        await until(lambda: env.upstream.requests)
        env.manager.active_session.tunnel.process = SimpleNamespace(returncode=1)
        tunnel_ended.set()
        assert_ends_with_error(await finish(env, call), E1)
        assert env.backend.n("reconnect") == 0


async def test_cut_stream_that_started_with_a_keepalive():
    async with running([0.35, HEAD, chunk(E1), 0.35]) as env:
        call = env.call()
        body = await finish(env, call)
        assert body.startswith(KEEPALIVE)
        assert KEEPALIVE in body.split(E1)[1]
        assert_ends_with_error(call.plain, E1)


# --- The error is an event of its own -------------------------------------------------------


@pytest.mark.parametrize("sent", [E1 + E2[:20], E1[:-1], CRLF_EVENT[:-1]])
async def test_cut_inside_an_event(sent):
    body = await body_of([HEAD, chunk(sent)])
    assert_ends_with_error(body, sent + b"\n\n")
    last = [event.strip() for event in body.split(b"\n\n") if event.strip()][-1]
    assert json.loads(last.removeprefix(b"data: ")) == {"error": LOST}


@pytest.mark.parametrize(
    "parts",
    [
        [CRLF_EVENT],
        [CRLF_EVENT[:-1], CRLF_EVENT[-1:]],
        [E1[:-1], E1[-1:]],
        [E1, b"\n"],  # an empty event more
    ],
)
async def test_nothing_is_added_between_events(parts):
    body = await body_of([HEAD, *separately(*parts)])
    assert_ends_with_error(body, b"".join(parts))


# --- An answer that had ended already -------------------------------------------------------


@pytest.mark.parametrize(
    "parts",
    [
        [E1, DONE],
        [E1 + DONE],
        [E1, b"data: [DO", b"NE]\n\n"],
        [E1, b"data: [DONE]\n", b"\n"],
        [E1[:30], E1[30:] + DONE[:3], DONE[3:]],
        [E1, b"data: [DONE]\r\n\r", b"\n"],
        [E1, b"data:[DONE]\n\n"],
        [E1, DONE + b": bye"],
        [E1, UPSTREAM_ERROR],
        [E1 + UPSTREAM_ERROR],
        [E1, UPSTREAM_ERROR[:12], UPSTREAM_ERROR[12:]],
        [bytes([byte]) for byte in E1[-3:] + DONE],
    ],
)
async def test_nothing_follows_the_end_of_an_answer(parts):
    assert await body_of([HEAD, *separately(*parts)]) == b"".join(parts)


async def test_unexpected_error_after_the_end_of_an_answer(monkeypatch):
    fail_reading(monkeypatch, KeyError("secret"))
    assert await body_of([HEAD, chunk(E1 + DONE), SILENCE]) == E1 + DONE


@pytest.mark.parametrize(
    "event",
    [
        content_event("data: [DONE]"),
        content_event("\n\ndata: [DONE]\n\n"),
        content_event('{"error": 1}'),
        b'data: {"choices": [{"error": 1}], "x": "[DONE]"}\n\n',
        b'data: {"choices": [], "error": null}\n\n',
        b'data: ["error"]\n\n',
        b'data: "error"\n\n',
        b": [DONE]\n\n",
        b"data: [DONE]\ndata: x\n\n",
    ],
)
async def test_event_that_only_looks_like_the_end(event):
    assert_ends_with_error(await body_of([HEAD, chunk(event)]), event)


@pytest.mark.parametrize("last", [DONE[:-1], DONE[:-2], UPSTREAM_ERROR[:-1]])
async def test_an_incomplete_event_does_not_end_an_answer(last):
    body = await body_of([HEAD, chunk(E1), chunk(last)])
    assert_ends_with_error(body, E1 + last + b"\n\n")


@pytest.mark.parametrize("events", [E1, E1 + UPSTREAM_ERROR, E1 + DONE, E1 + E2[:20]])
async def test_nothing_is_added_to_a_stream_that_ends_normally(events, caplog):
    assert await body_of([HEAD, chunk(events), END]) == events
    assert server_log(caplog) == []


# --- Other content --------------------------------------------------------------------------


async def test_only_event_streams_get_an_event(caplog):
    assert await body_of([head("application/json"), chunk(b'{"a":')]) == b'{"a":'
    assert len(server_log(caplog)) == 1


@pytest.mark.parametrize("content_type", ["Text/Event-Stream; charset=utf-8", None])
async def test_other_names_of_an_event_stream(content_type):
    assert_ends_with_error(await body_of([head(content_type), chunk(E1)]), E1)


async def test_unexpected_error_breaks_off_other_content(monkeypatch):
    """No event can say here that the answer is incomplete, so it must not end normally."""
    fail_reading(monkeypatch, KeyError("secret"))
    steps = [head("application/json"), chunk(b'{"a":'), SILENCE]
    async with running(steps, sse_keepalive_seconds=5) as env:
        call = env.call()
        with pytest.raises(KeyError):
            await call.finish()
        assert call.body == b'{"a":'
        assert call.messages[-1][1]["more_body"]
        await env.assert_no_leak()


# --- Clients that leave ---------------------------------------------------------------------


@leaving
async def test_leaving_client_gets_no_error(how, caplog):
    async with running([HEAD, chunk(E1), SILENCE], sse_keepalive_seconds=5) as env:
        call = env.call()
        await until(lambda: call.body == E1)
        await leave(call, how)
        await env.assert_no_leak()
        await until(lambda: env.upstream.closed_by_client == 1, 1)
        assert call.body == E1
        if how == "cancel":
            assert call.messages[-1][1]["more_body"]
        assert len(env.upstream.requests) == 1
    assert server_log(caplog) == []


# --- Events of any size ---------------------------------------------------------------------


async def test_long_event_in_many_chunks():
    event = content_event("x" * 3 * _MAX_EVENT_BYTES)
    size = 1 << 18
    parts = [chunk(event[n : n + size]) for n in range(0, len(event), size)]
    assert await body_of([HEAD, *parts, chunk(DONE)]) == event + DONE
    assert_ends_with_error(await body_of([HEAD, *parts]), event)


def test_long_event_is_not_kept():
    events = _EventTracker()
    for _ in range(5):
        events.feed(b"x" * (_MAX_EVENT_BYTES // 2 + 1))
        assert len(events._partial) <= _MAX_EVENT_BYTES
        assert not events.between_events
    events.feed(b"\n\n")
    assert events.between_events and not events.answer_ended
    assert not events._partial
    events.feed(DONE)
    assert events.between_events and events.answer_ended


def test_end_of_a_long_event_is_not_taken_for_an_event():
    events = _EventTracker()
    events.feed(b"data: " + b"x" * (_MAX_EVENT_BYTES - 8))
    events.feed(b"[DO")  # the first bytes over the limit
    events.feed(b"NE]\n\n")
    assert events.between_events and not events.answer_ended
