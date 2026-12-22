"""Streaming requests: keepalive comments while waiting, late errors, and cleanup.

The app is called through plain ASGI because `httpx.ASGITransport` hands over the body only at
the end and cannot report that the client is gone.
"""

from __future__ import annotations

import asyncio
import gc
import gzip
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable

import httpx
import pytest
import uvicorn
from pydantic import ValidationError

from colab_serve.colab_driver import AuthRequiredError, ColabDriverError, TunnelHandle
from colab_serve.config import Settings
from colab_serve.scheduler import RuntimeState
from colab_serve.server import create_app
from tests.shutdown_fakes import LedgerBackend, free_port, make_settings, ticks

KEEPALIVE = b": keepalive\n\n"
E1 = b'data: {"choices": [{"delta": {"content": "one"}}]}\n\n'
E2 = b'data: {"choices": [{"delta": {"content": "two"}}]}\n\n'
DONE = b"data: [DONE]\n\n"
HEAD = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
SILENCE = 60.0  # longer than any test

CHAT = "/v1/chat/completions"
CHAT_BODY = {"messages": [{"role": "user", "content": "hi"}], "stream": True}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)


def plain_response(status: int, body: bytes, content_type: str = "application/json") -> bytes:
    head = f"HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {len(body)}"
    return head.encode() + b"\r\nConnection: close\r\n\r\n" + body


async def until(condition: Callable[[], Any], seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition was not met in time"
        await asyncio.sleep(0.002)


class Upstream:
    """Writes the given bytes at the given moments; a number is a pause, an event is awaited."""

    def __init__(self, steps: Any) -> None:
        self.steps = steps  # a list, or a function of the request number and its head
        self.requests: list[str] = []
        self.writes: list[tuple[float, bytes]] = []
        self.closed_by_client = 0
        self.handlers: set[Any] = set()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.handlers.add(asyncio.current_task())
        try:
            await self.answer(reader, writer)
        except asyncio.IncompleteReadError:
            pass  # the client left before its request was complete
        finally:
            writer.close()

    async def answer(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
        length = next(
            int(line.split(":")[1])
            for line in head.split("\r\n")
            if line.lower().startswith("content-length:")
        )
        await reader.readexactly(length)
        steps = self.steps(len(self.requests), head) if callable(self.steps) else self.steps
        self.requests.append(head)

        async def play() -> None:
            for step in steps:
                if isinstance(step, bytes):
                    self.writes.append((time.monotonic(), step))
                    writer.write(step)
                    await writer.drain()
                elif isinstance(step, asyncio.Event):
                    await step.wait()
                else:
                    await asyncio.sleep(step)

        playing = asyncio.create_task(play())
        gone = asyncio.create_task(reader.read(1))
        try:
            await asyncio.wait({playing, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not playing.done():
                self.closed_by_client += 1
        finally:
            for task in (playing, gone):
                task.cancel()
            await asyncio.gather(playing, gone, return_exceptions=True)


class Backend(LedgerBackend):
    url = ""

    async def open_tunnel(self, *args: Any, **kwargs: Any) -> TunnelHandle:
        handle = await super().open_tunnel(*args, **kwargs)
        handle.base_url = self.url
        return handle


class Call:
    """One request to the app, whose client leaves when `disconnect` is set."""

    def __init__(
        self, app: Any, path: str, body: dict[str, Any], leave_at_start: bool = False
    ) -> None:
        self.messages: list[tuple[float, dict[str, Any]]] = []
        self.disconnect = asyncio.Event()
        self.started_at = time.monotonic()
        raw = json.dumps(body).encode()
        unread = [{"type": "http.request", "body": raw, "more_body": False}]

        async def receive() -> dict[str, Any]:
            if unread:
                return unread.pop()
            await self.disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if leave_at_start:
                self.disconnect.set()
            await asyncio.sleep(0)
            self.messages.append((time.monotonic(), message))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
        }
        self.task = asyncio.create_task(app(scope, receive, send))

    async def finish(self, seconds: float = 5.0) -> None:
        await asyncio.wait_for(self.task, seconds)

    @property
    def chunks(self) -> list[tuple[float, bytes]]:
        return [(t, m["body"]) for t, m in self.messages if m.get("body")]

    @property
    def body(self) -> bytes:
        return b"".join(chunk for _, chunk in self.chunks)

    @property
    def signals(self) -> int:
        return self.body.count(KEEPALIVE)

    @property
    def plain(self) -> bytes:
        return self.body.replace(KEEPALIVE, b"")

    @property
    def status(self) -> int:
        return self.messages[0][1]["status"]

    @property
    def headers(self) -> dict[str, str]:
        return {k.decode(): v.decode() for k, v in self.messages[0][1]["headers"]}

    def late_error(self) -> dict[str, Any]:
        """The error event that ends a stream which had started with a keepalive."""
        assert self.status == 200
        assert self.body.startswith(KEEPALIVE)
        assert self.plain.startswith(b"data: ") and self.plain.endswith(b"\n\n")
        lines = [line for line in self.plain.split(b"\n") if line]
        assert len(lines) == 1, "exactly one event, and no [DONE]"
        return json.loads(lines[0][len(b"data: ") :])["error"]


class Env:
    def __init__(self, app: Any, backend: Backend, upstream: Upstream) -> None:
        self.app, self.backend, self.upstream = app, backend, upstream
        self.manager = app.state.manager
        self.tasks_before = asyncio.all_tasks()

    def call(self, path: str = CHAT, body: dict[str, Any] | None = None) -> Call:
        return Call(self.app, path, CHAT_BODY if body is None else body)

    def start_gpu(self, after: float) -> None:
        """Let the start that `hold("bootstrap")` keeps waiting go on after a while."""
        asyncio.get_running_loop().call_later(after, self.backend.gates["bootstrap"].set)

    async def assert_no_leak(self) -> None:
        """No task of a request is left, and none of them has taken a lease with it."""

        def left() -> set[asyncio.Task[Any]]:
            ours = self.manager._tasks | self.upstream.handlers
            return asyncio.all_tasks() - self.tasks_before - ours

        try:
            await until(lambda: not left(), 1.0)
        except AssertionError:
            raise AssertionError(f"tasks are left: {left()}") from None
        assert self.manager.in_flight == 0


@asynccontextmanager
async def running(
    steps: Any = (), *, warm: bool = True, url: str | None = None, **settings: Any
) -> AsyncIterator[Env]:
    values: dict[str, Any] = dict(
        preset="devstral-small", orphan_check_seconds=0, sse_keepalive_seconds=0.1
    )
    upstream = Upstream(steps)
    server = await asyncio.start_server(upstream.handle, "127.0.0.1", 0)
    backend = Backend()
    backend.url = url or f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    app = create_app(settings=make_settings(**(values | settings)), backend=backend)
    try:
        async with app.router.lifespan_context(app):
            if warm:
                await app.state.manager.prewarm(agents=1, context=1024)
            else:
                backend.hold("bootstrap")
            yield Env(app, backend, upstream)
    finally:
        server.close()
        for handler in upstream.handlers:
            handler.cancel()
        await asyncio.gather(*upstream.handlers, return_exceptions=True)


def closed_port_url() -> str:
    return f"http://127.0.0.1:{free_port()}"


# --- Setting --------------------------------------------------------------------------------


def test_setting(monkeypatch):
    assert Settings(_env_file=None).sse_keepalive_seconds == 10.0
    monkeypatch.setenv("COLAB_SERVE_SSE_KEEPALIVE_SECONDS", "3")
    assert Settings(_env_file=None).sse_keepalive_seconds == 3.0
    for value in ("-1", "nan", "inf"):
        monkeypatch.setenv("COLAB_SERVE_SSE_KEEPALIVE_SECONDS", value)
        with pytest.raises(ValidationError):
            Settings(_env_file=None)


# --- Keepalives while waiting ---------------------------------------------------------------


@pytest.mark.parametrize(
    "path, body", [(CHAT, CHAT_BODY), ("/v1/completions", {"prompt": "x", "stream": True})]
)
async def test_keepalives_while_the_gpu_starts(path, body):
    async with running([HEAD, E1, E2, DONE], warm=False) as env:
        call = env.call(path, body)
        await asyncio.sleep(0.55)
        assert env.manager.get_status()["queued"] == 1
        env.backend.gates["bootstrap"].set()
        await call.finish()

        assert call.status == 200
        assert call.headers["content-type"].split(";")[0] == "text/event-stream"
        assert call.headers["cache-control"] == "no-cache"
        assert call.headers["x-accel-buffering"] == "no"
        assert call.body.split(E1)[0].count(KEEPALIVE) >= 3
        assert call.plain == E1 + E2 + DONE
        for line in call.body.split(b"\n"):
            assert not line or line.startswith(b"data:") or line == b": keepalive"
        assert env.backend.n("create") == 1
        assert env.manager.get_status()["active_session"]["tier"] == "L4"
        assert len(env.upstream.requests) == 1
        await env.assert_no_leak()


async def test_keepalives_until_the_upstream_answers():
    async with running([0.5, HEAD, E1, E2, DONE]) as env:
        call = env.call()
        await call.finish()
        assert call.body.split(E1)[0].count(KEEPALIVE) >= 3
        assert call.plain == E1 + E2 + DONE
        assert len(env.upstream.requests) == 1


async def test_keepalives_between_events():
    async with running([HEAD, E1, 0.35, E2, 0.35, DONE]) as env:
        call = env.call()
        await call.finish()
        assert call.plain == E1 + E2 + DONE
        after_e1, after_e2 = call.body.split(E1)[1].split(E2)
        assert KEEPALIVE in after_e1
        assert KEEPALIVE in after_e2


async def test_upstream_headers_do_not_postpone_the_next_keepalive():
    answer = asyncio.Event()
    async with running([answer, HEAD, SILENCE], sse_keepalive_seconds=1) as env:
        call = env.call()
        await until(lambda: call.signals)
        await asyncio.sleep(0.5)
        answer.set()
        await until(lambda: call.signals >= 2)
        first, second = [t for t, _ in call.chunks][:2]
        assert first < env.upstream.writes[0][0] < second
        assert second - first < 1.25
        call.disconnect.set()
        await call.finish()


async def test_no_keepalive_while_events_keep_coming():
    events = [b'data: {"n": %d}\n\n' % n for n in range(20)]
    steps = [HEAD] + [step for event in events for step in (event, 0.05)]
    async with running(steps, sse_keepalive_seconds=0.3) as env:
        call = env.call()
        await call.finish()
        assert call.body == b"".join(events)


async def test_quick_answer_is_unchanged():
    async with running([HEAD, E1, E2, DONE], sse_keepalive_seconds=1) as env:
        call = env.call()
        await call.finish()
        assert call.status == 200
        assert call.body == E1 + E2 + DONE


@pytest.mark.parametrize("event, last", [(E1, 1), (b'data: {"a":1}\r\n\r\n', 2)])
async def test_no_keepalive_inside_an_event(event, last):
    if last == 1:
        parts = [event[:20], event[20:-1], event[-1:]]
    else:
        parts = [event[:-2], event[-2:]]
    steps = [HEAD] + [step for part in parts for step in (part, 0.35)] + [DONE]
    async with running(steps) as env:
        call = env.call()
        await call.finish()
        assert call.plain == event + DONE
        start = call.body.index(event[:10])  # a comment before the first byte would be fine
        assert call.body[start:].startswith(event + KEEPALIVE)
        for line in call.plain.splitlines():
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                json.loads(line[len(b"data: ") :])
        # Bytes are passed on as they come, not when their event is complete.
        first_seen = next(t for t, chunk in call.chunks if chunk == parts[0])
        second_written = next(t for t, chunk in env.upstream.writes if chunk == parts[1])
        assert first_seen < second_written


@pytest.mark.parametrize("negotiates", [True, False])
async def test_stream_is_never_compressed(negotiates):
    def steps(_: int, head: str) -> list[bytes]:
        accepted = [
            line for line in head.lower().split("\r\n") if line.startswith("accept-encoding:")
        ]
        body = E1 + E2 + DONE
        if not negotiates or not accepted or "gzip" in accepted[0]:
            return [HEAD[:-2] + b"Content-Encoding: gzip\r\n\r\n" + gzip.compress(body)]
        return [HEAD + body]

    async with running(steps) as env:
        call = env.call()
        await call.finish()
        assert "content-encoding" not in call.headers
        assert call.plain == E1 + E2 + DONE


# --- Errors ---------------------------------------------------------------------------------

CONTEXT_ERROR = {
    "error": {
        "code": 400,
        "message": "request (9 tokens) exceeds the available context size (8 tokens)",
        "type": "exceed_context_size_error",
        "n_ctx": 8,
    }
}


def assert_logged(caplog: pytest.LogCaptureFixture, status: int) -> None:
    """The access log shows 200 for these requests, so the real status has to be logged."""
    messages = [
        r.getMessage()
        for r in caplog.records
        if r.name == "colab_serve.server" and r.levelno >= logging.WARNING
    ]
    assert any(str(status) in message for message in messages), messages


@pytest.mark.parametrize(
    "error, detail",
    [(AuthRequiredError("log in"), "log in"), (ColabDriverError("no GPU"), "no GPU")],
)
async def test_early_start_failure_keeps_its_status(error, detail):
    async with running(warm=False, sse_keepalive_seconds=5) as env:
        env.backend.fail["bootstrap"] = error
        env.backend.gates["bootstrap"].set()
        call = env.call()
        await call.finish(2)
        assert call.status == 503
        assert json.loads(call.body) == {"detail": detail}


async def test_early_connection_failure_keeps_its_status():
    async with running(url=closed_port_url(), sse_keepalive_seconds=5) as env:
        call = env.call()
        await call.finish(2)
        assert call.status == 502
        assert json.loads(call.body)["detail"].startswith("Upstream stream error: ")
        await env.assert_no_leak()


async def test_early_upstream_error_keeps_status_and_body():
    body = json.dumps(CONTEXT_ERROR).encode()
    async with running([plain_response(400, body)], sse_keepalive_seconds=5) as env:
        call = env.call()
        await call.finish(2)
        assert call.status == 400
        assert call.headers["content-type"] == "application/json"
        assert call.body == body
        await env.assert_no_leak()


async def test_late_start_failure_becomes_an_error_event(caplog):
    async with running(warm=False) as env:
        env.backend.fail["bootstrap"] = ColabDriverError("no GPU\nline 2 ğ")
        call = env.call()
        env.start_gpu(after=0.35)
        await call.finish()
        assert call.late_error() == {
            "message": "503 no GPU\nline 2 ğ",
            "type": "unavailable_error",
            "code": 503,
        }
    assert_logged(caplog, 503)


async def test_late_unexpected_error_hides_its_text(caplog):
    async with running(warm=False) as env:
        env.backend.fail["bootstrap"] = KeyError("secret")
        call = env.call()
        env.start_gpu(after=0.35)
        await call.finish()
        assert call.late_error() == {
            "message": "500 Internal Server Error",
            "type": "server_error",
            "code": 500,
        }
        assert b"secret" not in call.body
    assert_logged(caplog, 500)
    assert any(
        r.name == "colab_serve.server" and r.exc_info and "secret" in str(r.exc_info[1])
        for r in caplog.records
    )


async def test_late_connection_failure_becomes_an_error_event(caplog):
    async with running(warm=False, url=closed_port_url()) as env:
        call = env.call()
        env.start_gpu(after=0.35)
        await call.finish()
        error = call.late_error()
        assert error["code"] == 502
        assert error["type"] == "server_error"
        assert error["message"].startswith("502 Upstream stream error: ")
        await env.assert_no_leak()
    assert_logged(caplog, 502)


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (
            400,
            json.dumps(CONTEXT_ERROR).encode(),
            CONTEXT_ERROR["error"]
            | {
                "message": "400 request (9 tokens) exceeds the available context size (8 tokens)"
            },
        ),
        (500, b"oops", {"message": "500 Upstream error", "type": "server_error", "code": 500}),
        (
            503,
            b'{"error": "x"}',
            {"message": "503 Upstream error", "type": "server_error", "code": 503},
        ),
        (
            503,
            b'{"error": {"message": "busy", "code": "overloaded"}}',
            {"message": "503 busy", "type": "server_error", "code": 503},
        ),
        (
            429,
            b'{"error": {"message": "busy"}}',
            {"message": "429 busy", "type": "server_error", "code": 429},
        ),
    ],
)
async def test_late_upstream_error_becomes_an_error_event(status, body, expected, caplog):
    async with running([0.35, plain_response(status, body)]) as env:
        call = env.call()
        await call.finish()
        assert call.late_error() == expected
        await env.assert_no_leak()
    assert_logged(caplog, status)


# --- Cleanup when the client leaves or the request task is cancelled -------------------------


def begin_leaving(call: Call, how: str) -> None:
    if how == "disconnect":
        call.disconnect.set()
    else:
        call.task.cancel()


async def leave(call: Call, how: str) -> None:
    begin_leaving(call, how)
    if how == "disconnect":
        await call.finish(1)
    else:
        with pytest.raises(asyncio.CancelledError):
            await call.finish(1)


leaving = pytest.mark.parametrize("how", ["disconnect", "cancel"])


@pytest.mark.parametrize(
    "how, interval", [("disconnect", 0.1), ("cancel", 0.1), ("cancel", 5)]
)
async def test_leaving_while_the_gpu_starts(how, interval):
    async with running([HEAD, E1, DONE], warm=False, sse_keepalive_seconds=interval) as env:
        call = env.call()
        await asyncio.wait_for(env.backend.reached["bootstrap"].wait(), 5)
        if interval < 1:
            await until(lambda: call.signals)
        await leave(call, how)
        await env.assert_no_leak()

        env.backend.gates["bootstrap"].set()
        await until(lambda: env.manager.state == RuntimeState.READY)
        await ticks(20)
        await env.assert_no_leak()
        assert env.upstream.requests == []


@pytest.mark.parametrize(
    "how, interval", [("disconnect", 0.1), ("cancel", 0.1), ("cancel", 5)]
)
async def test_leaving_before_the_upstream_answers(how, interval):
    async with running([SILENCE], sse_keepalive_seconds=interval) as env:
        call = env.call()
        await until(lambda: env.upstream.requests)
        if interval < 1:
            await until(lambda: call.signals)
        assert env.manager.in_flight == 1
        await leave(call, how)
        await env.assert_no_leak()
        await until(lambda: env.upstream.closed_by_client == 1, 1)


@leaving
async def test_leaving_a_silent_stream(how):
    async with running([HEAD, E1, SILENCE]) as env:
        call = env.call()
        await until(lambda: call.body.endswith(E1 + KEEPALIVE))
        assert env.manager.in_flight == 1
        await leave(call, how)
        await env.assert_no_leak()
        await until(lambda: env.upstream.closed_by_client == 1, 1)


@pytest.mark.parametrize(
    "how, interval", [("disconnect", 0.1), ("cancel", 0.1), ("cancel", 5)]
)
async def test_leaving_while_the_lease_is_granted(how, interval):
    async with running([HEAD, SILENCE], sse_keepalive_seconds=interval) as env:
        acquire = env.manager.acquire
        for t in range(-9, 10):  # event loop turns from the lease to the leaving client
            waiting, granted = asyncio.Event(), asyncio.Event()

            async def acquire_later(*args: Any, **kwargs: Any) -> Any:
                waiting.set()
                await granted.wait()
                return await acquire(*args, **kwargs)

            env.manager.acquire = acquire_later
            call = env.call()
            await asyncio.wait_for(waiting.wait(), 5)
            if interval < 1:
                await until(lambda: call.signals)
            if t < 0:
                begin_leaving(call, how)
                await ticks(-t)
            granted.set()
            await ticks(t)
            await leave(call, how)
            await env.assert_no_leak()


async def test_leaving_before_the_body_is_read():
    async with running([HEAD, SILENCE], sse_keepalive_seconds=5) as env:
        call = Call(env.app, CHAT, CHAT_BODY, leave_at_start=True)
        await call.finish(1)
        await env.assert_no_leak()
        assert len(env.upstream.requests) == 1
        await until(lambda: env.upstream.closed_by_client == 1, 1)


@pytest.mark.parametrize("error, expected", [(ColabDriverError, 0), (KeyError, 1)])
@pytest.mark.parametrize(
    "how, interval", [("disconnect", 0.1), ("cancel", 0.1), ("cancel", 5)]
)
async def test_leaving_right_after_a_failure(how, interval, error, expected, caplog):
    """An unexpected error is still logged, and asyncio has nothing to add about any error."""
    unreported = []  # turns in which the client left after the failure, but before its report
    async with running(sse_keepalive_seconds=interval) as env:
        for t in range(6):  # event loop turns from the failing start to the leaving client
            caplog.clear()
            failing = asyncio.Event()

            async def acquire(*args: Any, **kwargs: Any) -> Any:
                await failing.wait()
                raise error("no GPU")

            env.manager.acquire = acquire
            call = env.call()
            await (until(lambda: call.signals) if interval < 1 else ticks(20))
            (relay,) = [r for r in asyncio.all_tasks() if r.get_name() == "colab-serve-relay"]
            failing.set()
            await ticks(t)
            begin_leaving(call, how)
            await asyncio.wait([call.task, relay], timeout=1)
            # Keep no exception in a variable: it would keep the failed task alive as well.
            _ = call.task.cancelled() or call.task.exception() is None
            failed = not relay.cancelled()
            reported = any(m.get("status", 200) >= 500 for _, m in call.messages)
            del call, relay
            gc.collect()

            records = [r for r in caplog.records if r.name == "colab_serve.server"]
            reported |= any(r.levelno == logging.WARNING for r in records)  # as an error event
            if failed and not reported:
                unreported.append(t)
            assert not [r.getMessage() for r in caplog.records if r.name == "asyncio"], t
            assert len([r for r in records if r.exc_info]) == (expected if failed else 0), t
    assert unreported, "no turn has hit the moment that this test is about"


@pytest.mark.parametrize("ending", ["disconnect", "cancel", "completed"])
async def test_lease_is_released_although_another_request_holds_the_lock(ending):
    ends = [asyncio.Event(), asyncio.Event()]
    async with running(lambda n, _: [HEAD, E1, ends[n], DONE]) as env:
        first = env.call()
        await until(lambda: E1 in first.body)
        env.manager.active_session.tunnel.process = SimpleNamespace(returncode=1)
        env.backend.hold("reconnect")
        second = env.call()
        await asyncio.wait_for(env.backend.reached["reconnect"].wait(), 5)
        if ending == "completed":
            ends[0].set()
            await first.finish()
        else:
            await leave(first, ending)
        await asyncio.sleep(0.05)
        env.backend.gates["reconnect"].set()

        await until(lambda: E1 in second.body)
        assert env.manager.in_flight == 1
        ends[1].set()
        await second.finish()
        await env.assert_no_leak()


# --- Shutdown -------------------------------------------------------------------------------


@pytest.mark.parametrize("stop", ["begin_drain", "admin"])
async def test_shutdown_ends_a_started_stream(stop):
    async with running(warm=False) as env:
        call = env.call()
        await until(lambda: call.signals)
        if stop == "begin_drain":
            env.manager.begin_drain()
        else:
            admin = env.call("/admin/shutdown", {})
            await admin.finish(1)
            assert admin.status == 200
        await call.finish(1)
        error = call.late_error()
        assert (error["code"], error["type"]) == (503, "unavailable_error")
        assert error["message"].startswith("503 ")


async def test_shutdown_fails_a_request_that_has_not_started():
    async with running(warm=False, sse_keepalive_seconds=5) as env:
        call = env.call()
        await asyncio.wait_for(env.backend.reached["bootstrap"].wait(), 5)
        env.manager.begin_drain()
        await call.finish(1)
        assert call.status == 503
        assert "detail" in json.loads(call.body)


async def test_a_running_answer_survives_the_drain():
    drained = asyncio.Event()
    async with running([HEAD, E1, drained, 0.35, E2, DONE]) as env:
        call = env.call()
        await until(lambda: E1 in call.body)
        env.manager.begin_drain()
        drained.set()
        await call.finish()
        assert KEEPALIVE in call.body.split(E1)[1].split(E2)[0]
        assert call.plain == E1 + E2 + DONE


# --- Without keepalives ---------------------------------------------------------------------


async def test_non_streaming_requests_get_no_keepalive():
    body = b'{"choices":  [], "x": "\xc4\x9f"}'
    request = {"messages": CHAT_BODY["messages"]}
    async with running([plain_response(200, body)], warm=False) as env:
        call = env.call(body=request)
        env.start_gpu(after=0.35)
        await call.finish()
        assert call.status == 200
        assert call.headers == {
            "content-type": "application/json",
            "content-length": str(len(body)),
        }
        assert call.body == body
        await env.assert_no_leak()

    async with running(warm=False) as env:
        env.backend.fail["bootstrap"] = ColabDriverError("no GPU")
        call = env.call(body=request)
        env.start_gpu(after=0.35)
        await call.finish()
        assert call.status == 503
        assert json.loads(call.body) == {"detail": "no GPU"}


async def test_zero_turns_keepalives_off():
    async with running(warm=False, sse_keepalive_seconds=0) as env:
        env.backend.fail["bootstrap"] = ColabDriverError("no GPU")
        call = env.call()
        env.start_gpu(after=0.35)
        await call.finish()
        assert call.status == 503
        assert json.loads(call.body) == {"detail": "no GPU"}

    async with running([HEAD, E1, 0.35, E2, 0.35, DONE], sse_keepalive_seconds=0) as env:
        call = env.call()
        await call.finish()
        assert call.body == E1 + E2 + DONE


# --- Real server ----------------------------------------------------------------------------


async def test_real_client_reads_keepalives_while_the_gpu_starts():
    async with running([HEAD, E1, E2, DONE], warm=False) as env:
        config = uvicorn.Config(env.app, port=0, lifespan="off", log_config=None)
        server = uvicorn.Server(config)
        serving = asyncio.create_task(server.serve())
        try:
            await until(lambda: server.started)
            url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}{CHAT}"
            async with (
                httpx.AsyncClient(trust_env=False, timeout=5) as client,
                client.stream("POST", url, json=CHAT_BODY) as response,
            ):
                assert response.status_code == 200
                received = b""
                async for chunk in response.aiter_raw():
                    if not received:
                        assert chunk.startswith(KEEPALIVE)
                        assert not env.backend.gates["bootstrap"].is_set()
                        env.backend.gates["bootstrap"].set()
                    received += chunk
            assert received.replace(KEEPALIVE, b"") == E1 + E2 + DONE
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 5)
