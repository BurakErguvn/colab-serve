"""First connection to a new GPU, the output of a failed `ssh`, and requests that cannot connect."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from typing import Any

import pytest

from colab_serve import colab_driver, scheduler
from colab_serve.colab_driver import AuthRequiredError, ColabDriverError, TunnelHandle
from colab_serve.scheduler import ColabRuntimeManager, RuntimeState
from tests.api_fakes import PROJECT
from tests.shutdown_fakes import LedgerBackend, free_port, is_alive, make_settings, ticks
from tests.test_shutdown_processes import fake, make_backend, run  # noqa: F401
from tests.test_sse_keepalive import KEEPALIVE, Env, closed_port_url, plain_response, running, until
from tests.test_tunnel_lost import (  # noqa: F401
    ALWAYS,
    _clean_environment,
    assert_consistent,
    assert_rejected,
    retry,
    within,
)

OK = [plain_response(200, b"{}")]
BODY = {"messages": [{"role": "user", "content": "hi"}]}
SHAPES = [
    pytest.param(False, 5, id="json"),
    pytest.param(True, 5, id="sse"),
    pytest.param(True, 0.05, id="sse-started"),
]
every_shape = pytest.mark.parametrize("stream, interval", SHAPES)
streamed_or_not = pytest.mark.parametrize("stream", [False, True])


# --- The first connection -------------------------------------------------------------------


class FailingTunnels(LedgerBackend):
    """The first attempts to open a tunnel fail."""

    def __init__(self, failures: int, error: Exception | None = None) -> None:
        super().__init__()
        self.failures, self.error = failures, error
        self.times: list[float] = []
        self.forced: list[bool] = []

    async def open_tunnel(self, *args: Any, force: bool = False, **kwargs: Any) -> TunnelHandle:
        self.times.append(time.monotonic())
        self.forced.append(force)
        number = len(self.times)
        handle = await super().open_tunnel(*args, force=force, **kwargs)
        if number <= self.failures:
            raise self.error or ColabDriverError(f"no route {number}")
        return handle


def new_gpu(
    failures: int, error: Exception | None = None, **settings: Any
) -> tuple[FailingTunnels, ColabRuntimeManager]:
    b = FailingTunnels(failures, error)
    return b, ColabRuntimeManager(make_settings(**settings), b)


def assert_stopped(b: LedgerBackend, m: ColabRuntimeManager) -> None:
    assert (b.server, m.state, m.active_session) == (set(), RuntimeState.STOPPED, None)
    assert b.n("stop") == b.n("create")


def warnings(caplog: Any) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_times():
    assert scheduler.TUNNEL_EXIT_WAIT_SECONDS == 2
    assert colab_driver.TUNNEL_READY_TIMEOUT_SECONDS == 30


@pytest.mark.parametrize(
    "error", [None, AuthRequiredError("x"), OSError("x"), TimeoutError()], ids=repr
)
async def test_new_gpu_is_kept_if_a_later_attempt_connects(retry, caplog, error):
    retry(5, 0.02)
    b, m = new_gpu(3, error)
    *leases, status = await within(asyncio.gather(*(m.acquire() for _ in range(3)), m.prewarm()))
    (name,) = {lease.session_name for lease in leases}
    assert status["state"] == "ready"
    assert b.forced == [False, True, True, True]
    assert (b.n("create"), b.n("bootstrap"), b.n("stop"), m.in_flight) == (1, 1, 0, 3)
    if error is None:
        for number in (1, 2, 3):
            assert any(name in w and f"no route {number}" in w for w in warnings(caplog))
    await m.shutdown()


async def test_new_gpu_is_stopped_after_the_last_attempt(retry, caplog):
    retry(0.5, 0.3)
    b, m = new_gpu(ALWAYS)
    b.hold("stop")
    request = asyncio.create_task(m.acquire())
    await within(b.reached["stop"].wait())
    await asyncio.sleep(0.05)
    assert not request.done() and m.state == RuntimeState.STARTING
    assert len(b.times) == 2 and b.times[1] - b.times[0] >= 0.28
    b.gates["stop"].set()
    with pytest.raises(ColabDriverError, match="no route 2"):
        await within(request)
    for number in (1, 2):
        assert any(f"no route {number}" in w for w in warnings(caplog))
    assert b.n("create") == 1 and m.get_status()["history"] == []
    assert_stopped(b, m)

    b.failures = 0
    await within(m.acquire())
    assert b.n("create") == 2
    await m.shutdown()


async def test_no_wait_if_the_next_attempt_would_be_too_late(retry):
    retry(2, 3)
    b, m = new_gpu(ALWAYS)
    await assert_rejected(m.acquire())
    assert len(b.times) == 1
    assert_stopped(b, m)


async def test_running_first_attempt_is_not_cut_off(retry):
    retry(0.1, 0.02)
    b, m = new_gpu(0)
    b.hold("tunnel")
    request = asyncio.create_task(m.acquire())
    await asyncio.sleep(0.3)
    assert not request.done() and b.n("stop") == 0
    b.gates["tunnel"].set()
    await within(request)
    assert len(b.times) == 1 and b.cancelled == []
    await m.shutdown()


@pytest.mark.parametrize("failures, stops", [(1, 0), (ALWAYS, 1)])
async def test_attempts_go_on_after_everybody_has_left(retry, failures, stops):
    retry(0.5, 0.3)
    b, m = new_gpu(failures)
    request = asyncio.create_task(m.acquire())
    await until(lambda: b.times)
    await ticks(20)
    request.cancel()
    await asyncio.wait([request])
    assert m.state == RuntimeState.STARTING
    await until(lambda: m.state == (RuntimeState.STOPPED if stops else RuntimeState.READY))
    assert (len(b.times), b.n("create"), b.n("stop")) == (2, 1, stops)
    await m.shutdown()


@pytest.mark.parametrize("drain", [False, True])
async def test_shutdown_between_first_attempts(retry, drain):
    retry(60, 30)
    b, m = new_gpu(ALWAYS)
    requests = [asyncio.create_task(m.acquire())]
    await until(lambda: b.times)
    requests += [asyncio.create_task(m.acquire()), asyncio.create_task(m.prewarm())]
    await ticks(20)
    status = m.get_status()
    assert (status["state"], status["active_session"], status["queued"]) == ("starting", None, 3)
    if drain:
        m.begin_drain()
        await assert_rejected(*requests)  # before shutdown() could do it
    await within(m.shutdown(final=drain))
    if not drain:
        await assert_rejected(*requests)
    assert len(b.times) == 1
    assert_stopped(b, m)


@pytest.mark.parametrize("hides_cancel", [False, True])
@pytest.mark.parametrize("step", ["tunnel", "reconnect"])
async def test_shutdown_during_a_first_attempt(retry, step, hides_cancel):
    retry(60, 0.01)
    b, m = new_gpu(ALWAYS)
    if hides_cancel:
        original = b.open_tunnel

        async def open_tunnel(*args: Any, **kwargs: Any) -> TunnelHandle:
            try:
                return await original(*args, **kwargs)
            except asyncio.CancelledError:
                raise ColabDriverError("cut") from None

        b.open_tunnel = open_tunnel  # type: ignore[method-assign]
    b.hold(step)
    request = asyncio.create_task(m.acquire())
    await within(b.reached[step].wait())
    await within(m.shutdown())
    await assert_rejected(request)
    attempts = len(b.times)
    await asyncio.sleep(0.1)
    assert len(b.times) == attempts
    assert_stopped(b, m)


@pytest.mark.parametrize("failures", [2, ALWAYS])
async def test_shutdown_at_every_tick_of_a_start(retry, failures):
    retry(60, 0)
    for k in range(1, 80):
        b, m = new_gpu(failures, shutdown_timeout_seconds=1)
        request = asyncio.create_task(m.acquire())
        for _ in range(k):
            await asyncio.sleep(0)
            assert_consistent(m, k)
        await within(m.shutdown())
        await asyncio.wait([request], timeout=1)
        assert request.done(), k
        request.exception()
        attempts = len(b.times)
        await ticks(20)
        assert len(b.times) == attempts, k
        assert (b.server, m.state) == (set(), RuntimeState.STOPPED), k


@every_shape
@pytest.mark.parametrize("error", [None, OSError("no route 2")], ids=["driver", "other"])
async def test_http_request_gets_the_error_of_the_last_attempt(retry, stream, interval, error):
    retry(0.5, 0.3)
    async with running(OK, warm=False, sse_keepalive_seconds=interval) as env:
        failing = FailingTunnels(ALWAYS, error)
        env.backend.open_tunnel = failing.open_tunnel  # type: ignore[method-assign]
        env.start_gpu(0)
        call = env.call(body={**BODY, "stream": stream})
        await until(lambda: failing.times)
        await ticks(20)
        assert env.manager.get_status()["state"] == "starting"
        await call.finish()
        if interval < 1:
            assert call.signals >= 3
            assert call.late_error()["code"] == 503
        else:
            assert call.status == 503
        assert b"no route 2" in call.body
        await env.assert_no_leak()


# --- The output of ssh ----------------------------------------------------------------------


def write_ssh(fake: Any, script: str) -> None:  # noqa: F811
    (fake.ssh_dir / "ssh").write_text(
        f"#!/bin/sh\nD='{fake.root}'\nprintf '%s' $$ > \"$D/ssh_pid\"\n{script}\n"
    )


LEAVE_CHILD = 'sleep 10 > /dev/null &\nprintf "%s" $! > "$D/child_pid"\n'


@pytest.mark.parametrize("child", ["", LEAVE_CHILD], ids=["alone", "child"])
@pytest.mark.parametrize("output", ["", "boom"])
@pytest.mark.parametrize(
    "end, texts",
    [
        ("exit 255", ["exited prematurely", "255"]),
        ("exec sleep 60", ["did not become ready"]),
    ],
    ids=["exits", "hangs"],
)
def test_error_of_a_failed_tunnel(fake, run, monkeypatch, end, texts, output, child):  # noqa: F811
    monkeypatch.setenv(colab_driver.PROJECT_VARIABLE, PROJECT)
    monkeypatch.setattr(colab_driver, "TUNNEL_READY_TIMEOUT_SECONDS", 1)
    write_ssh(fake, f"{child}printf '%s' '{output}' >&2\n{end}")
    fake.add_vm("s1")

    async def scenario() -> None:
        started = time.monotonic()
        with pytest.raises(ColabDriverError) as caught:
            await make_backend(fake).open_tunnel("s1", free_port(), 18080)
        assert time.monotonic() - started < 6
        assert not is_alive(int((fake.root / "ssh_pid").read_text()))
        for text in [*texts, output or "no output"]:
            assert text in str(caught.value)

    try:
        run(scenario())
    finally:
        if child:
            with contextlib.suppress(ProcessLookupError):
                os.kill(int((fake.root / "child_pid").read_text()), signal.SIGKILL)


async def test_output_is_redacted_before_it_is_shortened():
    address = (
        "https://8080-x-a.us-west4.prod.r.colab.dev/"
        "?colab-runtime-proxy-token=TOKEN-SECRET-7&a=1 "
    )
    for length in range(1880, 2010):  # the limit falls on every character of the address
        reader = asyncio.StreamReader()
        reader.feed_data(("first" + "x" * 5000 + address + "y" * length + "last\n").encode())
        reader.feed_eof()

        class Process:
            stderr = reader

        text = await colab_driver._error_output(Process())  # type: ignore[arg-type]
        assert text.endswith("last") and len(text) <= 2000
        assert not [x for x in ("first", "SECRET", "colab.dev") if x in text], length


# --- Requests that cannot connect -----------------------------------------------------------


class DyingSsh:
    """An `ssh` whose port is closed already, but whose end is only reported by `end()`."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.over = asyncio.Event()
        self.waits = 0
        self.signals = 0

    def end(self) -> None:
        self.returncode = -9
        self.over.set()

    async def wait(self) -> int | None:
        turn, self.waits = self.waits, self.waits + 1
        await self.over.wait()
        await asyncio.sleep(turn * 0.1)
        return self.returncode

    def send_signal(self, _: Any = None) -> None:
        self.signals += 1
        self.end()

    kill = send_signal


def cut(env: Env, url: str | None = None) -> DyingSsh:
    ssh = DyingSsh()
    env.manager.active_session.tunnel = TunnelHandle(
        1, 2, url or closed_port_url(), process=ssh  # type: ignore[arg-type]
    )
    return ssh


def error_code(call: Any, interval: float) -> int:
    return call.late_error()["code"] if interval < 1 else call.status


@every_shape
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
async def test_request_is_sent_again_through_a_new_tunnel(stream, interval, path):
    go = asyncio.Event()
    async with running([go, *OK], sse_keepalive_seconds=interval) as env:
        ssh = cut(env)
        call = env.call(path, {**BODY, "prompt": "hi", "stream": stream})
        await until(lambda: ssh.waits)
        await asyncio.sleep(0.12)
        assert env.backend.n("reconnect") == 0
        ssh.end()
        await until(lambda: env.upstream.requests, 1)
        await asyncio.sleep(0.05)
        assert env.manager.in_flight == 1
        go.set()
        await call.finish()
        assert call.status == 200 and call.plain == b"{}"
        assert call.signals > 0 or interval > 1
        assert len(env.upstream.requests) == 1
        assert [env.backend.n(op) for op in ("reconnect", "create", "stop")] == [1, 1, 0]
        await env.assert_no_leak()


async def test_requests_share_the_new_tunnel():
    async with running(OK) as env:
        ssh = cut(env)
        calls = [env.call(body={**BODY, "stream": n % 2 == 0}) for n in range(5)]
        await until(lambda: ssh.waits == 5)
        ssh.end()
        for call in calls:
            await call.finish(2)
            assert call.status == 200
        assert len(env.upstream.requests) == 5
        assert (env.backend.n("reconnect"), env.backend.n("create")) == (1, 1)
        await env.assert_no_leak()


@every_shape
async def test_request_is_sent_again_only_once(stream, interval):
    async with running(OK, sse_keepalive_seconds=interval) as env:
        original = env.backend.open_tunnel

        async def open_tunnel(*args: Any, **kwargs: Any) -> TunnelHandle:
            handle = await original(*args, **kwargs)
            again = DyingSsh()
            handle.base_url, handle.process = closed_port_url(), again  # type: ignore[assignment]
            asyncio.get_running_loop().call_later(0.05, again.end)
            return handle

        env.backend.open_tunnel = open_tunnel  # type: ignore[method-assign]
        ssh = cut(env)
        call = env.call(body={**BODY, "stream": stream})
        await until(lambda: ssh.waits)
        await asyncio.sleep(0.12)  # the keepalives have started
        ssh.end()
        await call.finish(2)
        assert error_code(call, interval) == 502
        assert (b"Upstream stream error: " if stream else b"Upstream error: ") in call.body
        assert env.backend.n("reconnect") == 1 and env.upstream.requests == []
        await env.assert_no_leak()


@streamed_or_not
@pytest.mark.parametrize("has_process", [True, False])
async def test_living_tunnel_is_left_alone(monkeypatch, stream, has_process):
    monkeypatch.setattr(scheduler, "TUNNEL_EXIT_WAIT_SECONDS", 0.1 if has_process else 30)
    async with running(OK, sse_keepalive_seconds=5) as env:
        ssh = cut(env)
        tunnel = env.manager.active_session.tunnel
        if not has_process:
            tunnel.process = None
        call = env.call(body={**BODY, "stream": stream})
        await call.finish(1)
        assert call.status == 502
        assert env.backend.n("reconnect") == 0 and ssh.signals == 0
        assert env.manager.active_session.tunnel is tunnel
        await env.assert_no_leak()


@streamed_or_not
@pytest.mark.parametrize("reads", [False, True])
async def test_request_that_may_have_arrived_is_not_sent_again(stream, reads):
    connections = 0

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        if reads:
            await reader.readuntil(b"\r\n\r\n")
        ssh.end()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        async with running(OK, sse_keepalive_seconds=5) as env:
            ssh = cut(env, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            call = env.call(body={**BODY, "stream": stream})
            await call.finish()
            assert (call.status, connections, env.backend.n("reconnect")) == (502, 1, 0)
            await env.assert_no_leak()
    finally:
        server.close()


@every_shape
@pytest.mark.parametrize("offline", [False, True])
async def test_request_gets_a_new_gpu_if_the_tunnel_is_lost(retry, stream, interval, offline):
    retry(0, 5)
    async with running(OK, sse_keepalive_seconds=interval) as env:
        ssh = cut(env)
        env.backend.fail["reconnect"] = ColabDriverError("tunnel gone")
        if offline:
            env.backend.fail["create"] = ColabDriverError("offline")
        call = env.call(body={**BODY, "stream": stream})
        await until(lambda: ssh.waits)
        await asyncio.sleep(0.12)
        ssh.end()
        await call.finish()
        assert env.backend.n("create") == 2
        if offline:
            assert error_code(call, interval) == 503 and b"offline" in call.body
        else:
            assert call.status == 200 and call.plain == b"{}"
            assert len(env.upstream.requests) == 1
        await env.assert_no_leak()


@streamed_or_not
@pytest.mark.parametrize("drain", [False, True])
async def test_request_is_not_sent_again_after_a_shutdown(stream, drain):
    async with running(OK, sse_keepalive_seconds=5) as env:
        ssh = cut(env)
        call = env.call(body={**BODY, "stream": stream})
        await until(lambda: ssh.waits)
        if drain:
            env.manager.begin_drain()
        else:
            await within(env.manager.shutdown())
        ssh.end()
        await call.finish(1)
        assert call.status == 503 and b"shut down" in call.body
        await asyncio.sleep(0.1)
        assert (env.backend.n("create"), env.backend.n("reconnect")) == (1, 0)
        await env.assert_no_leak()


@streamed_or_not
async def test_nothing_is_sent_again_for_a_client_that_left(stream):
    async with running(OK, sse_keepalive_seconds=5) as env:
        ssh = cut(env)
        call = env.call(body={**BODY, "stream": stream})
        await until(lambda: ssh.waits)
        call.disconnect.set()
        await call.finish(1)
        await env.assert_no_leak()
        ssh.end()
        await asyncio.sleep(0.1)
        assert env.backend.n("reconnect") == 0 and env.upstream.requests == []
