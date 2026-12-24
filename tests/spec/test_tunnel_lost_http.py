"""What an HTTP client and `/health` see while a dropped tunnel is being handled."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from colab_serve.colab_driver import ColabDriverError
from tests.spec.cancelled_support import (
    CHAT,
    JSON,
    MSG,
    Call,
    Upstream,
    assert_ended_quietly,
    serving,
)
from tests.spec.shutdown_support import eventually, idle_session
from tests.spec.tunnel_lost_support import flaky, lose, retry


async def health(app) -> dict:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return (await asyncio.wait_for(client.get("/health"), 1)).json()


async def finish(call):
    done, _ = await asyncio.wait([call.task], timeout=2)
    assert done, "the request did not finish within 2s"
    assert_ended_quietly(call)


def last_event(body: bytes) -> dict:
    events = [e for e in body.replace(b"\r\n", b"\n").split(b"\n\n") if e.strip()]
    assert events[-1].startswith(b"data:"), events[-1]
    return json.loads(events[-1][len(b"data:"):])


# --------------------------------------------------------------------------- AC-10

FORMS = [
    pytest.param(False, 5, id="plain"),
    pytest.param(True, 5, id="stream-5"),
    pytest.param(True, 0.05, id="stream-0.05"),
]


@pytest.mark.parametrize("new_start_fails", [False, True], ids=["gpu-opens", "gpu-fails"])
@pytest.mark.parametrize("stream,interval", FORMS)
async def test_ac10_the_request_is_answered_by_the_new_gpu_or_its_error(
        monkeypatch, stream, interval, new_start_fails):
    """A request meeting a lost tunnel gets the new GPU's answer, or a 503 if none starts."""
    retry(monkeypatch, 0)
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        await idle_session(m)
        lose(b, m)
        b.hold("stop")
        if new_start_fails:
            b.fail["create"] = ColabDriverError("offline")

        call = Call(app, CHAT, {**MSG, "stream": stream})
        await asyncio.wait_for(b.reached["stop"].wait(), 1)
        seen = await health(app)
        assert seen["runtime_state"] == "stopping"
        assert seen["active_tier"] is None

        await asyncio.sleep(0.2)
        b.gates["stop"].set()
        await finish(call)

        keepalive_expected = stream and interval == 0.05
        if keepalive_expected:
            assert b": keepalive" in call.body
        if not new_start_fails:
            assert call.status == 200
            if stream:
                assert call.body.endswith(b"{}"), call.body
            else:
                assert call.body == b"{}"
            assert up.requests == 1
        elif keepalive_expected:
            assert call.status == 200
            error = last_event(call.body)["error"]
            assert error["code"] == 503
            assert "offline" in error["message"]
        else:
            assert call.status == 503
            assert b"offline" in call.body
        assert m.in_flight == 0


# --------------------------------------------------------------------------- AC-20

@pytest.mark.parametrize("stream,interval", [
    pytest.param(False, 5, id="plain"),
    pytest.param(True, 0.05, id="stream-0.05"),
])
async def test_ac20_a_request_waits_through_the_retries(monkeypatch, stream, interval):
    """During the retries the GPU shows as ready and a stream keeps sending keepalives."""
    retry(monkeypatch, 5, 0.15)
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, sse_keepalive_seconds=interval) as (app, m, b):
        await idle_session(m)
        flaky(b, m, 2)

        call = Call(app, CHAT, {**MSG, "stream": stream})
        await eventually(lambda: b.n("reconnect") == 1, 1, "the first attempt")
        seen = await health(app)
        assert seen["runtime_state"] == "ready"
        assert seen["active_tier"] == "L4"

        await finish(call)
        assert call.status == 200
        assert call.body.endswith(b"{}"), call.body
        assert b.n("create") == 1
        assert up.requests == 1
        if stream:
            assert call.body.count(b": keepalive") >= 3, call.body
