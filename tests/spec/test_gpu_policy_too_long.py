"""Requests that are too long for the model.

A prompt that certainly fits no GPU is refused at once; in any other case the
model server decides and its answer is passed on.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import (
    CHAT,
    COMPLETIONS,
    JSON,
    Call,
    Upstream,
    queued,
    serving,
    track,
)
from tests.spec.gpu_policy_support import (
    BODY,
    REFUSAL,
    TOO_LONG,
    K,
    chat,
    completion,
    finished,
    lease,
    release,
    table,
)
from tests.spec.shutdown_support import eventually

REFUSED, ALLOWED = 113869, 113868  # prompt estimates on both sides of the limit for 64K slots

REQUESTS = [
    pytest.param(path, build, stream, id=f"{build.__name__}-{'stream' if stream else 'plain'}")
    for path, build in ((CHAT, chat), (COMPLETIONS, completion))
    for stream in (False, True)
]
TABLES = [
    pytest.param({}, id="preset"),
    pytest.param({"gpu_tiers": table(T4=40 * K, L4=64 * K)}, id="with-a-smaller-slot"),
]


def request_body(build, prompt, stream):
    return build(prompt, stream=True) if stream else build(prompt)


def content_type(call) -> bytes:
    start = next(m for m in call.sent if m["type"] == "http.response.start")
    return dict(start["headers"])[b"content-type"]


def assert_refused(call, prompt, slot=65536) -> None:
    assert call.status == 400
    assert content_type(call).startswith(b"application/json")
    error = json.loads(call.body)["error"]
    assert error["code"] == 400
    assert error["type"] == "exceed_context_size_error"
    assert error["n_prompt_tokens"] == prompt
    assert error["n_ctx"] == slot
    for text in ("exceeds the available context size", str(prompt), str(slot)):
        assert text in error["message"]


# --------------------------------------------------------------------------- AC-18

@pytest.mark.parametrize("options", TABLES)
@pytest.mark.parametrize("path, build, stream", REQUESTS)
async def test_ac18_certainly_too_long_request_is_refused_without_a_gpu(
        options, path, build, stream):
    """A request needing more than twice the largest slot gets a 400 and starts nothing."""
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, **options) as (app, m, b):
        call = Call(app, path, request_body(build, REFUSED, stream))
        await finished(call)
        assert_refused(call, REFUSED)
        assert b.calls == []
        assert queued(m) == 0
        assert up.requests == 0


@pytest.mark.parametrize("options", TABLES)
@pytest.mark.parametrize("path, build, stream", REQUESTS)
async def test_ac18_request_at_the_limit_reaches_the_model(options, path, build, stream):
    """A request needing at most twice the largest slot is left to the model server."""
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, **options) as (app, m, b):
        Call(app, path, request_body(build, ALLOWED, stream))
        await eventually(lambda: up.requests == 1, 1, "the upstream request")
        assert b.n("create") == 1


async def test_ac18_the_limit_follows_the_largest_configured_slot():
    """With a larger largest slot the limit and the reported slot size grow with it."""
    up = Upstream(rest=JSON)
    up.go.set()
    async with serving(up, gpu_tiers=table(L4=128 * K)) as (app, m, b):
        call = Call(app, CHAT, chat(231834))
        await finished(call)
        assert_refused(call, 231834, 131072)
        assert b.calls == []

        Call(app, CHAT, chat(231833))
        await eventually(lambda: up.requests == 1, 1, "the upstream request")


# --------------------------------------------------------------------------- AC-19

@pytest.mark.parametrize("path, build, stream", REQUESTS)
async def test_ac19_refused_while_the_gpu_is_ready(path, build, stream):
    """A running GPU does not get the refused request and no lease is taken for it."""
    up = Upstream(rest=JSON)
    async with serving(up) as (app, m, b):
        held = await lease(m)
        assert m.state == RuntimeState.READY
        call = Call(app, path, request_body(build, REFUSED, stream))
        await finished(call)
        assert_refused(call, REFUSED)
        assert up.requests == 0
        assert m.in_flight == 1
        assert queued(m) == 0
        assert b.n("stop") == 0
        await release(held)


@pytest.mark.parametrize("path, build, stream", REQUESTS)
async def test_ac19_refused_while_the_gpu_is_starting(path, build, stream):
    """The refusal does not wait for a GPU that is still starting."""
    up = Upstream(rest=JSON)
    async with serving(up) as (app, m, b):
        b.hold("bootstrap")
        waiting = track(m.acquire())
        await asyncio.wait_for(b.reached["bootstrap"].wait(), 1)
        assert m.state == RuntimeState.STARTING

        call = Call(app, path, request_body(build, REFUSED, stream))
        await finished(call)
        assert_refused(call, REFUSED)
        assert up.requests == 0
        assert m.in_flight == 0
        assert queued(m) == 1
        assert b.n("stop") == 0

        b.gates["bootstrap"].set()
        await release(await asyncio.wait_for(waiting, 1))


async def test_ac19_the_api_key_is_checked_first():
    """Without the API key a too long request gets a 401, not the length error."""
    async with serving(Upstream(), api_key="secret") as (app, m, b):
        call = Call(app, CHAT, chat(REFUSED))
        await finished(call)
        assert call.status == 401
        assert b.calls == []


# --------------------------------------------------------------------------- AC-20

LONG = 60000  # needs 71218, more than a slot but within twice its size


async def assert_gpu_kept(m, b) -> None:
    await eventually(lambda: m.in_flight == 0, 1, "a released lease")
    assert m.state == RuntimeState.READY
    assert b.n("create") == 1
    assert b.n("stop") == 0


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("running", [False, True], ids=["gpu-off", "gpu-ready"])
async def test_ac20_model_server_refusal_is_passed_on(running, stream):
    """The model server's 400 reaches the client unchanged and the GPU keeps running."""
    up = Upstream(rest=REFUSAL)
    up.go.set()
    async with serving(up, sse_keepalive_seconds=5) as (app, m, b):
        if running:
            await release(await lease(m))
        call = Call(app, CHAT, request_body(chat, LONG, stream))
        await finished(call)
        assert call.status == 400
        assert call.body == BODY
        assert up.requests == 1
        await assert_gpu_kept(m, b)


@pytest.mark.parametrize("running", [False, True], ids=["gpu-off", "gpu-ready"])
async def test_ac20_refusal_after_a_keepalive_is_an_error_event(running):
    """Once the stream has begun, the model server's refusal ends it as an error event."""
    up = Upstream(rest=REFUSAL)
    async with serving(up, sse_keepalive_seconds=0.05) as (app, m, b):
        if running:
            await release(await lease(m))
        call = Call(app, CHAT, chat(LONG, stream=True))
        await eventually(lambda: up.requests == 1, 1, "the upstream request")
        await asyncio.sleep(0.3)
        up.go.set()
        await finished(call)

        assert call.status == 200
        text = call.body.replace(b"\r\n", b"\n")
        assert b": keepalive" in text
        events = [block for block in text.split(b"\n\n") if block.strip()]
        assert events[-1].startswith(b"data:"), events[-1]
        error = json.loads(events[-1][len(b"data:"):])["error"]
        assert error["code"] == 400
        assert error["message"] == "400 " + TOO_LONG["error"]["message"]
        assert error["type"] == "exceed_context_size_error"
        await assert_gpu_kept(m, b)
