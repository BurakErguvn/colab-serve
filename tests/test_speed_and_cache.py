"""Speed and prompt cache hits: `slots` and `recent_requests` in the status, and the log line.

"AC-n" in a docstring is the acceptance criterion that the test covers.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncIterator

import httpx
import pytest

from colab_serve import server
from colab_serve.scheduler import RuntimeState
from tests.test_cut_streams import content_event, server_log
from tests.test_sse_keepalive import (  # noqa: F401  (the first one is a fixture)
    _clean_environment,
    CHAT,
    DONE,
    E1,
    HEAD,
    Call,
    Env,
    plain_response,
    running,
    until,
)

COMPLETIONS, MESSAGES, RESPONSES = "/v1/completions", "/v1/messages", "/v1/responses"
USER = [{"role": "user", "content": "hi"}]
BODIES = {
    CHAT: {"messages": USER},
    COMPLETIONS: {"prompt": "hi"},
    MESSAGES: {"messages": USER, "max_tokens": 9},
    RESPONSES: {"input": USER},
}
T1 = {
    "cache_n": 11032,
    "prompt_n": 222,
    "prompt_ms": 1000.0,
    "prompt_per_second": 222.0,
    "predicted_n": 101,
    "predicted_ms": 2000.0,
    "predicted_per_second": 50.0,
}
T2 = {
    "cache_n": 0,
    "prompt_n": 1000,
    "prompt_ms": 3000.0,
    "prompt_per_second": 1000 / 3,
    "predicted_n": 301,
    "predicted_ms": 10000.0,
    "predicted_per_second": 30.0,
}
SUMMARY_T1 = {
    "count": 1,
    "tokens_per_second": 50.0,
    "prompt_tokens_per_second": 222.0,
    "cache_hit_percent": 98.0,
}
KEYS = [
    "id",
    "busy",
    "context_tokens",
    "cached_tokens",
    "processed_tokens",
    "generated_tokens",
    "tokens_per_second",
]


def event(**data: Any) -> bytes:
    return b"data: " + json.dumps(data).encode() + b"\n\n"


def reply(data: Any, status: int = 200) -> list[Any]:
    return [plain_response(status, json.dumps(data).encode())]


def slot(slot_id: int = 0, task: Any = 7, generated: Any = 100, **more: Any) -> dict[str, Any]:
    return {
        "id": slot_id,
        "id_task": task,
        "is_processing": True,
        "n_prompt_tokens": 12000,
        "n_prompt_tokens_cache": 11032,
        "n_prompt_tokens_processed": 222,
        "params": {"generation_prompt": "SECRET"},
        "prompt": "SECRET",
        "next_token": [{"has_next_token": True, "n_decoded": generated}],
        **more,
    }


class Slots:
    """What the upstream answers to GET /slots."""

    def __init__(self) -> None:
        self.steps: list[Any] = reply([slot()])
        self.asked = 0


class ReadHead:
    """The upstream's side of a connection whose head was read already."""

    def __init__(self, reader: asyncio.StreamReader, head: bytes) -> None:
        self._reader, self._head = reader, head

    async def readuntil(self, _: bytes) -> bytes:
        return self._head

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reader, name)


@asynccontextmanager
async def serving(steps: Any = (), **settings: Any) -> AsyncIterator[tuple[Env, Slots]]:
    async with running(steps, **({"sse_keepalive_seconds": 5} | settings)) as env:
        slots, answer = Slots(), env.upstream.answer

        async def answer_all(reader: Any, writer: Any) -> None:
            head = await reader.readuntil(b"\r\n\r\n")
            if not head.startswith(b"GET /slots "):
                return await answer(ReadHead(reader, head), writer)
            assert b"\r\nconnection: close\r\n" in head.lower()  # not shared with requests
            slots.asked += 1
            for step in slots.steps:
                if isinstance(step, asyncio.Event):
                    await step.wait()
                else:
                    writer.write(step)

        env.upstream.answer = answer_all
        yield env, slots


async def get(env: Env, path: str = "/admin/status") -> httpx.Response:
    transport = httpx.ASGITransport(app=env.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(path)
    assert response.status_code == 200
    return response


async def gpu(env: Env) -> Any:
    return (await get(env)).json()["active_session"]


async def ask(env: Env, steps: list[Any], stream: bool = False, path: str = CHAT) -> bytes:
    """Send one request that the upstream answers with these steps."""
    env.upstream.steps = steps
    call = env.call(path, {**BODIES[path], "stream": stream})
    await call.finish()
    await env.assert_no_leak()
    return call.body


def recent(env: Env) -> Any:
    return env.manager.get_status()["active_session"]["recent_requests"]


@pytest.fixture
def finished(caplog):
    """The log lines about finished requests."""
    caplog.set_level("INFO", logger="colab_serve.server")
    return lambda: [x for x in server_log(caplog, 20) if x.startswith("Request finished")]


# --- Slots ----------------------------------------------------------------------------------


async def test_fields_of_the_slots():
    """AC-1"""
    async with serving(warm=False) as (env, slots):
        assert await gpu(env) is None
        assert slots.asked == 0

    async with serving() as (env, slots):
        slots.steps = reply(
            [
                slot(),
                slot(1, is_processing=False),
                {"id": 2, "is_processing": False},
                slot(3, next_token={"n_decoded": 5}),
                slot(4, next_token=[], n_prompt_tokens="x"),
                slot(5, True, -1, n_prompt_tokens=True, n_prompt_tokens_cache=-1),
                slot(6, generated=1, n_prompt_tokens=float("nan"), n_prompt_tokens_cache=1e999),
            ]
        )
        response = await get(env)
        found = response.json()["active_session"]["slots"]
        assert all(list(item) == KEYS for item in found)
        assert [list(item.values()) for item in found] == [
            [0, True, 12000, 11032, 222, 100, None],
            [1, False, None, None, None, None, None],
            [2, False, None, None, None, None, None],
            [3, True, 12000, 11032, 222, 5, None],
            [4, True, None, 11032, 222, None, None],
            [5, True, None, None, 222, None, None],
            [6, True, None, None, 222, 1, None],
        ]
        assert "SECRET" not in response.text
        assert "slots" not in env.manager.get_status()["active_session"]
        health = (await get(env, "/health")).text
        assert "slots" not in health and "recent_requests" not in health
        assert slots.asked == 1


async def test_speed_of_a_slot(monkeypatch):
    """AC-2"""
    monkeypatch.setattr(server, "SLOTS_CACHE_SECONDS", 0.0)
    async with serving() as (env, slots):

        async def speeds(*states: tuple[Any, int]) -> tuple[float, list[Any], float]:
            slots.steps = reply([slot(n, *state) for n, state in enumerate(states)])
            begin = time.monotonic()
            found = (await gpu(env))["slots"]
            return begin, [item["tokens_per_second"] for item in found], time.monotonic()

        t0, first, t1 = await speeds((7, 100), (8, 0), (9, 500), (None, 5))
        assert first == [None] * 4
        await asyncio.sleep(0.2)
        slots.steps = reply({})
        assert (await gpu(env))["slots"] is None  # a failure does not end the measurement
        await asyncio.sleep(0.1)
        t2, second, t3 = await speeds((7, 130), (8, 40), (10, 900), (None, 9))
        assert 30 / (t3 - t0) - 0.1 <= second[0] <= 30 / (t2 - t1) + 0.1
        assert second[1:] == [None] * 3
        _, third, _ = await speeds((7, 20), (8, 4000), (10, 900), (None, 9))
        assert third[0] is None and third[1] > 0 and third[2:] == [0, None]


async def test_result_is_shared_and_used_again(monkeypatch):
    """AC-3"""
    monkeypatch.setattr(server, "SLOTS_CACHE_SECONDS", 60.0)
    async with serving() as (env, slots):
        go = asyncio.Event()
        slots.steps = [go, *slots.steps]
        first, *others = [asyncio.create_task(gpu(env)) for _ in range(5)]
        await until(lambda: slots.asked)
        first.cancel()  # must not take the request away from the others
        await asyncio.sleep(0.05)
        go.set()
        results = [active["slots"] for active in await asyncio.gather(*others)]
        assert results[0][0]["generated_tokens"] == 100 and results == results[:1] * 4
        assert (await gpu(env))["slots"] == results[0]
        assert slots.asked == 1
        monkeypatch.setattr(server, "SLOTS_CACHE_SECONDS", 0.0)
        await gpu(env)
        assert slots.asked == 2


@pytest.mark.parametrize(
    "steps",
    [
        reply([slot()], status=501),
        [plain_response(200, b"ok")],
        reply({}),
        reply([1]),
        [],
        "never",
        "dead tunnel",
    ],
    ids=str,
)
async def test_slots_that_cannot_be_read(monkeypatch, steps):
    """AC-4"""
    monkeypatch.setattr(server, "SLOTS_TIMEOUT_SECONDS", 0.3)
    async with serving() as (env, slots):
        slots.steps = [asyncio.Event()] if steps == "never" else steps
        if steps == "dead tunnel":
            env.manager.active_session.tunnel.process = SimpleNamespace(returncode=1)
        active = await asyncio.wait_for(gpu(env), 2)
        assert active["slots"] is None and active["tier"] == "L4"
        assert env.manager.state == RuntimeState.READY
        assert env.backend.n("reconnect") == 0
        assert slots.asked == (steps != "dead tunnel")
        await gpu(env)
        assert slots.asked <= 1  # a failure is kept as well


async def test_polling_does_not_keep_the_gpu(monkeypatch):
    """AC-5"""
    monkeypatch.setattr(server, "SLOTS_CACHE_SECONDS", 0.0)
    async with serving(idle_timeout_seconds=0.5) as (env, slots):
        deadline = time.monotonic() + 5
        while env.manager.state != RuntimeState.STOPPED:
            assert time.monotonic() < deadline
            await gpu(env)
            assert env.manager.in_flight == 0
            await asyncio.sleep(0.02)
        assert slots.asked >= 2


async def test_session_changes_while_asking():
    """AC-6"""
    async with serving() as (env, slots):
        await ask(env, reply({"timings": T1}))
        go = asyncio.Event()
        slots.steps = [go, *slots.steps]
        old_name = env.manager.active_session.session_name
        query = asyncio.create_task(gpu(env))
        await until(lambda: slots.asked)
        await asyncio.wait_for(env.manager.shutdown(), 2)
        await env.manager.prewarm(agents=1, context=1024)
        go.set()
        active = await query
        assert active["session_name"] != old_name
        assert (active["slots"], active["recent_requests"]) == (None, None)
        assert (await gpu(env))["slots"][0]["generated_tokens"] == 100
        assert slots.asked == 2  # the kept result of the old session is not used


# --- Measurements of the answers ------------------------------------------------------------


async def test_late_answer_of_an_old_session(finished):
    """AC-6"""
    go = asyncio.Event()
    async with serving([HEAD, E1, go, event(timings=T1) + DONE]) as (env, _):
        call = env.call()
        await until(lambda: call.body == E1)
        await env.manager.shutdown()
        await env.manager.prewarm(agents=1, context=1024)
        go.set()
        await call.finish()
        await env.assert_no_leak()
        assert call.body == E1 + event(timings=T1) + DONE
        assert recent(env) is None and len(finished()) == 1
        await ask(env, reply({"timings": T2}))
        assert (recent(env)["count"], recent(env)["tokens_per_second"]) == (1, 30.0)


@pytest.mark.parametrize("path", BODIES)
async def test_measurements_and_summary(path, finished):
    """AC-7, AC-13"""
    async with serving() as (env, _):
        assert recent(env) is None
        answer = {"choices": [], "timings": T1}
        assert await ask(env, reply(answer), path=path) == json.dumps(answer).encode()
        assert recent(env) == SUMMARY_T1

        last = event(choices=[], timings=T2)
        steps = [HEAD, E1 + last[:9], 0.05, last[9:-1], 0.05, last[-1:] + DONE]
        body = await ask(env, steps, stream=True, path=path)
        # The tail of /v1/responses is an error event, because this stream has no end of its own.
        assert body.startswith(E1 + last + DONE)
        assert recent(env) == {
            "count": 2,
            "tokens_per_second": 33.3,
            "prompt_tokens_per_second": 305.5,
            "cache_hit_percent": 90.0,
        }
    first, second = finished()
    seconds = r" first_token=\d+\.\ds"
    line = "Request finished: generated=101 speed=50.0 tok/s prompt=11254 cached=98%"
    assert re.fullmatch(re.escape(line) + seconds, first)
    line = "Request finished: generated=301 speed=30.0 tok/s prompt=1000 cached=0%"
    assert re.fullmatch(re.escape(line) + seconds, second)


async def test_last_event_and_last_twenty_answers():
    """AC-8"""
    async with serving() as (env, _):
        steps = [
            HEAD,
            event(timings=T2),
            b"event: message_delta\r\n" + event(timings=T1).replace(b"\n", b"\r\n"),
            event(choices=[{"delta": {"timings": T2}}]),
            event(timings={**T2, "cache_n": None}),
            event(type="message_stop"),
        ]
        assert await ask(env, steps, stream=True) == b"".join(steps[1:])
        assert recent(env) == SUMMARY_T1
        for _ in range(20):
            await ask(env, reply({"timings": T2}))
        assert recent(env)["count"] == 20
        assert recent(env)["tokens_per_second"] == 30.0
        assert recent(env)["cache_hit_percent"] == 0.0


async def test_zeros(finished):
    """AC-9"""
    names = ("cache_n", "prompt_n", "prompt_ms", "predicted_ms", "predicted_per_second")
    async with serving() as (env, _):
        await ask(env, reply({"timings": T1 | dict.fromkeys(names, 0)}))
        assert recent(env) == dict.fromkeys(SUMMARY_T1) | {"count": 1}
        assert "prompt=0 cached=0%" in finished()[0]


@pytest.mark.parametrize(
    "answer",
    [
        {"choices": []},
        {"timings": None},
        {"timings": "cache_n"},
        {"timings": {"cache_n": 1}},
        {"timings": T1 | {"prompt_n": "5"}},
        {"timings": T1 | {"prompt_n": True}},
        {"timings": T1 | {"predicted_ms": -1}},
        {"timings": T1 | {"predicted_ms": float("nan")}},
        {"timings": T1 | {"predicted_ms": float("inf")}},
        {"timings": T1 | {"predicted_ms": 10**400}},
        {"choices": [{"message": {"content": json.dumps({"timings": T1})}}]},
        [1, {"timings": T1}],
    ],
)
async def test_answers_that_do_not_count(answer, finished):
    """AC-10"""
    async with serving() as (env, _):
        assert await ask(env, reply(answer)) == json.dumps(answer).encode()
        streamed = b"data: " + json.dumps(answer).encode() + b"\n\n"
        assert await ask(env, [HEAD, streamed], stream=True) == streamed
        assert recent(env) is None and finished() == []
        await get(env)  # still valid JSON


async def test_errors_and_broken_events_do_not_count(finished):
    """AC-10"""
    text = content_event(json.dumps({"timings": T1}))
    broken = b'data: {"timings": oops\n\n'
    deep = b'data: {"timings": ' + b"[" * 200_000 + b"\n\n"
    async with serving() as (env, _):
        for stream in (False, True):
            body = await ask(env, reply({"timings": T1}, status=500), stream)
            assert body == json.dumps({"timings": T1}).encode()
        assert await ask(env, [HEAD, text, broken, deep, DONE], True) == text + broken + deep + DONE
        assert recent(env) is None and finished() == []


@pytest.mark.parametrize("measured", [True, False])
async def test_client_that_leaves(measured, finished):
    """AC-11"""
    first = event(timings=T1) if measured else E1
    async with serving([HEAD, first, asyncio.Event()]) as (env, _):
        call: Call = env.call()
        await until(lambda: call.body == first)
        call.disconnect.set()
        await call.finish()
        await env.assert_no_leak()
        assert recent(env) == (SUMMARY_T1 if measured else None)
        assert len(finished()) == measured


async def test_first_token_includes_the_start_of_the_gpu(finished):
    """AC-12"""
    async with serving([0.5, *reply({"timings": T1 | {"predicted_ms": 200}})], warm=False) as (
        env,
        _,
    ):
        call = env.call(CHAT, BODIES[CHAT])
        begin = time.monotonic()
        env.start_gpu(after=0.5)
        await call.finish()
        total = time.monotonic() - begin
    found = re.search(r"first_token=(\d+\.\d)s", finished()[0])
    assert found and 0.75 <= float(found[1]) <= total - 0.15


def test_events_split_anywhere():
    """D-8"""
    stream = E1 + event(timings=T1) + event(choices=[]) + DONE
    for position in range(len(stream)):
        reader = server._TimingsReader()
        reader.feed(stream[:position])
        reader.feed(stream[position:])
        assert reader.timings == T1


def test_timings_after_an_event_that_is_too_long():
    """D-8"""
    reader = server._TimingsReader()
    reader.feed(b'data: {"timings": "')
    for _ in range(3):
        reader.feed(b"x" * server._MAX_EVENT_BYTES)
        assert len(reader._partial) < 2 * server._MAX_EVENT_BYTES
    reader.feed(b'"}\n\n' + event(timings=T1))
    assert reader.timings == T1
