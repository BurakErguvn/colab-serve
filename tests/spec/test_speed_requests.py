"""Speed and prompt cache hits of finished requests: the summary and the log line.

"ac<n>" in a test name is the acceptance criterion that the test covers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time

import pytest

from tests.spec.cancelled_support import BODIES, CHAT, COMPLETIONS, HEAD, Call
from tests.spec.shutdown_support import eventually, idle_session
from tests.spec.speed_support import (
    DONE,
    MESSAGES,
    RESPONSES,
    T1,
    T2,
    TEXT,
    WAIT,
    Model,
    ask,
    event,
    finished_lines,
    gpu,
    recent,
    reply,
    running,
)

LINE = (r"Request finished: generated=\d+ speed=\d+\.\d tok/s prompt=\d+ cached=\d+% "
        r"first_token=\d+\.\ds")


@pytest.fixture(autouse=True)
def _info_log(caplog):
    caplog.set_level(logging.INFO, logger="colab_serve.server")


def summary(count, speed, prompt_speed, cache_hit):
    return {"count": count, "tokens_per_second": speed,
            "prompt_tokens_per_second": prompt_speed, "cache_hit_percent": cache_hit}


def split_stream() -> tuple[list, bytes]:
    """A stream whose last event, the one with `T2`, arrives in three pieces."""
    last = event(choices=[], timings=T2)
    steps = [HEAD, TEXT + last[:9], 0.05, last[9:-1], 0.05, last[-1:] + DONE]
    return steps, TEXT + last + DONE


# --- AC-6: an answer that ends after its session ---------------------------------------------


async def test_ac6_a_late_answer_of_a_closed_session_is_not_counted_for_the_next_one(caplog):
    """A measurement belongs to the session that answered the request; it is still logged."""
    last = event(timings=T1) + DONE
    up = Model(HEAD, TEXT, WAIT, last)
    async with running(up) as (app, m, b):
        await idle_session(m)
        old_name = m.get_status()["active_session"]["session_name"]
        call = Call(app, CHAT, {**BODIES[CHAT], "stream": True})
        await eventually(lambda: TEXT in call.body, timeout=5, what="the text at the client")

        await asyncio.wait_for(m.shutdown(), 10)  # it may wait for the drain timeout
        await idle_session(m)
        assert m.get_status()["active_session"]["session_name"] != old_name

        up.go.set()
        await asyncio.wait_for(call.task, 5)
        assert call.status == 200
        assert call.body == TEXT + last
        await eventually(lambda: m.get_status()["in_flight"] == 0, timeout=5,
                         what="no request in flight")
        assert recent(m) is None
        assert len(finished_lines(caplog)) == 1

        up.answer = reply({"timings": T2})
        await ask(app, False)
        assert recent(m) == summary(1, 30.0, 333.3, 0.0)


# --- AC-7: measurement and summary ----------------------------------------------------------


@pytest.mark.parametrize("path", [CHAT, COMPLETIONS])
async def test_ac7_plain_and_streamed_answers_are_measured_and_logged(path, caplog):
    """Each answer with timings adds one weighted record and one log line."""
    plain = {"choices": [], "timings": T1}
    up = Model(*reply(plain))
    async with running(up) as (app, m, b):
        await idle_session(m)
        assert recent(m) is None

        call = await ask(app, False, path)
        assert call.status == 200
        assert call.body == json.dumps(plain).encode()
        assert recent(m) == summary(1, 50.0, 222.0, 98.0)

        up.answer, body = split_stream()
        call = await ask(app, True, path)
        assert call.status == 200
        assert call.body == body
        assert recent(m) == summary(2, 33.3, 305.5, 90.0)
        assert (await gpu(app))["recent_requests"] == summary(2, 33.3, 305.5, 90.0)

        lines = finished_lines(caplog)
        assert [line.split(" first_token=")[0] for line in lines] == [
            "Request finished: generated=101 speed=50.0 tok/s prompt=11254 cached=98%",
            "Request finished: generated=301 speed=30.0 tok/s prompt=1000 cached=0%",
        ]
        for line in lines:
            assert re.fullmatch(LINE, line), line


# --- AC-8: the last event and the window ----------------------------------------------------


async def test_ac8_the_last_top_level_timings_count_and_only_twenty_are_kept():
    """A stream counts once, by its last valid `timings`; the summary covers 20 requests."""
    parts = [
        event(timings=T2),
        b"event: message_delta\n" + event(type="message_delta", timings=T1),
        event(choices=[{"delta": {"timings": T2}}]),
        event(type="message_stop"),
    ]
    up = Model(HEAD, *parts)
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, True)
        assert call.status == 200
        assert call.body.startswith(b"".join(parts))
        assert recent(m)["count"] == 1
        assert recent(m)["tokens_per_second"] == 50.0

        up.answer = reply({"timings": T2})
        for _ in range(20):
            await ask(app, False)
        assert recent(m) == summary(20, 30.0, 333.3, 0.0)


# --- AC-9: zeros ----------------------------------------------------------------------------


async def test_ac9_zero_denominators_give_null_fields(caplog):
    """A summary field with a zero denominator is null, and an empty prompt is 0% cached."""
    zeros = dict(T1, cache_n=0, prompt_n=0, prompt_ms=0, predicted_ms=0, predicted_per_second=0)
    up = Model(*reply({"timings": zeros}))
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, False)
        assert call.status == 200
        assert recent(m) == summary(1, None, None, None)
        lines = finished_lines(caplog)
        assert len(lines) == 1
        assert " prompt=0 cached=0% " in lines[0]
        assert re.fullmatch(LINE, lines[0]), lines[0]


# --- AC-10: what is not counted -------------------------------------------------------------


@pytest.mark.parametrize(
    "data, status",
    [
        ({"choices": []}, 200),
        ({"choices": [], "timings": None}, 200),
        ({"timings": {"cache_n": 5}}, 200),
        ({"timings": dict(T1, prompt_n="5")}, 200),
        ({"timings": dict(T1, predicted_ms=-1)}, 200),
        ({"choices": [{"message": {"content": json.dumps({"timings": T1})}}]}, 200),
        ([1, {"timings": T1}], 200),
        ({"timings": T1}, 500),
    ],
    ids=["missing", "null", "only-cache_n", "string-value", "negative-value",
         "inside-the-answer-text", "body-is-a-list", "error-status"],
)
async def test_ac10_a_plain_answer_without_valid_timings_is_not_counted(data, status, caplog):
    """Only a top-level `timings` with seven non-negative numbers below status 400 counts."""
    up = Model(*reply(data, f"{status} X"))
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, False)
        assert call.status == status
        assert call.body == json.dumps(data).encode()
        assert recent(m) is None
        assert finished_lines(caplog) == []


@pytest.mark.parametrize(
    "last",
    [
        event(choices=[{"delta": {"content": json.dumps({"timings": T1})}}]),
        b'data: {"timings": oops\n\n',
    ],
    ids=["inside-the-answer-text", "broken-json"],
)
async def test_ac10_a_stream_without_valid_timings_is_not_counted(last, caplog):
    """Text that mentions timings and broken events pass through and are not counted."""
    up = Model(HEAD, last, DONE)
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, True)
        assert call.status == 200
        assert call.body == last + DONE
        assert recent(m) is None
        assert finished_lines(caplog) == []


# --- AC-11: a client that leaves ------------------------------------------------------------


@pytest.mark.parametrize(
    "sent, counted", [(event(timings=T1), 1), (TEXT, 0)],
    ids=["after-the-last-event", "before-any-timings"],
)
async def test_ac11_a_client_that_leaves_is_counted_only_after_the_timings(sent, counted, caplog):
    """A request is counted once when the GPU connection ends, if its timings had arrived."""
    up = Model(HEAD, sent, WAIT)
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = Call(app, CHAT, {**BODIES[CHAT], "stream": True})
        await eventually(lambda: sent in call.body, timeout=5, what="the event at the client")
        call.gone.set()
        done, _ = await asyncio.wait({call.task}, timeout=5)
        assert done, "the request did not end after the client left"
        await eventually(lambda: m.get_status()["in_flight"] == 0, timeout=5,
                         what="no request in flight")
        if counted:
            assert recent(m)["count"] == counted
        else:
            assert recent(m) is None
        assert len(finished_lines(caplog)) == counted


# --- AC-12: time to the first token ---------------------------------------------------------


async def test_ac12_first_token_includes_the_start_of_the_gpu(caplog):
    """`first_token` is the time since the request arrived, without the generation time."""
    up = Model(0.5, *reply({"timings": dict(T1, predicted_ms=200.0)}))
    async with running(up) as (app, m, b):
        b.hold("bootstrap")
        started = time.monotonic()
        call = Call(app, CHAT, {**BODIES[CHAT], "stream": False})
        await asyncio.wait_for(b.reached["bootstrap"].wait(), 5)
        await asyncio.sleep(0.5)
        b.gates["bootstrap"].set()
        await asyncio.wait_for(call.task, 5)
        total = time.monotonic() - started
        assert call.status == 200
        lines = finished_lines(caplog)
        assert len(lines) == 1
        first_token = float(re.search(r"first_token=(\d+\.\d)s", lines[0])[1])
        assert 0.75 <= first_token <= total - 0.15


# --- AC-13: the endpoints for Claude Code and Codex -----------------------------------------


@pytest.mark.parametrize("path", [MESSAGES, RESPONSES])
async def test_ac13_a_stream_of_the_other_protocols_is_measured(path, caplog):
    """`/v1/messages` and `/v1/responses` streams add a record like chat streams do."""
    steps, body = split_stream()
    up = Model(*steps)
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, True, path)
        assert call.status == 200
        assert call.body == body
        assert recent(m) == summary(1, 30.0, 333.3, 0.0)
        assert [line.split(" first_token=")[0] for line in finished_lines(caplog)] == [
            "Request finished: generated=301 speed=30.0 tok/s prompt=1000 cached=0%"
        ]


async def test_ac13_a_plain_messages_answer_is_measured(caplog):
    """A `/v1/messages` answer that is not streamed adds a record too."""
    plain = {"type": "message", "content": [], "timings": T1}
    up = Model(*reply(plain))
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, False, MESSAGES)
        assert call.status == 200
        assert call.body == json.dumps(plain).encode()
        assert recent(m) == summary(1, 50.0, 222.0, 98.0)
        assert len(finished_lines(caplog)) == 1


async def test_ac13_a_plain_responses_answer_is_not_counted(caplog):
    """llama-server sends no timings with a `/v1/responses` answer that is not streamed."""
    plain = {"object": "response", "output": []}
    up = Model(*reply(plain))
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, False, RESPONSES)
        assert call.status == 200
        assert call.body == json.dumps(plain).encode()
        assert recent(m) is None
        assert finished_lines(caplog) == []


async def test_ac13_a_plain_responses_answer_with_timings_is_counted(caplog):
    """The endpoint has no exception: timings in a plain `/v1/responses` answer are counted."""
    plain = {"object": "response", "output": [], "timings": T1}
    up = Model(*reply(plain))
    async with running(up) as (app, m, b):
        await idle_session(m)
        call = await ask(app, False, RESPONSES)
        assert call.status == 200
        assert call.body == json.dumps(plain).encode()
        assert recent(m) == summary(1, 50.0, 222.0, 98.0)
        assert len(finished_lines(caplog)) == 1
