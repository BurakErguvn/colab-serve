"""What the slots of the GPU are doing, as `GET /admin/status` reports it.

"ac<n>" in a test name is the acceptance criterion that the test covers.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from colab_serve import server
from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import track
from tests.spec.shutdown_support import DeadProcess, idle_session
from tests.spec.speed_support import (
    T1,
    Model,
    ask,
    get,
    gpu,
    recent,
    reply,
    running,
    slot,
)


def entry(id, busy, context=None, cached=None, processed=None, generated=None, speed=None):
    return {"id": id, "busy": busy, "context_tokens": context, "cached_tokens": cached,
            "processed_tokens": processed, "generated_tokens": generated,
            "tokens_per_second": speed}


def keys_of(value) -> set[str]:
    """Every object key anywhere in a JSON value."""
    if isinstance(value, dict):
        return set(value).union(*(keys_of(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(keys_of(v) for v in value))
    return set()


# --- AC-1: fields ---------------------------------------------------------------------------


async def test_ac1_slots_have_exactly_the_documented_fields_and_no_text_of_the_gpu():
    """Only seven fields per slot are copied; idle slots and unusable values are null."""
    up = Model()
    async with running(up) as (app, m, b):
        assert await gpu(app) is None
        assert up.asked == 0

        await idle_session(m)
        up.slots = reply([
            slot(),
            slot(id=1, busy=False),
            {"id": 2, "is_processing": False},
            slot(id=3, next_token={"n_decoded": 5}),
            slot(id=4, next_token=[], n_prompt_tokens="x"),
        ])
        response = await get(app, "/admin/status")
        assert response.status_code == 200
        slots = response.json()["active_session"]["slots"]
        assert slots == [
            entry(0, True, 12000, 11032, 222, 100),
            entry(1, False),
            entry(2, False),
            entry(3, True, 12000, 11032, 222, 5),
            entry(4, True, None, 11032, 222, None),
        ]
        assert [s["busy"] for s in slots] == [True, False, False, True, True]
        assert all(type(s["busy"]) is bool for s in slots)
        assert "SECRET" not in response.text

        assert "slots" not in m.get_status()["active_session"]
        health = await get(app, "/health")
        assert health.status_code == 200
        assert not {"slots", "recent_requests"} & keys_of(health.json())
        assert up.asked == 1


async def test_ac1_negative_counts_are_reported_as_null():
    """A negative number from the GPU is not a usable value."""
    up = Model()
    async with running(up) as (app, m, b):
        await idle_session(m)
        up.slots = reply([slot(n_prompt_tokens=-1, n_prompt_tokens_cache=-1,
                               n_prompt_tokens_processed=-1, generated=-1)])
        assert (await gpu(app))["slots"] == [entry(0, True)]


# --- AC-2: speed of a slot ------------------------------------------------------------------


def reading(*tasks_and_counts):
    return reply([slot(id=i, task=task, generated=generated)
                  for i, (task, generated) in enumerate(tasks_and_counts)])


async def test_ac2_speed_is_computed_from_two_readings_of_the_same_task(monkeypatch):
    """A slot speed needs the same task, a previous count above zero and no decrease."""
    monkeypatch.setattr(server, "SLOTS_CACHE_SECONDS", 0.2)
    up = Model()
    async with running(up) as (app, m, b):
        await idle_session(m)

        up.slots = reading((7, 100), (8, 0), (9, 500))
        t0 = time.monotonic()
        first = (await gpu(app))["slots"]
        t1 = time.monotonic()
        assert [s["tokens_per_second"] for s in first] == [None, None, None]

        await asyncio.sleep(0.4)
        up.slots = reading((7, 130), (8, 40), (10, 900))
        t2 = time.monotonic()
        second = (await gpu(app))["slots"]
        t3 = time.monotonic()
        speed = second[0]["tokens_per_second"]
        assert speed is not None
        assert 30 / (t3 - t0) - 0.1 <= speed <= 30 / (t2 - t1) + 0.1
        assert speed == round(speed, 1)
        assert [s["tokens_per_second"] for s in second[1:]] == [None, None]

        await asyncio.sleep(0.3)
        up.slots = reading((7, 20), (8, 41), (10, 900))
        third = (await gpu(app))["slots"]
        assert third[0]["tokens_per_second"] is None
        assert third[1]["tokens_per_second"] > 0
        assert third[2]["tokens_per_second"] == 0
        assert up.asked == 3


# --- AC-3: caching --------------------------------------------------------------------------


def test_ac3_the_slot_query_limits_have_the_documented_defaults():
    """A slot query is limited to 2 seconds and its result is reused for 1 second."""
    assert server.SLOTS_TIMEOUT_SECONDS == 2.0
    assert server.SLOTS_CACHE_SECONDS == 1.0


async def test_ac3_concurrent_and_repeated_queries_share_one_request_to_the_gpu():
    """Queries that arrive together or within the cache time cause one `/slots` request."""
    up = Model()
    async with running(up) as (app, m, b):
        await idle_session(m)
        up.free.clear()
        queries = [track(gpu(app)) for _ in range(5)]
        await asyncio.wait_for(up.waiting.wait(), 2)
        await asyncio.sleep(0.1)
        assert up.asked == 1
        up.free.set()
        results = await asyncio.wait_for(asyncio.gather(*queries), 3)
        first = results[0]["slots"]
        assert first
        assert all(result["slots"] == first for result in results)
        assert up.asked == 1

        await gpu(app)
        assert up.asked == 1
        await asyncio.sleep(1.1)
        await gpu(app)
        assert up.asked == 2


async def test_ac3_a_failed_result_is_reused_as_well():
    """A failure is kept for the cache time, so it does not cause a request per query."""
    up = Model()
    async with running(up) as (app, m, b):
        await idle_session(m)
        up.slots = reply({})
        assert (await gpu(app))["slots"] is None
        assert (await gpu(app))["slots"] is None
        assert up.asked == 1


# --- AC-4: failures -------------------------------------------------------------------------


def _not_implemented(up, m):
    up.slots = reply([slot()], "501 Not Implemented")


def _not_json(up, m):
    up.slots = [b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n"
                b"Connection: close\r\n\r\nok"]


def _not_a_list(up, m):
    up.slots = reply({})


def _not_objects(up, m):
    up.slots = reply([1])


def _closed_without_answer(up, m):
    up.slots = []


def _held_back(up, m):
    up.free.clear()


def _dead_tunnel(up, m):
    m.active_session.tunnel.process = DeadProcess()


@pytest.mark.parametrize(
    "break_it",
    [_not_implemented, _not_json, _not_a_list, _not_objects, _closed_without_answer,
     _held_back, _dead_tunnel],
    ids=lambda f: f.__name__.lstrip("_"),
)
async def test_ac4_a_failed_slot_query_only_nulls_the_slots(monkeypatch, break_it):
    """A failed query gives `slots: null`, a complete status, and repairs nothing."""
    monkeypatch.setattr(server, "SLOTS_TIMEOUT_SECONDS", 0.3)
    up = Model()
    async with running(up) as (app, m, b):
        await idle_session(m)
        break_it(up, m)
        started = time.monotonic()
        response = await get(app, "/admin/status")
        assert time.monotonic() - started < 1.0
        assert response.status_code == 200
        status = response.json()
        assert status["active_session"]["slots"] is None
        assert status["active_session"]["tier"] == "L4"
        assert status["state"] == RuntimeState.READY.value
        assert m.state == RuntimeState.READY
        assert b.n("reconnect") == 0
        if break_it is _dead_tunnel:
            assert up.asked == 0
        else:
            assert up.asked >= 1


# --- AC-5: a query leaves no trace ----------------------------------------------------------


async def test_ac5_polling_does_not_keep_the_gpu_open(monkeypatch):
    """Frequent status queries neither count as work nor delay the idle shutdown."""
    # A short cache time, so that the polling really reaches the GPU again and again.
    monkeypatch.setattr(server, "SLOTS_CACHE_SECONDS", 0.01)
    up = Model()
    async with running(up, idle_timeout_seconds=0.5) as (app, m, b):
        await idle_session(m)
        deadline = time.monotonic() + 2.0
        while m.state != RuntimeState.STOPPED and time.monotonic() < deadline:
            response = await get(app, "/admin/status")
            assert response.status_code == 200
            assert response.json()["in_flight"] == 0
            assert m.get_status()["in_flight"] == 0
            await asyncio.sleep(0.05)
        assert m.state == RuntimeState.STOPPED
        assert up.asked >= 3


async def test_ac5_a_pending_slot_query_is_not_counted_as_a_request():
    """While `/slots` is still unanswered, no request is in flight."""
    up = Model()
    async with running(up) as (app, m, b):
        await idle_session(m)
        up.free.clear()
        query = track(gpu(app))
        await asyncio.wait_for(up.waiting.wait(), 2)
        assert m.get_status()["in_flight"] == 0
        up.free.set()
        assert (await asyncio.wait_for(query, 3))["slots"]


# --- AC-6: the session changes --------------------------------------------------------------


async def test_ac6_slots_of_a_closed_gpu_are_not_reported_for_the_next_one():
    """A pending query delays no shutdown, and its answer is not given to the new session."""
    up = Model(*reply({"timings": T1}))
    async with running(up) as (app, m, b):
        await idle_session(m)
        await ask(app, False)
        assert recent(m)["count"] == 1
        old_name = m.get_status()["active_session"]["session_name"]

        up.free.clear()
        query = track(gpu(app))
        await asyncio.wait_for(up.waiting.wait(), 2)
        await asyncio.wait_for(m.shutdown(), 1)
        await idle_session(m)
        new_name = m.get_status()["active_session"]["session_name"]
        assert new_name != old_name

        up.free.set()
        result = await asyncio.wait_for(query, 3)
        assert result["session_name"] == new_name
        assert result["slots"] is None
        assert result["recent_requests"] is None
