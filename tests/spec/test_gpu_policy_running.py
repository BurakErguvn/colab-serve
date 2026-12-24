"""A running GPU is never exchanged for another one.

Neither the number nor the length of requests replaces it; requests beyond its
slots are forwarded to the model server, which queues them.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
import pytest_asyncio

import colab_serve.cli as cli
from colab_serve.config import Settings
from colab_serve.scheduler import RuntimeState
from tests.spec.cancelled_support import (
    CHAT,
    JSON,
    MSG,
    Call,
    Upstream,
    assert_silent,
    queued,
    serving,
)
from tests.spec.gpu_policy_support import K, finished, lease, release, table, use
from tests.spec.orphan_support import OrphanEnv, start, tier
from tests.spec.shutdown_support import eventually


@pytest_asyncio.fixture
async def oenv():
    e = OrphanEnv()
    yield e
    await e.close()


# --------------------------------------------------------------------------- AC-12

@pytest.mark.parametrize("preset", ["qwen4-35b-a3b", "nemotron-cascade-3-30b"])
async def test_ac12_load_does_not_change_the_gpu(env, preset):
    """Far more requests than slots are all leased at once on the same L4."""
    b, m = env.new(preset=preset)
    leases = []
    for count in range(1, 13):
        leases.append(await lease(m))
        assert leases[-1].tier_name == "L4", f"request {count}"
        assert m.state == RuntimeState.READY, f"request {count}"
        assert queued(m) == 0, f"request {count}"
    assert m.in_flight == 12

    await release(*leases)
    last = await lease(m)
    assert last.tier_name == "L4"
    assert b.n("create") == 1
    assert b.n("stop") == 0
    await release(last)


# --------------------------------------------------------------------------- AC-13

async def test_ac13_long_prompts_do_not_change_the_gpu(env):
    """A prompt longer than the running slot, even one a larger GPU could hold, stays."""
    b, m = env.new(gpu_tiers=table(L4=64 * K, A100=128 * K))
    assert await use(m, 1024) == "L4"
    held = await lease(m, 1024)
    assert await use(m, 100000) == "L4"
    assert await use(m, 400000) == "L4"
    await release(held)
    assert await use(m, 100000) == "L4"
    assert await use(m, 400000) == "L4"
    assert b.n("create") == 1
    assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-14

async def test_ac14_requests_beyond_the_slots_reach_the_model_server():
    """Every request is forwarded at once, and the ones whose client leaves are closed."""
    up = Upstream(rest=JSON)
    async with serving(up) as (app, m, b):
        calls = [Call(app, CHAT, MSG) for _ in range(5)]
        await eventually(lambda: up.requests == 5, 1, "five upstream requests")
        assert m.in_flight == 5
        assert queued(m) == 0

        for call in calls[:2]:
            call.gone.set()
        await eventually(lambda: up.closed == 2 and m.in_flight == 3, 1,
                         "two closed upstreams and released leases")

        up.go.set()
        for call in calls[2:]:
            await finished(call)
            assert call.status == 200
        await eventually(lambda: m.in_flight == 0, 1, "no lease left")
        assert b.n("create") == 1
        assert b.n("stop") == 0


# --------------------------------------------------------------------------- AC-15

async def test_ac15_waiting_request_keeps_the_gpu_from_idling_out(env):
    """The idle time starts when the last request, running or waiting, has ended."""
    b, m = env.new(preset="qwen4-35b-a3b", idle_timeout_seconds=0.3, orphan_check_seconds=0)
    await start(m)
    first, second, waiting = [await lease(m) for _ in range(3)]
    await release(first, second)
    await asyncio.sleep(0.8)
    assert m.state == RuntimeState.READY
    assert b.n("stop") == 0

    await release(waiting)
    await eventually(lambda: m.state == RuntimeState.STOPPED, 2, "state STOPPED")
    assert b.n("stop") == 1


# --------------------------------------------------------------------------- AC-16

REMOVED = {
    "COLAB_SERVE_PROMOTE_QUEUE_THRESHOLD": "abc",
    "COLAB_SERVE_DRAIN_TIMEOUT_SECONDS": "-1",
}
REMOVED_FIELDS = ("promote_queue_threshold", "drain_timeout_seconds")


def test_ac16_there_is_no_promoting_state():
    """The runtime has exactly these states."""
    assert {state.value for state in RuntimeState} == {
        "stopped", "coalescing", "starting", "ready", "stopping"}


@pytest.mark.parametrize("source", ["environment", "dotenv"])
def test_ac16_removed_settings_are_ignored(monkeypatch, tmp_path, caplog, source):
    """Old settings that no longer exist, even with invalid values, have no effect."""
    monkeypatch.chdir(tmp_path)
    values = {**REMOVED, "COLAB_SERVE_PRESET": "glm-4.7-flash"}
    if source == "environment":
        for name, value in values.items():
            monkeypatch.setenv(name, value)
    else:
        (tmp_path / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()))

    settings = Settings()
    assert settings.preset == "glm-4.7-flash"  # the source was really read
    assert_silent(caplog)
    for field in REMOVED_FIELDS:
        assert field not in Settings.model_fields
    assert cli.main(["plan"]) == 0


def test_ac16_removed_settings_are_accepted_as_arguments():
    """Passing a removed setting to the constructor is not an error."""
    Settings(_env_file=None, promote_queue_threshold="abc", drain_timeout_seconds=-1)


async def test_ac16_health_and_status_do_not_mention_promoting():
    """Neither the health check nor the status report anything about promoting."""
    async with serving(Upstream()) as (app, m, b):
        await release(await lease(m))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for path in ("/health", "/admin/status"):
                response = await asyncio.wait_for(client.get(path), 1)
                assert response.status_code == 200, path
                assert "promoting" not in response.text.lower(), path


# --------------------------------------------------------------------------- AC-17

async def test_ac17_taken_over_gpu_is_kept_for_long_requests(oenv):
    """A session taken over from an earlier process serves prompts longer than its slot."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    leases = [await lease(m, 100000) for _ in range(3)]
    assert [item.session_name for item in leases] == ["o1"] * 3
    assert b.n("create") == 0
    assert b.n("stop") == 0
    await release(*leases)


async def test_ac17_taken_over_gpu_is_kept_by_a_prewarm(oenv):
    """A prewarm for more agents than the taken over GPU has slots leaves it running."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("L4"))
    await asyncio.wait_for(m.prewarm(agents=8, context=1024), 1)
    assert m.active_session.session_name == "o1"
    assert b.n("create") == 0
    assert b.n("stop") == 0
