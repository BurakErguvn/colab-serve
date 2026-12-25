"""`startup_phase` in `GET /health` and `GET /admin/status`."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from tests.spec.api_fakes import PROJECT
from tests.spec.cancelled_support import Upstream, release, serving, track
from tests.spec.startup_phase_support import KEYS

API_KEY = "test-secret-key"


async def get(app, path: str, key: str | None = None) -> httpx.Response:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await asyncio.wait_for(client.get(path, headers=headers), 1)


async def both(app, key: str | None = None) -> tuple[dict, dict]:
    """The bodies of `/health` (never sent a key) and `/admin/status`."""
    health = await get(app, "/health")
    status = await get(app, "/admin/status", key)
    assert health.status_code == 200
    assert status.status_code == 200
    return health.json(), status.json()


def assert_public(current: dict, session: str) -> None:
    """Five fields with plain values; nothing that identifies the user or the machine."""
    assert set(current) == KEYS
    assert isinstance(current["phase_seconds"], (int, float))
    assert isinstance(current["total_seconds"], (int, float))
    text = json.dumps(current)
    for private in (session, API_KEY, PROJECT, "http", "127.0.0.1"):
        assert private not in text, f"{private!r} shows up in {text}"


@pytest.mark.parametrize("key", [None, API_KEY], ids=["open", "api-key"])
async def test_ac7_both_endpoints_show_the_phase_during_a_start(key):
    """Both endpoints report the same phase while starting and null once the GPU is ready."""
    async with serving(Upstream(), **({"api_key": key} if key else {})) as (app, m, b):
        health, status = await both(app, key)
        assert health["startup_phase"] is None
        assert status["startup_phase"] is None

        b.hold("bootstrap")
        request = track(m.acquire())
        await asyncio.wait_for(b.reached["bootstrap"].wait(), 1)
        (session,) = [name for op, name in b.calls if op == "create"]

        health, status = await both(app, key)
        assert health["runtime_state"] == "starting"
        assert status["state"] == "starting"
        for current in (health["startup_phase"], status["startup_phase"]):
            assert_public(current, session)
            assert current["phase"] == "connecting_vm"
            assert current["tier"] == "L4"
            assert current["unavailable_tiers"] == []

        b.gates["bootstrap"].set()
        await release(await asyncio.wait_for(request, 1))
        health, status = await both(app, key)
        assert health["startup_phase"] is None
        assert status["startup_phase"] is None


async def test_ac7_only_health_answers_without_the_api_key():
    """With an API key, /health shows the whole phase without it and /admin/status is a 401."""
    async with serving(Upstream(), api_key=API_KEY) as (app, m, b):
        b.hold("bootstrap")
        track(m.acquire())
        await asyncio.wait_for(b.reached["bootstrap"].wait(), 1)

        health = await get(app, "/health")
        assert health.status_code == 200
        assert set(health.json()["startup_phase"]) == KEYS
        assert (await get(app, "/admin/status")).status_code == 401
