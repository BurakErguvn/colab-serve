"""Which GPU is requested, what each one offers per request, and that a running GPU is kept."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import colab_serve.cli as cli
from colab_serve.catalog import MODEL_PRESETS
from colab_serve.colab_driver import ColabDriverError
from colab_serve.config import GPUTierConfig, Settings
from colab_serve.models import build_public_models
from colab_serve.remote_bootstrap import adapt_params_for_vram, render_bootstrap_script
from colab_serve.scheduler import ActiveLease, ColabRuntimeManager, RuntimeState
from colab_serve.server import create_app
from colab_serve.tier_selector import select_tier_for_demand
from tests.shutdown_fakes import LedgerBackend, make_settings, ticks
from tests.test_context_routing import K, chat, completion, make_tiers
from tests.test_sse_keepalive import CHAT, KEEPALIVE, SILENCE, plain_response, running, until

QWEN4 = "qwen4-35b-a3b"
NEMOTRON = "nemotron-cascade-3-30b"
COMPLETIONS = "/v1/completions"
ENOUGH = 60  # event loop turns after which nothing moves any more


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    """No setting from the environment, nor from an .env file in the project directory."""
    for name in list(os.environ):
        if name.upper().startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def make(**overrides: Any) -> tuple[LedgerBackend, ColabRuntimeManager]:
    values = dict(preset=QWEN4, orphan_check_seconds=0)
    backend = LedgerBackend()
    return backend, ColabRuntimeManager(make_settings(**(values | overrides)), backend)


def requested(b: LedgerBackend) -> list[str]:
    """The GPUs that were asked for, in this order."""
    return [name.split("-")[1].upper() for op, name in b.calls if op == "create"]


async def within(awaitable: Any, seconds: float = 1) -> Any:
    return await asyncio.wait_for(awaitable, seconds)


async def together(m: ColabRuntimeManager, *ctxs: int) -> list[ActiveLease]:
    return await within(asyncio.gather(*(m.acquire(estimated_ctx=ctx) for ctx in ctxs)))


def tier_names(leases: list[ActiveLease]) -> set[str]:
    return {lease.tier_name for lease in leases}


def drop_tunnel(m: ColabRuntimeManager) -> None:
    assert m.active_session is not None
    m.active_session.tunnel.process = SimpleNamespace(returncode=1)  # type: ignore[assignment]


# --- The context of one request ------------------------------------------------------------------


def test_slot_context_always_follows_from_the_total(monkeypatch):
    fields: dict[str, Any] = dict(
        name="L4", colab_gpu="L4", quant="x", parallel_slots=2, total_ctx=131_072
    )
    for extra in ({}, {"max_ctx_per_slot": 131_072}):
        assert GPUTierConfig(**fields, **extra).max_ctx_per_slot == 65_536
        monkeypatch.setenv("COLAB_SERVE_GPU_TIERS", json.dumps({"L4": fields | extra}))
        assert Settings().gpu_tiers["L4"].max_ctx_per_slot == 65_536


@pytest.mark.parametrize(
    ("slots", "context"),
    [(None, 65_536), ({"T4": 56 * K, "L4": 64 * K}, 65_536), ({"G4": 72 * K}, 73_728)],
)
def test_models_report_the_largest_slot(slots, context):
    tiers = {} if slots is None else {"gpu_tiers": make_tiers(slots)}
    models = build_public_models(Settings(preset=QWEN4, **tiers))
    assert {model["context_window"] for model in models} == {context}


# --- The tier table ------------------------------------------------------------------------------

S64 = 65_536
A100_G4 = {"A100": (6, S64), "G4": (8, S64)}
TABLE: dict[str, dict[str, tuple[int, int]]] = {
    QWEN4: {"L4": (2, S64), **A100_G4},
    "qwen3.6-35b-a3b": A100_G4,
    "qwen3-coder-30b": A100_G4,
    "glm-4.7-flash": A100_G4,
    "gemma-4-26b-a4b": A100_G4,
    "gemma-4-31b": A100_G4,
    "gemma-4-12b": {"T4": (2, S64), "L4": (4, S64), **A100_G4},
    NEMOTRON: {"L4": (4, S64), **A100_G4},
    "muse-glimmer-1.5-30b": {"L4": (4, S64), **A100_G4},
}


def test_layout_of_every_preset():
    assert TABLE.keys() == MODEL_PRESETS.keys()
    for preset, expected in TABLE.items():
        tiers = Settings(preset=preset).gpu_tiers
        layout = {n: (t.parallel_slots, t.max_ctx_per_slot) for n, t in tiers.items()}
        assert layout == expected, preset
        for name, tier in tiers.items():
            assert tier.total_ctx == expected[name][0] * expected[name][1], (preset, name)
            assert tier.kv_cache_type == "q8_0", (preset, name)
            assert tier.offload_engram_cpu == ((preset, name) == (QWEN4, "L4")), (preset, name)


def test_the_vm_keeps_every_layout():
    vm: dict[str, Any] = {"__name__": "vm"}
    exec(render_bootstrap_script(), vm)
    vram = {"T4": 15_360, "L4": 23_034, "A100": 40_960, "G4": 97_887}
    for preset in TABLE:
        for name, tier in Settings(preset=preset).gpu_tiers.items():
            layout = (tier.parallel_slots, tier.total_ctx, tier.offload_engram_cpu)
            for adapt in (adapt_params_for_vram, vm["adapt_params_for_vram"]):
                assert adapt(vram[name], *layout)[:2] == layout[:2], (preset, name)
                if (preset, name) == (QWEN4, "L4"):
                    assert adapt(vram[name], *layout) == (2, 131_072, True)


@pytest.mark.parametrize(
    ("quant", "on_l4"),
    [
        ("UD-IQ4_XS", True),
        ("ud-iq4_xs", True),
        ("IQ4_XS", True),
        ("UD-Q3_K_XL", True),
        ("UD-IQ2_M", True),
        ("UD-IQ1_S", True),
        ("UD-Q4_K_M", False),
        ("Q4_0", False),
        ("UD-Q5_K_XL", False),
        ("XYZ", False),
    ],
)
def test_qwen4_runs_on_l4_only_with_the_measured_or_a_smaller_quant(quant, on_l4):
    tiers = Settings(preset=QWEN4, default_quant=quant).gpu_tiers
    assert ("L4" in tiers) == on_l4
    assert {"A100", "G4"} <= tiers.keys()
    if on_l4:
        l4 = tiers["L4"]
        assert (l4.parallel_slots, l4.total_ctx) == (2, 131_072)
        assert (l4.kv_cache_type, l4.offload_engram_cpu) == ("q8_0", True)


@pytest.mark.parametrize("quant", [None, "UD-IQ4_XS"])
def test_qwen4_does_not_run_on_l4_with_its_engram_table_in_vram(quant):
    settings = Settings(preset=QWEN4, default_quant=quant, enable_engram_offload=False)
    assert list(settings.gpu_tiers) == ["A100", "G4"]


@pytest.mark.parametrize("names", [{"model_id": "my-qwen4"}, {"model_id": QWEN4}, {"preset": QWEN4}])
def test_the_l4_measurement_does_not_count_for_a_file_from_elsewhere(names):
    repo = "bartowski/Qwen4-35B-A3B-GGUF"
    settings = Settings(hf_repo=repo, default_quant="UD-IQ4_XS", **names)
    assert settings.hf_repo == repo
    assert list(settings.gpu_tiers) == ["A100", "G4"]


def test_the_public_name_does_not_change_the_gpus():
    settings = Settings(model_id="my-qwen4", hf_repo="Unsloth/Qwen4-35B-A3B-GGUF")
    assert list(settings.gpu_tiers) == ["L4", "A100", "G4"]


# --- The first GPU -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slots", "agents", "ctx", "tier"),
    [
        (None, 1, 1024, "L4"),
        (None, 2, 65_536, "L4"),
        (None, 1, 200_000, "L4"),
        (None, 3, 1024, "A100"),
        (None, 8, 65_536, "G4"),
        (None, 32, 200_000, "G4"),
        ({"T4": 64 * K, "L4": 64 * K}, 1, 1024, "L4"),
        ({"T4": 128 * K, "L4": 64 * K}, 1, 65_537, "T4"),
        ({"T4": 64 * K}, 1, 1024, "T4"),
        ({"L4": 64 * K, "A100": 128 * K, "G4": 128 * K}, 1, 65_536, "L4"),
        ({"L4": 64 * K, "A100": 128 * K, "G4": 128 * K}, 1, 65_537, "A100"),
        ({"L4": 64 * K, "A100": 128 * K, "G4": 128 * K}, 1, 400_000, "A100"),
        ({"L4": 64 * K, "A100": 64 * K, "T4": 64 * K}, 9, 1024, "L4"),
    ],
)
def test_first_choice(slots, agents, ctx, tier):
    tiers = Settings(preset=QWEN4).gpu_tiers if slots is None else make_tiers(slots)
    assert select_tier_for_demand(tiers, agents, ctx) == tier


@pytest.mark.parametrize(
    ("preset", "count", "tier"),
    [(QWEN4, 1, "L4"), (QWEN4, 3, "L4"), (QWEN4, 8, "L4"), ("gemma-4-12b", 8, "L4"),
     ("glm-4.7-flash", 8, "A100")],
)  # fmt: skip
async def test_the_number_of_requests_does_not_choose_the_gpu(preset, count, tier):
    b, m = make(preset=preset, burst_coalesce_seconds=0.1)
    assert tier_names(await together(m, *[8192] * count)) == {tier}
    assert (requested(b), b.n("stop"), m.in_flight) == ([tier], 0, count)


@pytest.mark.parametrize(
    ("preset", "refused", "tiers"),
    [
        (QWEN4, {"L4"}, ["L4", "A100"]),
        (QWEN4, {"L4", "A100"}, ["L4", "A100", "G4"]),
        ("gemma-4-12b", {"L4"}, ["L4", "T4"]),
    ],
)
async def test_the_next_gpu_is_tried_if_l4_is_not_available(preset, refused, tiers):
    b, m = make(preset=preset)
    b.quota_fail = refused
    assert tier_names(await together(m, *[8192] * 8)) == {tiers[-1]}
    assert requested(b) == tiers


UNEQUAL = make_tiers({"T4": 40 * K, "L4": 64 * K, "A100": 64 * K})


@pytest.mark.parametrize(
    ("refused", "ctx", "tiers"),
    [
        ({"L4"}, 50_000, ["L4", "A100"]),
        ({"L4"}, 30_000, ["L4", "T4"]),
        ({"L4", "A100"}, 50_000, ["L4", "A100", "T4"]),
        ({"L4"}, 100_000, ["L4", "A100"]),  # fits none, so the largest slots come first
    ],
)
async def test_gpus_too_small_for_the_longest_prompt_are_tried_last(refused, ctx, tiers):
    b, m = make(gpu_tiers=UNEQUAL)
    b.quota_fail = refused
    assert tier_names(await together(m, ctx)) == {tiers[-1]}
    assert requested(b) == tiers


async def test_a_long_prompt_that_arrives_late_changes_the_order():
    b, m = make(gpu_tiers=make_tiers({"L4": 64 * K, "A100": 128 * K}))
    release = asyncio.Event()

    async def slow_search() -> list[Any]:
        await release.wait()
        return []

    b.list_sessions = slow_search  # type: ignore[method-assign]
    short = asyncio.create_task(m.acquire(1024))
    await ticks(10)
    assert m.state == RuntimeState.STARTING
    long = asyncio.create_task(m.acquire(100_000))
    await ticks(5)
    release.set()
    assert tier_names(await within(asyncio.gather(short, long))) == {"A100"}
    assert requested(b) == ["A100"]


@pytest.mark.parametrize("long_one_leaves", [False, True])
async def test_the_longest_prompt_that_stays_chooses_the_gpu(long_one_leaves):
    # With G4 in the table, A100 is not the largest GPU, so the collection time is not cut short.
    b, m = make(
        gpu_tiers=make_tiers({"L4": 64 * K, "A100": 128 * K, "G4": 128 * K}),
        burst_coalesce_seconds=0.2,
    )
    short, long = [asyncio.create_task(m.acquire(ctx)) for ctx in (1024, 100_000)]
    await ticks(10)
    assert (m.state, m.get_status()["queued"]) == (RuntimeState.COALESCING, 2)
    if long_one_leaves:
        long.cancel()
    tier = "L4" if long_one_leaves else "A100"
    assert (await within(short)).tier_name == tier
    if long_one_leaves:
        assert long.cancelled()
    else:
        assert (await within(long)).tier_name == tier
    assert requested(b) == [tier]


# --- The running GPU -----------------------------------------------------------------------------


@pytest.mark.parametrize("preset", [QWEN4, NEMOTRON])
async def test_load_does_not_replace_the_gpu(preset):
    b, m = make(preset=preset)
    leases = []
    for n in range(12):
        leases.append(await within(m.acquire()))
        status = m.get_status()
        assert (status["state"], status["in_flight"], status["queued"]) == ("ready", n + 1, 0)
    for lease in leases:
        await lease.release()
    leases.append(await within(m.acquire()))
    assert tier_names(leases) == {"L4"}
    assert (b.n("create"), b.n("stop")) == (1, 0)


@pytest.mark.parametrize("busy", [True, False])
async def test_a_long_prompt_does_not_replace_the_gpu(busy):
    b, m = make(gpu_tiers=make_tiers({"L4": 64 * K, "A100": 128 * K}))
    lease = await within(m.acquire(1024))
    if not busy:
        await lease.release()
    for ctx in (100_000, 400_000):
        lease = await within(m.acquire(ctx))
        assert lease.tier_name == "L4"
        await lease.release()
    assert (b.n("create"), b.n("stop")) == (1, 0)


async def test_requests_beyond_the_slots_wait_in_llama_server():
    answer = asyncio.Event()
    async with running([answer, plain_response(200, b"{}")]) as env:
        calls = [env.call(body=chat(300)) for _ in range(5)]
        await until(lambda: len(env.upstream.requests) == 5, 1)
        status = env.manager.get_status()
        assert (status["in_flight"], status["queued"]) == (5, 0)
        assert status["active_session"]["parallel_slots"] == 2

        for call in calls[:2]:
            call.disconnect.set()
        await until(lambda: env.upstream.closed_by_client == 2, 1)
        await until(lambda: env.manager.in_flight == 3, 1)
        answer.set()
        for call in calls:
            await call.finish(1)
        assert [call.status for call in calls[2:]] == [200] * 3
        assert (env.backend.n("create"), env.backend.n("stop")) == (1, 0)
        await env.assert_no_leak()


async def test_the_gpu_is_not_idle_while_a_request_waits():
    b, m = make(idle_timeout_seconds=0.2)
    m.start_background_tasks()
    try:
        leases = await together(m, *[8192] * 3)
        for lease in leases[:2]:
            await lease.release()
        await asyncio.sleep(0.5)
        assert (m.state, b.n("stop")) == (RuntimeState.READY, 0)
        await leases[2].release()
        await until(lambda: m.state == RuntimeState.STOPPED, 2)
        assert b.n("stop") == 1
    finally:
        await m.shutdown(final=True)


async def test_more_leases_than_slots_survive_a_reopened_tunnel():
    b, m = make()
    leases = await together(m, *[8192] * 4)
    drop_tunnel(m)
    leases += await together(m, *[400_000] * 3)
    assert (m.in_flight, b.n("reconnect"), b.n("create"), b.n("stop")) == (7, 1, 1, 0)
    assert len({lease.session_name for lease in leases}) == 1


async def test_shutdown_stops_a_gpu_with_more_leases_than_slots():
    b, m = make()
    leases = await together(m, *[8192] * 5)
    m.begin_drain()
    await ticks(ENOUGH)
    assert (m.in_flight, b.n("stop")) == (5, 0)
    await within(m.shutdown(final=True))
    assert (b.server, b.n("stop"), m.state) == (set(), 1, RuntimeState.STOPPED)
    for lease in leases:
        await lease.release()
    assert m.in_flight == 0


@pytest.mark.parametrize("kind", ["acquire", "prewarm"])
@pytest.mark.parametrize("leaves", [False, True])
async def test_calls_at_every_turn_of_an_idle_stop(kind, leaves, caplog):
    """The only stop of a GPU that a new call can meet, apart from a shutdown."""
    outcomes = set()
    for k in range(40):
        b, m = make(idle_timeout_seconds=0.05)
        await (await within(m.acquire())).release()
        b.hold("stop")
        m.start_background_tasks()
        await within(b.reached["stop"].wait())
        # From here on the idle time must not run out again.
        m._settings.idle_timeout_seconds = 60
        if k < 10:
            call = asyncio.create_task(getattr(m, kind)())
            await ticks(k)
            b.gates["stop"].set()
        else:
            b.gates["stop"].set()
            await ticks(k - 10)
            call = asyncio.create_task(getattr(m, kind)())
        if leaves:
            await ticks(k)
            call.cancel()
        await asyncio.wait([call], timeout=1)
        assert call.done(), k
        assert (leaves and call.cancelled()) or call.exception() is None, k
        await ticks(ENOUGH)
        await ticks(ENOUGH)
        assert m.state == (RuntimeState.READY if b.server else RuntimeState.STOPPED), k
        assert leaves or len(b.server) == 1, k
        assert m.get_status()["queued"] == 0 and not m._lock.locked(), k
        assert m.in_flight == int(kind == "acquire" and not call.cancelled()), k
        outcomes.add(len(b.server))
        await within(m.shutdown(final=True))
        assert b.server == set(), k
    assert 1 in outcomes
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# --- Settings that are gone ----------------------------------------------------------------------


@pytest.mark.parametrize("source", ["environment", "file"])
def test_removed_settings_are_ignored(source, monkeypatch, capsys):
    old = {
        "COLAB_SERVE_PROMOTE_QUEUE_THRESHOLD": "abc",
        "COLAB_SERVE_DRAIN_TIMEOUT_SECONDS": "-1",
    }
    if source == "file":
        Path(".env").write_text("".join(f"{k}={v}\n" for k, v in old.items()))
    else:
        for name, value in old.items():
            monkeypatch.setenv(name, value)
    Settings()
    assert not {"promote_queue_threshold", "drain_timeout_seconds"} & Settings.model_fields.keys()
    assert cli.main(["plan"]) == 0


# --- Prompts that are too long -------------------------------------------------------------------

shapes = pytest.mark.parametrize("stream", [False, True])
endpoints = pytest.mark.parametrize(("path", "body"), [(CHAT, chat), (COMPLETIONS, completion)])


def assert_refused(call: Any, tokens: int, slot: int) -> None:
    assert call.status == 400
    assert call.headers["content-type"] == "application/json"
    error = json.loads(call.body)["error"]
    message = error.pop("message")
    assert error == {
        "code": 400,
        "type": "exceed_context_size_error",
        "n_prompt_tokens": tokens,
        "n_ctx": slot,
    }
    assert "exceeds the available context size" in message
    assert str(tokens) in message and str(slot) in message


@shapes
@endpoints
@pytest.mark.parametrize("tiers", [None, make_tiers({"T4": 40 * K, "L4": 64 * K})])
async def test_a_prompt_too_long_for_every_gpu_starts_none(path, body, stream, tiers):
    overrides = {} if tiers is None else {"gpu_tiers": tiers}
    async with running(
        [plain_response(200, b"{}")], warm=False, sse_keepalive_seconds=5, **overrides
    ) as env:
        call = env.call(path, body(113_869, stream=stream))
        await call.finish(1)
        assert_refused(call, 113_869, 65_536)
        assert (env.backend.calls, env.manager.get_status()["queued"]) == ([], 0)
        await env.assert_no_leak()

        env.backend.gates["bootstrap"].set()
        call = env.call(path, body(113_868, stream=stream))
        await call.finish(2)
        assert (call.status, len(env.upstream.requests)) == (200, 1)
        assert env.backend.n("create") == 1


@shapes
@pytest.mark.parametrize("warm", [False, True])
async def test_a_prompt_too_long_is_refused_whatever_the_gpu_does(stream, warm):
    async with running([SILENCE], warm=warm) as env:
        other = env.call(body=chat(300))
        await until(lambda: env.upstream.requests or env.manager.state == RuntimeState.STARTING, 1)
        before = env.manager.get_status()
        call = env.call(body=chat(113_869, stream=stream))
        await call.finish(1)
        assert_refused(call, 113_869, 65_536)
        after = env.manager.get_status()
        assert [after[k] for k in ("state", "in_flight", "queued")] == [
            before[k] for k in ("state", "in_flight", "queued")
        ]
        assert (len(env.upstream.requests), env.backend.n("stop")) == (int(warm), 0)
        other.disconnect.set()
        await other.finish(1)


async def test_the_api_key_is_checked_before_the_length():
    async with running(api_key="secret", warm=False) as env:
        call = env.call(body=chat(113_869))
        await call.finish(1)
        assert call.status == 401


TOO_LONG = {
    "error": {
        "code": 400,
        "message": "request (70000 tokens) exceeds the available context size (65536 tokens), "
        "try increasing it",
        "type": "exceed_context_size_error",
        "n_prompt_tokens": 70_000,
        "n_ctx": 65_536,
    }
}


@pytest.mark.parametrize("late", [False, True])
@shapes
async def test_the_refusal_of_llama_server_reaches_the_client(stream, late):
    answer = asyncio.Event()
    raw = json.dumps(TOO_LONG).encode()
    async with running(
        [answer, plain_response(400, raw)], sse_keepalive_seconds=0.05 if late else 5
    ) as env:
        call = env.call(body=chat(60_000, stream=stream))
        await until(lambda: env.upstream.requests)
        if late:
            await asyncio.sleep(0.2)
        answer.set()
        await call.finish(1)
        if stream and late:
            assert call.body.startswith(KEEPALIVE)
            error = call.late_error()
            assert (error["code"], error["type"]) == (400, "exceed_context_size_error")
            assert error["message"] == "400 " + TOO_LONG["error"]["message"]
        else:
            assert (call.status, call.body) == (400, raw)
        await env.assert_no_leak()
        assert env.manager.state == RuntimeState.READY
        assert (env.backend.n("create"), env.backend.n("stop")) == (1, 0)


# --- Prewarm -------------------------------------------------------------------------------------


@pytest.mark.parametrize("busy", [True, False])
@pytest.mark.parametrize("load", [(8, 1024), (1, 200_000)])
async def test_prewarm_keeps_the_running_gpu(busy, load):
    b, m = make(preset=QWEN4)
    lease = await within(m.acquire())
    if not busy:
        await lease.release()
    status = await within(m.prewarm(*load))
    assert (status["state"], status["active_session"]["tier"]) == ("ready", "L4")
    assert (m.in_flight, b.n("create"), b.n("stop")) == (int(busy), 1, 0)


async def test_prewarm_restarts_the_idle_time():
    b, m = make(idle_timeout_seconds=0.6)
    await (await within(m.acquire())).release()
    m.start_background_tasks()
    try:
        await asyncio.sleep(0.4)
        await within(m.prewarm())
        await asyncio.sleep(0.35)
        assert m.state == RuntimeState.READY
        await until(lambda: m.state == RuntimeState.STOPPED, 2)
    finally:
        await m.shutdown(final=True)


@pytest.mark.parametrize(
    ("load", "refused", "tiers"),
    [
        ({}, set(), ["L4"]),
        ({"agents": 4, "context": 32_768}, set(), ["A100"]),
        ({"agents": 8}, set(), ["G4"]),
        ({"agents": 8}, {"G4", "A100"}, ["G4", "A100", "L4"]),
    ],
)
async def test_prewarm_without_a_gpu_follows_the_number_of_agents(load, refused, tiers):
    b, m = make()
    b.quota_fail = refused
    status = await within(m.prewarm(**load))
    assert status["active_session"]["tier"] == tiers[-1]
    assert (requested(b), b.n("stop")) == (tiers, 0)


SMALL_T4 = {"T4": 56 * K, "L4": 64 * K, "A100": 64 * K}


@pytest.mark.parametrize("arrival", [None, 0, 1, 4])
async def test_the_context_of_a_prewarm_counts_after_its_caller_left(arrival):
    """T4 is the next cheaper GPU after L4, but its slots are smaller than the default context."""
    outcomes = set()
    for k in range(1, 40):  # event loop turns from the call to the leaving caller
        b, m = make(gpu_tiers=make_tiers(SMALL_T4))
        b.quota_fail = {"L4"}
        prewarm = asyncio.create_task(m.prewarm())
        await ticks(k)
        assert m.state != RuntimeState.STOPPED, k
        prewarm.cancel()
        if arrival is not None:
            await ticks(arrival)
            assert (await within(m.acquire(1024))).tier_name == "A100", k
        await asyncio.wait([prewarm], timeout=1)
        await ticks(ENOUGH)
        assert prewarm.cancelled() or prewarm.exception() is None, k
        assert m.active_session is not None and m.active_session.tier.name == "A100", k
        assert (m.state, requested(b), b.n("stop")) == (RuntimeState.READY, ["L4", "A100"], 0), k
        outcomes.add(prewarm.cancelled())
    assert outcomes == {True, False}


async def test_a_longer_prompt_that_joins_a_prewarm_still_counts():
    b, m = make(gpu_tiers=make_tiers(SMALL_T4))
    b.quota_fail = {"L4"}
    prewarm = asyncio.create_task(m.prewarm(context=32_768))
    await ticks(1)
    lease = await within(m.acquire(60_000))
    status = await within(prewarm)
    assert (lease.tier_name, status["active_session"]["tier"]) == ("A100", "A100")
    assert requested(b) == ["L4", "A100"]


async def test_prewarm_joins_a_running_start_at_every_turn():
    for k in range(40):
        b, m = make()
        request = asyncio.create_task(m.acquire())
        await ticks(1 + k)
        status, lease = await within(asyncio.gather(m.prewarm(agents=8), request))
        assert (status["state"], status["active_session"]["tier"]) == ("ready", "L4"), k
        assert (lease.tier_name, requested(b), b.n("stop")) == ("L4", ["L4"], 0), k


async def test_a_joined_prewarm_fails_with_the_start():
    b, m = make()
    b.hold("bootstrap")
    b.fail["bootstrap"] = ColabDriverError("no GPU")
    calls = [asyncio.create_task(m.acquire())]
    await within(b.reached["bootstrap"].wait())
    calls.append(asyncio.create_task(m.prewarm()))
    await ticks(5)
    b.gates["bootstrap"].set()
    for call in calls:
        with pytest.raises(ColabDriverError, match="no GPU"):
            await within(call)
    assert (m.state, b.server, b.n("create")) == (RuntimeState.STOPPED, set(), 1)


async def post_prewarm(client: httpx.AsyncClient, body: dict[str, Any]) -> httpx.Response:
    return await within(client.post("/admin/prewarm", json=body))


async def test_prewarm_refuses_a_context_that_no_gpu_has():
    b = LedgerBackend()
    app = create_app(make_settings(preset=QWEN4, orphan_check_seconds=0), b)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await ticks(20)
            b.calls.clear()
            for context in (65_537, 1_048_577):
                response = await post_prewarm(client, {"context": context})
                assert (response.status_code, b.calls) == (400, [])
                assert "65536" in response.json()["detail"]
            assert (await post_prewarm(client, {"context": 65_536})).status_code == 200
            for context in (65_537, 1_048_577):
                assert (await post_prewarm(client, {"context": context})).status_code == 400
            assert (await post_prewarm(client, {"context": 1023})).status_code == 422
            assert (b.n("create"), b.n("stop")) == (1, 0)


async def test_prewarm_without_a_context_suits_every_setup():
    b = LedgerBackend()
    settings = make_settings(gpu_tiers=make_tiers({"T4": 40 * K}), orphan_check_seconds=0)
    app = create_app(settings, b)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await post_prewarm(client, {})
            assert response.status_code == 200
            assert response.json()["active_session"]["tier"] == "T4"


# --- Commands ------------------------------------------------------------------------------------


def lines(capsys: pytest.CaptureFixture[str], *argv: str) -> list[str]:
    """The output of a command, with single spaces."""
    assert cli.main(list(argv)) == 0
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


def test_presets_show_the_gpus(capsys):
    rows = {line.split(" ")[0]: line for line in lines(capsys, "presets") if line}
    assert "L4 -> A100 -> G4 2-8" in rows[QWEN4]
    assert "A100 -> G4" in rows["glm-4.7-flash"] and "L4" not in rows["glm-4.7-flash"]


@pytest.mark.parametrize(
    ("argv", "on_l4", "first"),
    [
        ([], True, "L4 L4 -"),
        (["--quant", "UD-Q4_K_M"], False, "A100 A100 -"),
        (["--no-engram-offload"], False, "A100 A100 -"),
        (["--preset", "gemma-4-12b"], True, "L4 L4 -"),
        (
            ["--hf-repo", "unsloth/gpt-oss-120b-GGUF", "--model-id", "gpt-oss-120b"],
            False,
            "G4 G4 -",
        ),
    ],
)
def test_plan_shows_the_first_gpu(argv, on_l4, first, capsys):
    out = lines(capsys, "plan", *argv)
    assert any("Automatic Routing Matrix" in line for line in out)
    assert "CONTEXT 32K 64K 128K" in out
    assert f"FIRST GPU {first}" in out
    assert any(line.startswith("L4 ") for line in out) == on_l4


def test_plan_shows_the_real_slot_context(capsys):
    rows = {line.split(" ")[0]: line for line in lines(capsys, "plan") if line}
    assert rows["L4"].startswith("L4 UD-IQ4_XS 2 131072 65536 ")
    assert " 393216 65536 " in rows["A100"]
    assert " 524288 65536 " in rows["G4"]
