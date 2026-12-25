"""`startup_phase` in the status: how far the start of a GPU has come."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
import pytest

from colab_serve.colab_driver import ColabCLIBackend, ColabDriverError
from colab_serve.config import Settings
from colab_serve.scheduler import ColabRuntimeManager, RuntimeState
from tests.orphan_fakes import OrphanBackend
from tests.shutdown_fakes import LedgerBackend, make_settings, ticks
from tests.test_llama_cpp_version import commands, load, web  # noqa: F401
from tests.test_orphans import A100, L4
from tests.test_sse_keepalive import running, until
from tests.test_tunnel_lost import _clean_environment, retry, within  # noqa: F401

SCRIPT_PHASES = ["installing_llama_cpp", "downloading_model", "loading_model"]
KEYS = {"phase", "phase_seconds", "total_seconds", "tier", "unavailable_tiers"}


def phase(m: ColabRuntimeManager) -> Any:
    return m.get_status()["startup_phase"]


def at(m: ColabRuntimeManager) -> tuple[str, str | None]:
    return phase(m)["phase"], phase(m)["tier"]


@asynccontextmanager
async def manager(b: Any = None, **settings: Any) -> AsyncIterator[tuple[Any, ColabRuntimeManager]]:
    b = b or LedgerBackend()
    m = ColabRuntimeManager(make_settings(**settings), b)
    try:
        yield b, m
    finally:
        for gate in b.gates.values():
            gate.set()
        await within(m.shutdown())
        assert phase(m) is None and b.server == set()


@asynccontextmanager
async def watching(m: ColabRuntimeManager) -> AsyncIterator[list[tuple[str, str | None]]]:
    """Collect every change of phase or GPU, looking once per turn of the event loop."""
    seen: list[tuple[str, str | None]] = []

    async def watch() -> None:
        while True:
            assert (phase(m) is None) == (m.state != RuntimeState.STARTING)
            if phase(m) is not None and (not seen or seen[-1] != at(m)):
                seen.append(at(m))
            await asyncio.sleep(0)

    task = asyncio.create_task(watch())
    try:
        yield seen
    finally:
        assert not task.done() or task.exception() is None
        task.cancel()


def report_phases(b: LedgerBackend) -> None:
    original = b.bootstrap_server

    async def bootstrap_server(name: str, tier: Any) -> Any:
        for reported in SCRIPT_PHASES:
            await ticks(3)
            b.on_phase(name, reported)  # type: ignore[attr-defined]
        await ticks(3)
        return await original(name, tier)

    b.bootstrap_server = bootstrap_server  # type: ignore[method-assign]


# --- Order ----------------------------------------------------------------------------------


@pytest.mark.parametrize("coalesce", [0, 0.05])
@pytest.mark.parametrize("prewarm", [False, True])
@pytest.mark.parametrize("reported", [False, True])
async def test_phases_of_a_start(prewarm, reported, coalesce):
    async with manager(burst_coalesce_seconds=coalesce) as (b, m):
        if reported:
            report_phases(b)
        assert phase(m) is None
        async with watching(m) as seen:
            await within(m.prewarm() if prewarm else m.acquire())
            await ticks(3)
        names = ["allocating_vm", "connecting_vm", *(SCRIPT_PHASES if reported else [])]
        expected = [(name, "L4") for name in [*names, "opening_tunnel"]]
        assert seen == [("checking_sessions", None), *expected]
        assert phase(m) is None


async def test_unavailable_gpus():
    async with manager() as (b, m):
        b.quota_fail = {"L4", "A100"}
        b.hold("bootstrap")
        async with watching(m) as seen:
            request = asyncio.create_task(m.acquire())
            await within(b.reached["bootstrap"].wait())
            await ticks(2)
        assert set(phase(m)) == KEYS
        assert at(m) == ("connecting_vm", "G4")
        assert phase(m)["unavailable_tiers"] == ["L4", "A100"]
        assert [x for x in seen if x[0] == "allocating_vm"] == [
            ("allocating_vm", name) for name in ("L4", "A100", "G4")
        ]
        await within(m.shutdown())
        await asyncio.wait([request])
        assert isinstance(request.exception(), ColabDriverError)

        # The next start skips both, because they were unavailable a moment ago.
        b.quota_fail = set()
        b.hold("bootstrap")
        request = asyncio.create_task(m.acquire())
        await within(b.reached["bootstrap"].wait())
        assert (at(m), phase(m)["unavailable_tiers"]) == (("connecting_vm", "G4"), [])
        b.gates["bootstrap"].set()
        await within(request)


@pytest.mark.parametrize("step", ["bootstrap", "tunnel"])
async def test_failed_start_cleans_up(retry, step):  # noqa: F811
    retry(0)
    async with manager() as (b, m):
        b.fail[step] = ColabDriverError("x")
        b.hold("stop")
        request = asyncio.create_task(m.acquire())
        await within(b.reached["stop"].wait())
        await ticks(5)
        assert at(m) == ("cleaning_up", "L4")
        b.gates["stop"].set()
        with pytest.raises(ColabDriverError):
            await within(request)
        assert phase(m) is None


# --- Sessions of an earlier run -------------------------------------------------------------


async def test_new_gpu_waits_for_the_stop_of_an_orphan():
    async with manager(OrphanBackend()) as (b, m):
        b.add("o1")
        b.hold("list")
        b.hold("stop")
        request = asyncio.create_task(m.acquire())
        await within(b.reached["list"].wait())
        assert at(m) == ("checking_sessions", None)
        b.gates["list"].set()
        await within(b.reached["stop"].wait())
        await ticks(5)
        assert at(m) == ("cleaning_up", None)
        async with watching(m) as seen:
            b.gates["stop"].set()
            await within(request)
        assert ("allocating_vm", "L4") in seen


@pytest.mark.parametrize("started", [False, True])
async def test_adoption(started):
    async with manager(OrphanBackend(), orphan_check_seconds=0) as (b, m):
        b.add("o1", A100)
        b.hold("reconnect")
        async with watching(m) as seen:
            if started:
                m.start_background_tasks()
            else:
                request = asyncio.create_task(m.acquire())
            await within(b.reached["reconnect"].wait())
            assert at(m) == ("opening_tunnel", "A100")
            b.gates["reconnect"].set()
            await within(m.acquire() if started else request)
        first = [] if started else [("checking_sessions", None)]
        assert seen == [*first, ("opening_tunnel", "A100")]


async def test_failed_adoption_goes_on_with_a_new_gpu():
    async with manager(OrphanBackend()) as (b, m):
        b.add("o1", L4)
        b.fail["reconnect"] = ColabDriverError("x")
        async with watching(m) as seen:
            await within(m.acquire())
        assert seen[:4] == [
            ("checking_sessions", None),
            ("opening_tunnel", "L4"),
            ("cleaning_up", None),
            ("allocating_vm", "L4"),
        ]


# --- Times, and who may report --------------------------------------------------------------


async def test_times_and_reports():
    async with manager() as (b, m):
        b.hold("create")
        b.hold("bootstrap")
        b.hold("tunnel")
        request = asyncio.create_task(m.acquire())
        await asyncio.sleep(0.4)
        assert at(m) == ("allocating_vm", "L4")
        b.gates["create"].set()
        await within(b.reached["bootstrap"].wait())
        name = b.calls[-1][1]
        assert phase(m)["phase_seconds"] <= 0.2
        assert 0.3 <= phase(m)["total_seconds"] <= 0.8

        b.on_phase("other", "loading_model")
        assert at(m) == ("connecting_vm", "L4")
        await asyncio.sleep(0.4)
        b.on_phase(name, "downloading_model")
        assert at(m) == ("downloading_model", "L4") and phase(m)["phase_seconds"] <= 0.2
        await asyncio.sleep(0.4)
        b.on_phase(name, "downloading_model")
        assert phase(m)["phase_seconds"] >= 0.3

        b.gates["bootstrap"].set()
        await within(b.reached["tunnel"].wait())
        b.on_phase(name, "loading_model")
        assert at(m) == ("opening_tunnel", "L4")
        b.gates["tunnel"].set()
        await within(request)


async def test_time_spent_collecting_requests_does_not_count():
    async with manager(burst_coalesce_seconds=0.4) as (b, m):
        b.hold("create")
        request = asyncio.create_task(m.acquire())
        await asyncio.sleep(0.1)
        assert (m.state, phase(m)) == (RuntimeState.COALESCING, None)
        await within(b.reached["create"].wait())
        assert phase(m)["total_seconds"] <= 0.2
        b.gates["create"].set()
        await within(request)


async def test_drain_ends_the_phase_at_once():
    async with manager() as (b, m):
        b.hold("bootstrap")
        request = asyncio.create_task(m.acquire())
        await within(b.reached["bootstrap"].wait())
        m.begin_drain()
        assert phase(m) is None
        await asyncio.wait([request])
        assert isinstance(request.exception(), ColabDriverError)


async def test_interrupted_start_does_not_touch_the_next_one():
    class SlowToStop(LedgerBackend):
        """The first VM script ends long after it was cancelled, and with an error."""

        late = asyncio.Event()

        async def bootstrap_server(self, session_name: str, tier: Any) -> Any:
            try:
                return await super().bootstrap_server(session_name, tier)
            except asyncio.CancelledError:
                await self.late.wait()
                raise ColabDriverError("too late") from None

    async with manager(SlowToStop()) as (b, m):
        b.hold("bootstrap")
        b.hold("stop")
        first = asyncio.create_task(m.acquire())
        await within(b.reached["bootstrap"].wait())
        old = b.calls[-1][1]
        await asyncio.sleep(0.4)
        stopping = asyncio.create_task(m.shutdown())
        await within(b.reached["stop"].wait())
        assert phase(m) is None
        b.gates["stop"].set()
        await within(stopping)
        assert phase(m) is None
        await asyncio.wait([first])
        assert isinstance(first.exception(), ColabDriverError)

        b.hold("create")
        request = asyncio.create_task(m.acquire())
        await within(b.reached["create"].wait())
        b.on_phase(old, "loading_model")
        b.late.set()
        await ticks(10)
        assert at(m) == ("allocating_vm", "L4") and phase(m)["total_seconds"] <= 0.3
        b.gates["create"].set()
        b.gates["bootstrap"].set()
        await within(request)


# --- HTTP -----------------------------------------------------------------------------------


async def test_health_and_status_show_the_phase():
    async with running(warm=False, api_key="secret") as env:
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=env.app), base_url="http://test"
        )
        key = {"Authorization": "Bearer secret"}
        async with client:
            start = asyncio.create_task(env.manager.prewarm())
            await until(lambda: env.backend.n("bootstrap"))
            health = (await client.get("/health")).json()
            status = (await client.get("/admin/status", headers=key)).json()
            assert (health["runtime_state"], status["state"]) == ("starting", "starting")
            for shown in (health["startup_phase"], status["startup_phase"]):
                assert set(shown) == KEYS
                assert (shown["phase"], shown["tier"]) == ("connecting_vm", "L4")
            assert (await client.get("/admin/status")).status_code == 401

            env.start_gpu(0)
            assert (await within(start))["startup_phase"] is None
            assert (await client.get("/health")).json()["startup_phase"] is None


# --- From the VM script to the scheduler ----------------------------------------------------


BAR = "Fetching 1 files:   0%|          | 0/1 [00:00<?, ?it/s]"


@pytest.mark.parametrize(
    "line, expected",
    [
        ("[colab-serve] Phase: loading_model", ["loading_model"]),
        (f"{BAR}[colab-serve] Phase: downloading_model", ["downloading_model"]),
        ("[colab-serve] Phase: loading_model  50%|", ["loading_model"]),
        ("[colab-serve] Phase: loading_model\r50%|", ["loading_model"]),
        ("colab-runtime-proxy-token=x[colab-serve] Phase: loading_model", ["loading_model"]),
        ("[colab-serve] Phase: loading_model_x", []),
        ("[colab-serve] Phase: loading_modelFetching", []),
        ("[colab-serve] Phase: something_else", []),
        ("Phase: loading_model", []),
    ],
)
async def test_driver_recognizes_a_phase(commands, line, expected):  # noqa: F811
    text = commands.colab.read_text()
    mark = 'if cmd == "ssh":\n'
    assert text.count(mark) == 1
    commands.colab.write_text(text.replace(mark, f"{mark}    print({line!r}, flush=True)\n"))
    settings = Settings(_env_file=None, **commands.options)
    backend, tier = ColabCLIBackend(settings), settings.gpu_tiers["L4"]
    assert backend.on_phase is None
    await backend.create_session("s1", tier.colab_gpu, tier.high_mem)
    assert (await backend.bootstrap_server("s1", tier)).gpu_name == "Fake L4"
    calls: list[tuple[str, str]] = []
    backend.on_phase = lambda *args: calls.append(args)
    await backend.bootstrap_server("s1", tier)
    assert calls == [("s1", name) for name in expected]


async def test_driver_reports_while_the_script_runs(commands):  # noqa: F811
    wait = (
        'if cmd == "ssh":\n'
        '    print("[colab-serve] Phase: downloading_model", flush=True)\n'
        '    while not (D / "go").exists(): time.sleep(0.01)\n'
    )
    text = commands.colab.read_text()
    commands.colab.write_text(text.replace('if cmd == "ssh":\n', wait))
    settings = Settings(_env_file=None, **commands.options)
    backend, tier = ColabCLIBackend(settings), settings.gpu_tiers["L4"]
    await backend.create_session("s1", tier.colab_gpu, tier.high_mem)
    calls: list[tuple[str, str]] = []
    backend.on_phase = lambda *args: calls.append(args)
    task = asyncio.create_task(backend.bootstrap_server("s1", tier))
    await until(lambda: calls, 15)
    assert calls == [("s1", "downloading_model")] and not task.done()
    (commands.root / "go").touch()
    await within(task, 15)


def test_vm_script_reports_before_each_step(web, load, capsys):  # noqa: F811
    web.add("b13689")
    ns = load()
    steps = ("detect_hardware", "ensure_llama_server", "download_model", "wait_for_health")
    for step in steps:

        def announced(*args: Any, _step: str = step, _real: Any = ns[step], **kwargs: Any) -> Any:
            print(f"STEP {_step}")
            return _real(*args, **kwargs)

        ns[step] = announced
    ns["main"]()
    lines = capsys.readouterr().out.splitlines()
    assert [x for x in lines if x.startswith("STEP ") or "Phase:" in x] == [
        "[colab-serve] Phase: installing_llama_cpp",
        "STEP detect_hardware",
        "STEP ensure_llama_server",
        "[colab-serve] Phase: downloading_model",
        "STEP download_model",
        "[colab-serve] Phase: loading_model",
        "STEP wait_for_health",
    ]
    assert json.loads(lines[-1].removeprefix("BOOTSTRAP_OK:"))["load_sec"] == 2.0
