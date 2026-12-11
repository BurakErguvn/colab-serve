"""Tests for ColabRuntimeManager: coalescing, tier selection, fallback, promotion, idle reaper, cleanup."""

from __future__ import annotations

import asyncio

import pytest

from colab_serve.colab_driver import (
    AuthInfo,
    BootstrapResult,
    ColabDriverError,
    QuotaUnavailableError,
    TunnelHandle,
    UsageSnapshot,
)
from colab_serve.config import GPUTierConfig, Settings
from colab_serve.scheduler import ColabRuntimeManager, RuntimeState


class FakeRuntimeBackend:
    """In-memory deterministic backend that records all Colab lifecycle operations."""

    def __init__(
        self,
        *,
        quota_fail_gpus: set[str] | None = None,
        fail_bootstrap_once: bool = False,
        base_url: str = "http://127.0.0.1:18080",
        initial_cu: float = 590.0,
    ) -> None:
        self.quota_fail_gpus = set(quota_fail_gpus or ())
        self.fail_bootstrap_once = fail_bootstrap_once
        self.base_url = base_url
        self.cu_balance = initial_cu

        self.created: list[tuple[str, str, bool]] = []
        self.bootstrapped: list[tuple[str, str]] = []
        self.stopped: list[str] = []

    async def check_auth(self) -> AuthInfo:
        return AuthInfo(authenticated=True, email="test@example.com")

    async def get_usage(self) -> UsageSnapshot:
        return UsageSnapshot(balance_cu=self.cu_balance, burn_rate_cu_per_hour=1.8)

    async def create_session(self, session_name: str, gpu: str, high_mem: bool) -> None:
        if gpu in self.quota_fail_gpus:
            raise QuotaUnavailableError(f"No quota for {gpu}")
        self.created.append((session_name, gpu, high_mem))
        await asyncio.sleep(0.01)

    async def bootstrap_server(self, session_name: str, tier: GPUTierConfig) -> BootstrapResult:
        if self.fail_bootstrap_once:
            self.fail_bootstrap_once = False
            raise ColabDriverError("Simulated bootstrap crash")
        self.bootstrapped.append((session_name, tier.name))
        vram_map = {"L4": 23034, "A100": 40960, "G4": 98304}
        return BootstrapResult(
            gpu_name=f"NVIDIA {tier.colab_gpu}",
            vram_mib=vram_map.get(tier.name, 23034),
            ram_mib=170000,
            cuda_major=12,
            quant=tier.quant,
            parallel_slots=tier.parallel_slots,
            total_ctx=tier.total_ctx,
            offload_engram_cpu=tier.offload_engram_cpu,
            download_sec=1.2,
            load_sec=0.8,
            pid=12345,
        )

    async def open_tunnel(
        self,
        session_name: str,
        local_port: int,
        remote_port: int,
        force: bool = False,
    ) -> TunnelHandle:
        return TunnelHandle(local_port=local_port, remote_port=remote_port, base_url=self.base_url)

    async def stop_session(
        self,
        session_name: str,
        tunnel: TunnelHandle | None = None,
    ) -> None:
        self.stopped.append(session_name)
        self.cu_balance = max(0.0, self.cu_balance - 0.5)

    async def list_sessions(self) -> list[str]:
        return []


def _fast_settings(**overrides) -> Settings:
    defaults = dict(
        burst_coalesce_seconds=0.05,
        idle_timeout_seconds=0.25,
        promote_queue_threshold=3,
        drain_timeout_seconds=2.0,
        quota_cooldown_seconds=60.0,
    )
    defaults.update(overrides)
    return Settings(**defaults)


async def test_cold_start_single_request_picks_a100():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(_fast_settings(), backend)

    async with await mgr.acquire(estimated_ctx=16384) as lease:
        assert lease.tier_name == "A100"
        assert mgr.state == RuntimeState.READY
        assert mgr.in_flight == 1

    assert mgr.in_flight == 0
    assert len(backend.created) == 1
    assert backend.created[0][1] == "A100"
    await mgr.shutdown()


async def test_cold_start_4_concurrent_requests_coalesce_to_a100():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(_fast_settings(burst_coalesce_seconds=0.08), backend)

    async def worker():
        async with await mgr.acquire(estimated_ctx=32768) as lease:
            return lease.tier_name

    tiers = await asyncio.gather(*(worker() for _ in range(4)))
    assert tiers == ["A100", "A100", "A100", "A100"]
    assert len(backend.created) == 1
    assert backend.created[0][1] == "A100"
    await mgr.shutdown()


async def test_cold_start_8_concurrent_requests_coalesce_to_g4():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(_fast_settings(burst_coalesce_seconds=0.2), backend)

    async def worker():
        async with await mgr.acquire(estimated_ctx=32768) as lease:
            return lease.tier_name

    tiers = await asyncio.gather(*(worker() for _ in range(8)))
    assert all(t == "G4" for t in tiers)
    assert len(backend.created) == 1
    assert backend.created[0][1] == "G4"
    await mgr.shutdown()


async def test_quota_fallback_chain_g4_to_a100_to_l4():
    backend = FakeRuntimeBackend(quota_fail_gpus={"G4", "A100"})
    mgr = ColabRuntimeManager(_fast_settings(preset="devstral-small"), backend)

    async with await mgr.acquire(estimated_ctx=200_000) as lease:
        assert lease.tier_name == "L4"

    assert len(backend.created) == 1
    assert backend.created[0][1] == "L4"
    await mgr.shutdown()


async def test_qwen4_a100_quota_falls_back_upward_to_g4():
    backend = FakeRuntimeBackend(quota_fail_gpus={"A100"})
    mgr = ColabRuntimeManager(_fast_settings(preset="qwen4-35b-a3b"), backend)

    async with await mgr.acquire(estimated_ctx=65536) as lease:
        assert lease.tier_name == "G4"

    assert len(backend.created) == 1
    assert backend.created[0][1] == "G4"
    await mgr.shutdown()


async def test_warm_l4_promotes_on_burst_after_draining():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(
        _fast_settings(preset="devstral-small", promote_queue_threshold=3), backend
    )

    lease1 = await mgr.acquire(estimated_ctx=16384)
    lease2 = await mgr.acquire(estimated_ctx=16384)
    assert lease1.tier_name == "L4"
    assert lease2.tier_name == "L4"

    async def third_agent():
        async with await mgr.acquire(estimated_ctx=16384) as lease:
            return lease.tier_name

    task3 = asyncio.create_task(third_agent())
    await asyncio.sleep(0.03)
    assert mgr.state == RuntimeState.PROMOTING

    await lease1.release()
    await lease2.release()

    promoted_tier = await task3
    assert promoted_tier == "A100"
    assert len(backend.stopped) == 1
    assert mgr.active_session is not None
    assert mgr.active_session.tier.name == "A100"
    await mgr.shutdown()


async def test_idle_reaper_stops_session_after_timeout():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(_fast_settings(idle_timeout_seconds=0.15), backend)
    mgr.start_background_tasks()

    async with await mgr.acquire(estimated_ctx=8192) as lease:
        session_name = lease.session_name

    assert mgr.state == RuntimeState.READY
    await asyncio.sleep(0.35)
    assert mgr.state == RuntimeState.STOPPED
    assert session_name in backend.stopped
    status = mgr.get_status()
    assert len(status["history"]) == 1
    assert status["history"][0]["stop_reason"] == "idle_timeout"
    assert status["history"][0]["cu_delta"] == 0.5
    await mgr.shutdown()


async def test_bootstrap_failure_cleans_up_orphaned_session():
    backend = FakeRuntimeBackend(fail_bootstrap_once=True)
    mgr = ColabRuntimeManager(_fast_settings(), backend)

    with pytest.raises(ColabDriverError, match="Simulated bootstrap crash"):
        await mgr.acquire(estimated_ctx=8192)

    assert mgr.state == RuntimeState.STOPPED
    assert len(backend.created) == 1
    assert backend.stopped == [backend.created[0][0]]
    await mgr.shutdown()


async def test_prewarm_waits_for_inflight_cold_start_without_duplicate_provision():
    backend = FakeRuntimeBackend()
    orig_create = backend.create_session

    async def slow_create(session_name: str, gpu: str, high_mem: bool) -> None:
        await asyncio.sleep(0.08)
        await orig_create(session_name, gpu, high_mem)

    backend.create_session = slow_create  # type: ignore[method-assign]
    mgr = ColabRuntimeManager(
        _fast_settings(preset="devstral-small", burst_coalesce_seconds=0.02), backend
    )

    acquire_task = asyncio.create_task(mgr.acquire(estimated_ctx=16384))
    await asyncio.sleep(0.04)  # now in STARTING
    assert mgr.state == RuntimeState.STARTING

    prewarm_task = asyncio.create_task(mgr.prewarm(agents=1, context=16384))
    lease, status = await asyncio.gather(acquire_task, prewarm_task)

    assert lease.tier_name == "L4"
    assert status["state"] == "ready"
    assert len(backend.created) == 1
    await lease.release()
    await mgr.shutdown()


async def test_prewarm_respects_inflight_requests_by_promoting_instead_of_killing():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(_fast_settings(preset="devstral-small"), backend)

    lease = await mgr.acquire(estimated_ctx=16384)
    assert lease.tier_name == "L4"

    prewarm_task = asyncio.create_task(mgr.prewarm(agents=4, context=32768))
    await asyncio.sleep(0.03)
    assert mgr.state == RuntimeState.PROMOTING
    assert len(backend.stopped) == 0  # did not kill L4 while lease is in flight

    await lease.release()
    status = await prewarm_task
    assert status["state"] == "ready"
    assert status["active_session"]["tier"] == "A100"
    assert len(backend.stopped) == 1
    await mgr.shutdown()


async def test_promotion_aborts_cleanly_on_drain_timeout_without_killing_active_session():
    backend = FakeRuntimeBackend()
    mgr = ColabRuntimeManager(
        _fast_settings(preset="devstral-small", promote_queue_threshold=3, drain_timeout_seconds=0.08),
        backend,
    )

    lease1 = await mgr.acquire(estimated_ctx=16384)
    lease2 = await mgr.acquire(estimated_ctx=16384)
    assert lease1.tier_name == "L4"
    assert lease2.tier_name == "L4"

    async def third_agent():
        async with await mgr.acquire(estimated_ctx=16384) as lease:
            return lease.tier_name

    task3 = asyncio.create_task(third_agent())
    await asyncio.sleep(0.03)
    assert mgr.state == RuntimeState.PROMOTING

    # Keep leases held past drain_timeout_seconds; promotion must abort cleanly
    tier3 = await task3
    assert tier3 == "L4"
    assert mgr.state == RuntimeState.READY
    assert len(backend.stopped) == 0
    assert mgr.active_session is not None
    assert mgr.active_session.tier.name == "L4"

    await lease1.release()
    await lease2.release()
    await mgr.shutdown()
