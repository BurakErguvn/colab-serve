"""Dynamic Colab GPU runtime scheduler, burst coalescer, promoter, and idle reaper."""

from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from colab_serve.colab_driver import (
    BootstrapResult,
    ColabDriverError,
    QuotaUnavailableError,
    RuntimeBackend,
    TunnelHandle,
    UsageSnapshot,
)
from colab_serve.config import GPUTierConfig, Settings
from colab_serve.tier_selector import select_tier_for_demand

logger = logging.getLogger(__name__)

TIER_RANK: dict[str, int] = {"T4": 0, "L4": 1, "A100": 2, "G4": 3}


class RuntimeState(str, enum.Enum):
    STOPPED = "stopped"
    COALESCING = "coalescing"
    STARTING = "starting"
    READY = "ready"
    PROMOTING = "promoting"
    STOPPING = "stopping"


@dataclass
class ActiveSession:
    session_name: str
    tier: GPUTierConfig
    bootstrap: BootstrapResult
    tunnel: TunnelHandle
    started_at: float
    usage_at_start: UsageSnapshot | None = None

    @property
    def effective_max_ctx_per_slot(self) -> int:
        if self.bootstrap.parallel_slots <= 0:
            return self.tier.max_ctx_per_slot
        per_slot = self.bootstrap.total_ctx // self.bootstrap.parallel_slots
        return max(per_slot, self.tier.max_ctx_per_slot)


@dataclass
class SessionHistoryEntry:
    session_name: str
    tier_name: str
    gpu_name: str
    started_at: float
    stopped_at: float
    duration_sec: float
    stop_reason: str
    cu_before: float | None = None
    cu_after: float | None = None
    cu_delta: float | None = None
    est_cu_per_hour: float | None = None


@dataclass
class _Waiter:
    estimated_ctx: int
    event: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None


class ActiveLease:
    """Async context manager holding a live reference to the active Colab runtime."""

    def __init__(self, manager: ColabRuntimeManager, session: ActiveSession) -> None:
        self._manager = manager
        self._session = session
        self._released = False

    @property
    def base_url(self) -> str:
        return self._session.tunnel.base_url

    @property
    def session_name(self) -> str:
        return self._session.session_name

    @property
    def tier_name(self) -> str:
        return self._session.tier.name

    async def release(self) -> None:
        if not self._released:
            self._released = True
            await self._manager._release_lease()

    async def __aenter__(self) -> ActiveLease:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.release()


class ColabRuntimeManager:
    """Manages on-demand Colab GPU sessions with model-aware automatic scaling and idle teardown."""

    def __init__(self, settings: Settings, backend: RuntimeBackend) -> None:
        self._settings = settings
        self._backend = backend

        self._lock = asyncio.Lock()
        self._state: RuntimeState = RuntimeState.STOPPED
        self._active: ActiveSession | None = None
        self._in_flight: int = 0
        self._last_activity: float = time.monotonic()

        self._waiters: list[_Waiter] = []
        self._coalesce_early_event = asyncio.Event()
        self._drained_event = asyncio.Event()
        self._drained_event.set()

        self._transition_task: asyncio.Task[None] | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._generation: int = 0
        self._promotion_backoff_until: float = 0.0

        self._quota_blocked_until: dict[str, float] = {}
        self._history: list[SessionHistoryEntry] = []

    @property
    def state(self) -> RuntimeState:
        return self._state

    @property
    def active_session(self) -> ActiveSession | None:
        return self._active

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def start_background_tasks(self) -> None:
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(
                self._idle_reaper_loop(), name="colab-serve-idle-reaper"
            )

    def _highest_eligible_tier(self) -> str:
        return max(
            self._settings.gpu_tiers.values(),
            key=lambda t: (TIER_RANK.get(t.name, t.rank), t.rank),
        ).name

    def select_tier_name(self, concurrent_requests: int, max_required_ctx: int) -> str:
        """Choose the smallest eligible GPU tier for the current model + demand."""
        return select_tier_for_demand(
            self._settings.gpu_tiers,
            concurrent_requests=concurrent_requests,
            max_required_ctx=max_required_ctx,
        )

    def _is_tier_quota_blocked(self, tier_name: str) -> bool:
        until = self._quota_blocked_until.get(tier_name)
        if until is None:
            return False
        if time.monotonic() >= until:
            del self._quota_blocked_until[tier_name]
            return False
        return True

    def _mark_tier_quota_blocked(self, tier_name: str) -> None:
        self._quota_blocked_until[tier_name] = (
            time.monotonic() + self._settings.quota_cooldown_seconds
        )

    def _next_higher_available_tier(self, current_tier: str, desired_tier: str) -> str | None:
        cur_rank = TIER_RANK.get(current_tier, 0)
        des_rank = TIER_RANK.get(desired_tier, 0)
        if des_rank <= cur_rank:
            return None

        candidates = [
            name
            for name in self._settings.gpu_tiers
            if cur_rank < TIER_RANK.get(name, 0) <= des_rank
        ]
        candidates.sort(key=lambda n: TIER_RANK.get(n, 0), reverse=True)
        for candidate in candidates:
            if not self._is_tier_quota_blocked(candidate):
                return candidate
        return None

    def _needs_promotion(self, active: ActiveSession, estimated_ctx: int) -> str | None:
        total_demand = self._in_flight + len(self._waiters) + 1
        desired_by_demand = self.select_tier_name(total_demand, estimated_ctx)

        needs_ctx = estimated_ctx > active.effective_max_ctx_per_slot
        if active.tier.name == "L4":
            needs_slots = total_demand >= self._settings.promote_queue_threshold
        else:
            needs_slots = total_demand > active.bootstrap.parallel_slots

        if needs_slots and not needs_ctx and time.monotonic() < self._promotion_backoff_until:
            return None

        if not (needs_ctx or needs_slots):
            return None
        return self._next_higher_available_tier(active.tier.name, desired_by_demand)

    async def acquire(self, estimated_ctx: int = 8192) -> ActiveLease:
        """Acquire a lease to a ready Colab runtime, starting or promoting if needed."""
        highest_tier = self._highest_eligible_tier()

        while True:
            waiter: _Waiter | None = None
            async with self._lock:
                if self._state == RuntimeState.READY and self._active is not None:
                    promote_target = self._needs_promotion(self._active, estimated_ctx)
                    if promote_target is not None:
                        waiter = _Waiter(estimated_ctx=estimated_ctx)
                        self._waiters.append(waiter)
                        self._state = RuntimeState.PROMOTING
                        self._generation += 1
                        gen = self._generation
                        self._transition_task = asyncio.create_task(
                            self._run_drain_and_promote(promote_target, gen),
                            name="colab-serve-promote",
                        )
                    else:
                        if not self._active.tunnel.is_alive:
                            logger.warning(
                                "SSH tunnel for %s dropped; attempting reconnect...",
                                self._active.session_name,
                            )
                            try:
                                self._active.tunnel = await self._backend.open_tunnel(
                                    self._active.session_name,
                                    self._settings.local_tunnel_port,
                                    self._settings.remote_port,
                                    force=True,
                                )
                            except Exception as exc:
                                logger.error("Tunnel reconnect failed: %s", exc)
                                await self._stop_active_locked(reason="tunnel_lost")
                                continue

                        self._in_flight += 1
                        self._drained_event.clear()
                        self._last_activity = time.monotonic()
                        return ActiveLease(self, self._active)

                elif self._state == RuntimeState.STOPPED:
                    waiter = _Waiter(estimated_ctx=estimated_ctx)
                    self._waiters.append(waiter)
                    self._state = RuntimeState.COALESCING
                    self._coalesce_early_event.clear()
                    # Short-circuit coalescing immediately if already at highest eligible tier
                    if self.select_tier_name(len(self._waiters), estimated_ctx) == highest_tier:
                        self._coalesce_early_event.set()
                    self._generation += 1
                    gen = self._generation
                    self._transition_task = asyncio.create_task(
                        self._run_coalesce_and_start(gen),
                        name="colab-serve-coalesce-start",
                    )

                elif self._state == RuntimeState.COALESCING:
                    waiter = _Waiter(estimated_ctx=estimated_ctx)
                    self._waiters.append(waiter)
                    max_ctx = max(w.estimated_ctx for w in self._waiters)
                    if self.select_tier_name(len(self._waiters), max_ctx) == highest_tier:
                        self._coalesce_early_event.set()

                elif self._state in {
                    RuntimeState.STARTING,
                    RuntimeState.PROMOTING,
                    RuntimeState.STOPPING,
                }:
                    waiter = _Waiter(estimated_ctx=estimated_ctx)
                    self._waiters.append(waiter)

            assert waiter is not None
            await waiter.event.wait()
            if waiter.error is not None:
                raise waiter.error

    async def _release_lease(self) -> None:
        async with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._last_activity = time.monotonic()
            if self._in_flight == 0:
                self._drained_event.set()

    def _wake_all_waiters_locked(self, error: Exception | None = None) -> None:
        for waiter in self._waiters:
            waiter.error = error
            waiter.event.set()
        self._waiters.clear()

    async def _cleanup_stray_session(self, session: ActiveSession) -> None:
        logger.warning(
            "Cleaning up superseded session %s after generation change.",
            session.session_name,
        )
        try:
            await session.tunnel.close()
        except Exception as exc:
            logger.warning("Failed to close superseded tunnel %s: %s", session.session_name, exc)
        try:
            await self._backend.stop_session(session.session_name)
        except Exception as exc:
            logger.warning("Failed to stop superseded session %s: %s", session.session_name, exc)

    async def _run_coalesce_and_start(self, gen: int) -> None:
        try:
            if self._settings.burst_coalesce_seconds > 0:
                try:
                    await asyncio.wait_for(
                        self._coalesce_early_event.wait(),
                        timeout=self._settings.burst_coalesce_seconds,
                    )
                except asyncio.TimeoutError:
                    pass

            async with self._lock:
                if gen != self._generation or self._state != RuntimeState.COALESCING:
                    return
                count = max(1, len(self._waiters))
                max_ctx = max((w.estimated_ctx for w in self._waiters), default=8192)
                desired_tier = self.select_tier_name(count, max_ctx)
                self._state = RuntimeState.STARTING

            logger.info(
                "Cold-start burst settled: %d request(s), max_ctx=%d -> target tier %s",
                count,
                max_ctx,
                desired_tier,
            )
            session = await self._provision_with_fallback(desired_tier)

            superseded = False
            async with self._lock:
                if gen != self._generation:
                    superseded = True
                else:
                    self._active = session
                    self._state = RuntimeState.READY
                    self._last_activity = time.monotonic()
                    self._wake_all_waiters_locked(error=None)
            if superseded:
                await self._cleanup_stray_session(session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Cold-start provisioning failed: %s", exc)
            async with self._lock:
                if gen == self._generation:
                    self._active = None
                    self._state = RuntimeState.STOPPED
                    self._wake_all_waiters_locked(error=exc)

    async def _run_drain_and_promote(self, initial_target: str, gen: int) -> None:
        try:
            logger.info(
                "Promoting runtime to %s; waiting for %d in-flight request(s) to drain...",
                initial_target,
                self._in_flight,
            )
            try:
                await asyncio.wait_for(
                    self._drained_event.wait(),
                    timeout=self._settings.drain_timeout_seconds,
                )
            except asyncio.TimeoutError:
                async with self._lock:
                    if (
                        gen == self._generation
                        and self._active is not None
                        and self._in_flight > 0
                    ):
                        logger.warning(
                            "Drain timed out after %.1fs with %d in-flight; aborting promotion "
                            "to %s and keeping %s active.",
                            self._settings.drain_timeout_seconds,
                            self._in_flight,
                            initial_target,
                            self._active.session_name,
                        )
                        self._promotion_backoff_until = (
                            time.monotonic() + self._settings.drain_timeout_seconds
                        )
                        self._state = RuntimeState.READY
                        self._last_activity = time.monotonic()
                        self._wake_all_waiters_locked(error=None)
                        return

            async with self._lock:
                if gen != self._generation:
                    return
                if self._in_flight > 0 and self._active is not None:
                    self._promotion_backoff_until = (
                        time.monotonic() + self._settings.drain_timeout_seconds
                    )
                    self._state = RuntimeState.READY
                    self._wake_all_waiters_locked(error=None)
                    return
                await self._stop_active_locked(reason=f"promote_to_{initial_target}")
                count = max(1, len(self._waiters))
                max_ctx = max((w.estimated_ctx for w in self._waiters), default=8192)
                recomputed = self.select_tier_name(count, max_ctx)
                target = (
                    recomputed
                    if TIER_RANK.get(recomputed, 0) > TIER_RANK.get(initial_target, 0)
                    else initial_target
                )
                self._state = RuntimeState.STARTING

            session = await self._provision_with_fallback(target)

            superseded = False
            async with self._lock:
                if gen != self._generation:
                    superseded = True
                else:
                    self._active = session
                    self._state = RuntimeState.READY
                    self._last_activity = time.monotonic()
                    self._wake_all_waiters_locked(error=None)
            if superseded:
                await self._cleanup_stray_session(session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Promotion failed: %s", exc)
            async with self._lock:
                if gen == self._generation:
                    self._active = None
                    self._state = RuntimeState.STOPPED
                    self._wake_all_waiters_locked(error=exc)

    async def _provision_with_fallback(self, desired_tier_name: str) -> ActiveSession:
        tier_cfg = self._settings.gpu_tiers[desired_tier_name]
        chain = [desired_tier_name] + [
            t for t in tier_cfg.fallback_tiers if t in self._settings.gpu_tiers
        ]

        non_blocked = [t for t in chain if not self._is_tier_quota_blocked(t)]
        ordered = non_blocked if non_blocked else chain

        last_err: Exception | None = None
        for tier_name in ordered:
            tier = self._settings.gpu_tiers[tier_name]
            session_name = (
                f"{self._settings.session_prefix}-{tier_name.lower()}-{uuid.uuid4().hex[:6]}"
            )
            logger.info(
                "Provisioning Colab session %s (gpu=%s, high_mem=%s, quant=%s)...",
                session_name,
                tier.colab_gpu,
                tier.high_mem,
                self._settings.effective_quant(tier),
            )
            usage_before = await self._backend.get_usage()
            try:
                await self._backend.create_session(session_name, tier.colab_gpu, tier.high_mem)
            except QuotaUnavailableError as exc:
                logger.warning("Tier %s unavailable (%s); trying fallback...", tier_name, exc)
                self._mark_tier_quota_blocked(tier_name)
                last_err = exc
                continue

            tunnel: TunnelHandle | None = None
            try:
                bootstrap = await self._backend.bootstrap_server(session_name, tier)
                tunnel = await self._backend.open_tunnel(
                    session_name,
                    self._settings.local_tunnel_port,
                    self._settings.remote_port,
                )
                logger.info(
                    "Session %s READY: %s (%d MiB VRAM), slots=%d, ctx=%d, dl=%.1fs, load=%.1fs",
                    session_name,
                    bootstrap.gpu_name,
                    bootstrap.vram_mib,
                    bootstrap.parallel_slots,
                    bootstrap.total_ctx,
                    bootstrap.download_sec,
                    bootstrap.load_sec,
                )
                return ActiveSession(
                    session_name=session_name,
                    tier=tier,
                    bootstrap=bootstrap,
                    tunnel=tunnel,
                    started_at=time.time(),
                    usage_at_start=usage_before,
                )
            except Exception:
                logger.warning(
                    "Cleaning up partially provisioned session %s after startup failure.",
                    session_name,
                )
                await self._backend.stop_session(session_name, tunnel)
                raise

        raise ColabDriverError(
            f"All candidate GPU tiers {ordered} failed due to quota/availability: {last_err}"
        )

    async def _stop_active_locked(self, reason: str) -> None:
        session = self._active
        if session is None:
            return
        self._active = None
        logger.info("Stopping Colab session %s (reason=%s)...", session.session_name, reason)
        await self._backend.stop_session(session.session_name, session.tunnel)
        stopped_at = time.time()
        duration = max(0.0, stopped_at - session.started_at)

        usage_after = await self._backend.get_usage()
        cu_before = session.usage_at_start.balance_cu if session.usage_at_start else None
        cu_after = usage_after.balance_cu
        cu_delta: float | None = None
        est_rate: float | None = None
        if cu_before is not None and cu_after is not None:
            cu_delta = round(max(0.0, cu_before - cu_after), 4)
            if duration >= 30.0:
                est_rate = round(cu_delta / (duration / 3600.0), 2)

        entry = SessionHistoryEntry(
            session_name=session.session_name,
            tier_name=session.tier.name,
            gpu_name=session.bootstrap.gpu_name,
            started_at=session.started_at,
            stopped_at=stopped_at,
            duration_sec=round(duration, 1),
            stop_reason=reason,
            cu_before=cu_before,
            cu_after=cu_after,
            cu_delta=cu_delta,
            est_cu_per_hour=est_rate,
        )
        self._history.append(entry)
        if len(self._history) > 20:
            self._history = self._history[-20:]
        logger.info(
            "Session %s stopped after %.1fs (cu_delta=%s, est_cu_per_hr=%s)",
            session.session_name,
            duration,
            cu_delta,
            est_rate,
        )

    async def _idle_reaper_loop(self) -> None:
        while True:
            try:
                idle_limit = self._settings.idle_timeout_seconds
                if idle_limit <= 0:
                    await asyncio.sleep(5.0)
                    continue
                check_interval = max(0.05, min(5.0, idle_limit / 4.0))
                await asyncio.sleep(check_interval)
                async with self._lock:
                    if (
                        self._state == RuntimeState.READY
                        and self._active is not None
                        and self._in_flight == 0
                        and (time.monotonic() - self._last_activity) >= idle_limit
                    ):
                        self._state = RuntimeState.STOPPING
                        await self._stop_active_locked(reason="idle_timeout")
                        self._state = RuntimeState.STOPPED
                        self._wake_all_waiters_locked(error=None)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Idle reaper error: %s", exc)

    async def prewarm(self, agents: int = 1, context: int = 65536) -> dict[str, Any]:
        """Optional pre-warm endpoint for orchestrators that know load ahead of time."""
        target_tier = self.select_tier_name(max(1, agents), max(1024, context))
        gen: int | None = None

        while True:
            waiter: _Waiter | None = None
            async with self._lock:
                if self._state == RuntimeState.READY and self._active is not None:
                    if TIER_RANK.get(self._active.tier.name, 0) >= TIER_RANK.get(target_tier, 0):
                        self._last_activity = time.monotonic()
                        return self.get_status()
                    if self._in_flight > 0:
                        waiter = _Waiter(estimated_ctx=max(1024, context))
                        self._waiters.append(waiter)
                        self._state = RuntimeState.PROMOTING
                        self._generation += 1
                        promote_gen = self._generation
                        self._transition_task = asyncio.create_task(
                            self._run_drain_and_promote(target_tier, promote_gen),
                            name="colab-serve-prewarm-promote",
                        )
                    else:
                        await self._stop_active_locked(reason=f"prewarm_{target_tier}")
                        self._generation += 1
                        gen = self._generation
                        self._state = RuntimeState.STARTING
                        break
                elif self._state in {
                    RuntimeState.COALESCING,
                    RuntimeState.STARTING,
                    RuntimeState.PROMOTING,
                    RuntimeState.STOPPING,
                }:
                    waiter = _Waiter(estimated_ctx=max(1024, context))
                    self._waiters.append(waiter)
                else:
                    self._generation += 1
                    gen = self._generation
                    self._state = RuntimeState.STARTING
                    break

            assert waiter is not None
            await waiter.event.wait()
            if waiter.error is not None:
                raise waiter.error

        assert gen is not None
        try:
            session = await self._provision_with_fallback(target_tier)
        except Exception as exc:
            async with self._lock:
                if gen == self._generation:
                    self._state = RuntimeState.STOPPED
                    self._wake_all_waiters_locked(error=exc)
            raise

        superseded = False
        async with self._lock:
            if gen != self._generation:
                superseded = True
            else:
                self._active = session
                self._state = RuntimeState.READY
                self._last_activity = time.monotonic()
                self._wake_all_waiters_locked(error=None)
                status = self.get_status()
        if superseded:
            await self._cleanup_stray_session(session)
            async with self._lock:
                return self.get_status()
        return status

    async def shutdown(self, reason: str = "manual_shutdown") -> None:
        """Stop background tasks and tear down any active Colab session immediately."""
        async with self._lock:
            self._generation += 1

        if self._reaper_task is not None and not self._reaper_task.done():
            self._reaper_task.cancel()
            try:
                await self._reaper_task
            except asyncio.CancelledError:
                pass
            self._reaper_task = None

        if self._transition_task is not None and not self._transition_task.done():
            self._transition_task.cancel()
            try:
                await self._transition_task
            except asyncio.CancelledError:
                pass
            self._transition_task = None

        async with self._lock:
            self._state = RuntimeState.STOPPING
            await self._stop_active_locked(reason=reason)
            self._state = RuntimeState.STOPPED
            self._wake_all_waiters_locked(
                error=ColabDriverError("Runtime shut down before request could start.")
            )

    def get_status(self) -> dict[str, Any]:
        idle_elapsed = round(max(0.0, time.monotonic() - self._last_activity), 1)
        idle_remaining = (
            round(max(0.0, self._settings.idle_timeout_seconds - idle_elapsed), 1)
            if (
                self._settings.idle_timeout_seconds > 0
                and self._state == RuntimeState.READY
                and self._in_flight == 0
            )
            else None
        )
        active_info = None
        if self._active is not None:
            b = self._active.bootstrap
            active_info = {
                "session_name": self._active.session_name,
                "tier": self._active.tier.name,
                "gpu_name": b.gpu_name,
                "vram_mib": b.vram_mib,
                "ram_mib": b.ram_mib,
                "quant": b.quant,
                "parallel_slots": b.parallel_slots,
                "total_ctx": b.total_ctx,
                "offload_engram_cpu": b.offload_engram_cpu,
                "download_sec": b.download_sec,
                "load_sec": b.load_sec,
                "tunnel_url": self._active.tunnel.base_url,
                "uptime_sec": round(time.time() - self._active.started_at, 1),
            }

        profile = self._settings.model_profile
        ordered_tiers = sorted(self._settings.gpu_tiers.values(), key=lambda t: t.rank)
        return {
            "state": self._state.value,
            "preset": profile.preset_id,
            "model_id": self._settings.model_id,
            "hf_repo": self._settings.hf_repo,
            "eligible_tiers": [t.name for t in ordered_tiers],
            "in_flight": self._in_flight,
            "queued": len(self._waiters),
            "idle_timeout_seconds": self._settings.idle_timeout_seconds,
            "idle_remaining_seconds": idle_remaining,
            "active_session": active_info,
            "history": [
                {
                    "session_name": h.session_name,
                    "tier_name": h.tier_name,
                    "gpu_name": h.gpu_name,
                    "duration_sec": h.duration_sec,
                    "stop_reason": h.stop_reason,
                    "cu_before": h.cu_before,
                    "cu_after": h.cu_after,
                    "cu_delta": h.cu_delta,
                    "est_cu_per_hour": h.est_cu_per_hour,
                }
                for h in self._history
            ],
        }
