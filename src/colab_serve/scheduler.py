"""Dynamic Colab GPU runtime scheduler, burst coalescer, promoter, and idle reaper."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Coroutine

from colab_serve.colab_driver import (
    BootstrapResult,
    ColabDriverError,
    OrphanedSession,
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


@dataclass(eq=False)
class _Waiter:
    estimated_ctx: int
    event: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None
    ready_status: dict[str, Any] | None = None  # set when a start or promotion woke the waiter


@dataclass(eq=False)
class _OwnedSession:
    """A Colab session from the call that creates or finds it until its stop has finished."""

    name: str
    orphan: OrphanedSession | None = None  # set if it was found rather than created
    create_task: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    abandoned: bool = False  # stop it as soon as creation succeeds
    session: ActiveSession | None = None
    stop_reason: str | None = None
    stopped_at: float | None = None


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
        self._orphan_task: asyncio.Task[None] | None = None
        self._search_task: asyncio.Task[None] | None = None
        self._search_failing = False
        self._generation: int = 0
        self._prewarm_generation: int = -1  # equals _generation while a prewarm's start runs
        self._promotion_backoff_until: float = 0.0

        self._quota_blocked_until: dict[str, float] = {}
        self._history: list[SessionHistoryEntry] = []

        # Creating and stopping run in tasks of their own, so that cancelling a request, a
        # transition or shutdown() never interrupts them.
        self._owned: dict[str, _OwnedSession] = {}
        self._unrecorded: list[_OwnedSession] = []  # detached, not in the history yet
        self._stop_requested: set[str] = set()  # sessions that must never be adopted again
        self._tasks: set[asyncio.Task[Any]] = set()

        self._shutdown_epoch: int = 0
        self._shutdown_runs: list[asyncio.Task[None]] = []
        self._shutdown_gates: set[asyncio.Timeout] = set()
        self._closed = False  # the service is exiting; permanent
        self._drain_deadline: float | None = None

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
            self._reaper_task = self._spawn(
                self._idle_reaper_loop(), name="colab-serve-idle-reaper"
            )
        if self._orphan_task is None:
            self._orphan_task = self._spawn(
                self._orphan_check_loop(), name="colab-serve-orphan-check"
            )

    def _spawn(self, coro: Coroutine[Any, Any, None], name: str) -> asyncio.Task[None]:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # --- Session ownership -------------------------------------------------------------------

    def _begin_create(self, name: str, tier: GPUTierConfig) -> _OwnedSession:
        owned = _OwnedSession(name)
        self._owned[name] = owned

        async def _create() -> None:
            if owned.abandoned:
                raise self._shutdown_error()
            if not self._waiters and self._generation != self._prewarm_generation:
                self._drop_transition(RuntimeState.STOPPED)
                raise ColabDriverError("Nobody needs this session any more.")
            await self._backend.create_session(name, tier.colab_gpu, tier.high_mem)

        def _created(task: asyncio.Task[None]) -> None:
            owned.create_task = None
            if task.cancelled() or task.exception() is not None:
                self._disown(owned)
            elif owned.abandoned:
                self._begin_stop(owned)

        owned.create_task = self._spawn(_create(), name=f"colab-serve-create-{name}")
        owned.create_task.add_done_callback(_created)
        return owned

    def _begin_stop(self, owned: _OwnedSession) -> asyncio.Task[None]:
        """Stop a created session in the background; later calls return the same task."""
        if owned.stop_task is not None:
            return owned.stop_task
        self._stop_requested.add(owned.name)

        async def _stop() -> None:
            tunnel = owned.session.tunnel if owned.session is not None else None
            try:
                await self._backend.stop_session(owned.name, tunnel)
            except Exception as exc:
                logger.error(
                    "Failed to stop Colab session %s: %s. Run `colab sessions` to check "
                    "whether it is still running.",
                    owned.name,
                    exc,
                )

        def _stopped(_: asyncio.Task[None]) -> None:
            owned.stopped_at = time.time()
            self._disown(owned)

        owned.stop_task = self._spawn(_stop(), name=f"colab-serve-stop-{owned.name}")
        owned.stop_task.add_done_callback(_stopped)
        return owned.stop_task

    def _disown(self, owned: _OwnedSession) -> None:
        # After a failed stop, a search may already have found the same session again.
        if self._owned.get(owned.name) is owned:
            del self._owned[owned.name]

    def _abandon(self, owned: _OwnedSession) -> None:
        """Stop a session now, or right after its running creation succeeds."""
        owned.abandoned = True
        if owned.create_task is None:
            self._begin_stop(owned)

    def _detach_active(self, reason: str) -> _OwnedSession | None:
        session = self._active
        if session is None:
            return None
        self._active = None
        logger.info("Stopping Colab session %s (reason=%s)...", session.session_name, reason)
        owned = self._owned[session.session_name]
        owned.stop_reason = reason
        self._unrecorded.append(owned)
        self._begin_stop(owned)
        return owned

    async def _wait_owned(self, deadline: float) -> None:
        """Wait until every create and stop has finished, or until the deadline."""
        while self._owned and (remaining := deadline - time.monotonic()) > 0:
            pending = [
                task
                for owned in self._owned.values()
                if (task := owned.stop_task or owned.create_task) is not None
            ]
            if not pending:
                return
            await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)

    # --- Orphaned sessions -------------------------------------------------------------------

    async def _orphan_check_loop(self) -> None:
        while True:
            # Never next to an active session: a search can make the CLI forget its name, and
            # then the tunnel command would open a new VM under that name.
            idle = self._active is None and self._state in {
                RuntimeState.STOPPED,
                RuntimeState.READY,  # without a session: its tunnel was lost
            }
            creating = any(owned.create_task is not None for owned in self._owned.values())
            if idle and not creating and not self._closed and not self._shutdown_runs:
                await asyncio.wait([self._begin_search()])
            if self._settings.orphan_check_seconds <= 0:
                return
            await asyncio.sleep(self._settings.orphan_check_seconds)

    def _begin_search(self) -> asyncio.Task[None]:
        """Look for orphaned sessions; a search that is already running is shared."""
        if self._search_task is None:
            self._search_task = self._spawn(self._search_orphans(), name="colab-serve-search")
        return self._search_task

    async def _search_orphans(self) -> None:
        """Take over all orphaned sessions, stop all but the best one, and get that adopted."""
        try:
            found = await self._backend.list_sessions()
        except Exception as exc:
            level = logging.DEBUG if self._search_failing else logging.WARNING
            logger.log(level, "Could not look for orphaned Colab sessions: %s", exc)
            self._search_failing = True
            return
        finally:
            if self._search_task is asyncio.current_task():
                self._search_task = None
        self._search_failing = False

        # No awaits from here on, so that a shutdown cannot miss a session that was found.
        for orphan in found:
            self._owned[orphan.session_name] = _OwnedSession(orphan.session_name, orphan=orphan)
        usable = [
            orphan
            for orphan in found
            if orphan.tier is not None
            and orphan.bootstrap is not None
            and orphan.session_name not in self._stop_requested
        ]
        best = max(usable, key=lambda orphan: orphan.started_at or 0.0, default=None)
        requested = self._state in {RuntimeState.COALESCING, RuntimeState.STARTING}
        if not requested and self._shutdown_epoch > 0:
            best = None  # the user stopped the GPU; only a request may bring one back
        for orphan in found:
            if orphan is not best:
                logger.info("Stopping orphaned Colab session %s...", orphan.session_name)
                self._begin_stop(self._owned[orphan.session_name])

        if best is not None and not requested:
            self._generation += 1
            self._state = RuntimeState.STARTING
            self._transition_task = self._spawn(
                self._run_adoption(self._generation), name="colab-serve-adopt"
            )

    def _adoptable(self) -> _OwnedSession | None:
        """The session that the last search has kept, until it is adopted or stopped."""
        for owned in self._owned.values():
            if owned.orphan is not None and owned.session is None and owned.stop_task is None:
                return owned
        return None

    async def _open_orphan(self) -> _OwnedSession | None:
        """Open the tunnel to the session that the search has kept, or stop that session."""
        owned = self._adoptable()
        if owned is None:
            return None
        orphan = owned.orphan
        assert orphan is not None and orphan.tier is not None and orphan.bootstrap is not None
        logger.info("Reconnecting to orphaned Colab session %s...", owned.name)
        try:
            tunnel = await self._backend.open_tunnel(
                owned.name,
                self._settings.local_tunnel_port,
                self._settings.remote_port,
                force=True,
            )
        except Exception as exc:
            logger.warning("Could not reconnect to %s, stopping it: %s", owned.name, exc)
            self._begin_stop(owned)
            return None
        owned.session = ActiveSession(
            session_name=owned.name,
            tier=orphan.tier,
            bootstrap=orphan.bootstrap,
            tunnel=tunnel,
            started_at=orphan.started_at if orphan.started_at is not None else time.time(),
        )
        logger.info("Session %s READY again: %s", owned.name, orphan.bootstrap.gpu_name)
        return owned

    async def _run_adoption(self, gen: int) -> None:
        """Adopt the session that a background search has found."""
        try:
            owned = await self._open_orphan()
            if owned is not None:
                await self._activate(owned, gen)
                return
            async with self._lock:
                if gen == self._generation:
                    self._state = RuntimeState.STOPPED
                    self._wake_all_waiters_locked(error=None)
        except Exception as exc:
            await self._fail_transition("Adopting an orphaned session", exc, gen)

    async def _recover_orphan(self) -> _OwnedSession | None:
        """Before creating a session: find one to adopt, or else wait until all others stopped."""
        if self._adoptable() is None:
            await asyncio.wait([self._begin_search()])
        owned = await self._open_orphan()
        if owned is None:
            stops = [
                o.stop_task for o in self._owned.values() if o.orphan is not None and o.stop_task
            ]
            if stops:
                await asyncio.wait(stops)
        return owned

    # --- Interrupting requests ---------------------------------------------------------------

    @staticmethod
    def _shutdown_error() -> ColabDriverError:
        return ColabDriverError("Runtime shut down before request could start.")

    def _raise_if_shut_down(self, epoch: int) -> None:
        if self._closed or self._shutdown_runs or epoch != self._shutdown_epoch:
            raise self._shutdown_error()

    @contextlib.asynccontextmanager
    async def _interrupted_by_shutdown(self, epoch: int) -> AsyncIterator[None]:
        """Abort the enclosed wait with ColabDriverError once a shutdown begins."""
        self._raise_if_shut_down(epoch)
        gate = asyncio.timeout(None)
        try:
            async with gate:
                self._shutdown_gates.add(gate)
                try:
                    yield
                finally:
                    self._shutdown_gates.discard(gate)
        except TimeoutError:
            if gate.expired():
                raise self._shutdown_error() from None
            raise

    @contextlib.asynccontextmanager
    async def _request_lock(self, epoch: int) -> AsyncIterator[None]:
        """Hold the manager lock for a request that started in the given shutdown epoch."""
        async with self._interrupted_by_shutdown(epoch):
            await self._lock.acquire()
        try:
            self._raise_if_shut_down(epoch)
            yield
        finally:
            self._lock.release()

    def _interrupt(self) -> None:
        """Fail every request, and abandon any start or promotion with its session.

        Runs without awaiting and without the lock, so whoever holds the lock cannot delay it.
        """
        self._shutdown_epoch += 1
        self._generation += 1
        self._wake_all_waiters_locked(error=self._shutdown_error())

        gates, self._shutdown_gates = self._shutdown_gates, set()
        for gate in gates:
            gate.reschedule(asyncio.get_running_loop().time())

        if self._transition_task is not None:
            self._transition_task.cancel()
            self._transition_task = None
        if self._search_task is not None:
            self._search_task.cancel()
            self._search_task = None

        active_name = self._active.session_name if self._active is not None else None
        for owned in list(self._owned.values()):
            if owned.name != active_name:
                self._abandon(owned)

    # --- Requests that leave -----------------------------------------------------------------

    async def _wait_for_gpu(self, waiter: _Waiter) -> None:
        """Wait until a queued call may try again; a call that is cancelled leaves the queue."""
        try:
            await waiter.event.wait()
        except asyncio.CancelledError:
            self._leave(waiter)
            raise
        if waiter.error is not None:
            raise waiter.error

    def _leave(self, waiter: _Waiter) -> None:
        """Take a call out of the queue, and drop the start or promotion that it was the reason for.

        Runs without awaiting and without the lock, so whoever holds the lock cannot delay it.
        Changing the state is safe: nobody awaits anything while holding the lock in COALESCING,
        or in PROMOTING before the old session is detached. In STARTING, _begin_create() checks
        whether anybody is left.
        """
        if waiter not in self._waiters:
            return  # already woken, or failed by a shutdown
        self._waiters.remove(waiter)
        if self._generation == self._prewarm_generation:
            return
        if self._state == RuntimeState.COALESCING and not self._waiters:
            self._drop_transition(RuntimeState.STOPPED)
        elif self._state == RuntimeState.PROMOTING and self._active is not None:
            # The remaining calls decide again, as if they had just arrived.
            self._drop_transition(RuntimeState.READY)
            self._wake_all_waiters_locked(error=None)

    def _drop_transition(self, state: RuntimeState) -> None:
        """End the running start or promotion because the calls that needed it have left."""
        logger.info("Waiting requests have left; giving up %s.", self._state.value)
        self._generation += 1
        self._state = state
        if self._transition_task is not None:
            self._transition_task.cancel()
            self._transition_task = None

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

    @staticmethod
    def _cheapest_fit(
        tiers: dict[str, GPUTierConfig], concurrent_requests: int, required_ctx: int
    ) -> str:
        """Cheapest of the given tiers for this demand, or the top one if none is enough.

        A length that no slot can hold counts as the largest slot among them, so that it does
        not pull the choice to a more expensive tier that cannot hold it either.
        """
        largest_slot = max(t.max_ctx_per_slot for t in tiers.values())
        return select_tier_for_demand(
            tiers,
            concurrent_requests=concurrent_requests,
            max_required_ctx=min(required_ctx, largest_slot),
        )

    def _available_tiers_above(self, tier_name: str) -> dict[str, GPUTierConfig]:
        rank = TIER_RANK.get(tier_name, 0)
        return {
            name: tier
            for name, tier in self._settings.gpu_tiers.items()
            if TIER_RANK.get(name, 0) > rank and not self._is_tier_quota_blocked(name)
        }

    def _needs_promotion(self, active: ActiveSession, estimated_ctx: int) -> str | None:
        """Return the tier to promote to, or None to serve the request on the active GPU."""
        total_demand = self._in_flight + len(self._waiters) + 1
        active_slot = active.effective_max_ctx_per_slot

        # Stopping the GPU for a long prompt only helps if the next one has larger slots.
        if estimated_ctx > active_slot:
            larger = {
                name: tier
                for name, tier in self._available_tiers_above(active.tier.name).items()
                if tier.max_ctx_per_slot > active_slot
            }
            if larger:
                return self._cheapest_fit(larger, total_demand, estimated_ctx)

        if active.tier.name == "L4":
            needs_slots = total_demand >= self._settings.promote_queue_threshold
        else:
            needs_slots = total_demand > active.bootstrap.parallel_slots

        if not needs_slots or time.monotonic() < self._promotion_backoff_until:
            return None
        # Only concurrency counts here: a prompt that does not fit counts as one that fills a slot.
        desired_by_demand = self.select_tier_name(total_demand, min(estimated_ctx, active_slot))
        return self._next_higher_available_tier(active.tier.name, desired_by_demand)

    def _promotion_target(self, initial_target: str) -> str:
        """Raise, but never lower, a promotion target to suit the requests that wait for it."""
        tiers = {
            initial_target: self._settings.gpu_tiers[initial_target],
            **self._available_tiers_above(initial_target),
        }
        max_ctx = max((w.estimated_ctx for w in self._waiters), default=8192)
        return self._cheapest_fit(tiers, max(1, len(self._waiters)), max_ctx)

    async def acquire(self, estimated_ctx: int = 8192) -> ActiveLease:
        """Acquire a lease to a ready Colab runtime, starting or promoting if needed.

        `estimated_ctx` is the smallest slot context that fits the request, reply room included.
        """
        highest_tier = self._highest_eligible_tier()
        epoch = self._shutdown_epoch

        while True:
            waiter: _Waiter | None = None
            async with self._request_lock(epoch):
                if self._state == RuntimeState.READY and self._active is not None:
                    promote_target = self._needs_promotion(self._active, estimated_ctx)
                    if promote_target is not None:
                        waiter = _Waiter(estimated_ctx=estimated_ctx)
                        self._waiters.append(waiter)
                        self._state = RuntimeState.PROMOTING
                        self._generation += 1
                        gen = self._generation
                        self._transition_task = self._spawn(
                            self._run_drain_and_promote(promote_target, gen),
                            name="colab-serve-promote",
                        )
                    else:
                        if not self._active.tunnel.is_alive:
                            if not await self._reconnect_tunnel_locked(self._active, epoch):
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
                    self._transition_task = self._spawn(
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
            await self._wait_for_gpu(waiter)

    async def _reconnect_tunnel_locked(self, session: ActiveSession, epoch: int) -> bool:
        """Reopen a dropped tunnel. Returns False if the session had to be stopped instead."""
        logger.warning(
            "SSH tunnel for %s dropped; attempting reconnect...",
            session.session_name,
        )
        try:
            tunnel = await self._backend.open_tunnel(
                session.session_name,
                self._settings.local_tunnel_port,
                self._settings.remote_port,
                force=True,
            )
        except Exception as exc:
            logger.error("Tunnel reconnect failed: %s", exc)
            async with self._interrupted_by_shutdown(epoch):
                await self._stop_active_locked(reason="tunnel_lost")
            return False

        if self._active is session:
            session.tunnel = tunnel
        else:
            # shutdown() does not wait for the lock: it stopped the session in the meantime.
            try:
                await tunnel.close()
            except Exception as exc:
                logger.warning("Failed to close tunnel of %s: %s", session.session_name, exc)
        self._raise_if_shut_down(epoch)
        return True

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
                "Cold-start burst settled: %d request(s), min_slot_ctx=%d -> target tier %s",
                count,
                max_ctx,
                desired_tier,
            )
            await self._provision_and_activate(desired_tier, gen)
        except Exception as exc:
            await self._fail_transition("Cold-start provisioning", exc, gen)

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
                target = self._promotion_target(initial_target)
                self._state = RuntimeState.STARTING

            await self._provision_and_activate(target, gen)
        except Exception as exc:
            await self._fail_transition("Promotion", exc, gen)

    async def _run_prewarm(self, target_tier: str, gen: int) -> None:
        try:
            async with self._lock:
                await self._stop_active_locked(reason=f"prewarm_{target_tier}")
            await self._provision_and_activate(target_tier, gen)
        except Exception as exc:
            await self._fail_transition("Prewarm", exc, gen)

    async def _provision_and_activate(self, desired_tier: str, gen: int) -> None:
        owned = await self._recover_orphan()
        if owned is None:
            owned = await self._provision_with_fallback(desired_tier, gen)
        await self._activate(owned, gen)

    async def _activate(self, owned: _OwnedSession, gen: int) -> None:
        async with self._lock:
            if gen != self._generation:
                self._abandon(owned)
                return
            self._active = owned.session
            self._state = RuntimeState.READY
            self._last_activity = time.monotonic()
            waiters = list(self._waiters)
            self._wake_all_waiters_locked(error=None)
            if owned.orphan is not None:
                return  # chosen for no request, so each one checks whether it is large enough
            status = self.get_status()
            for waiter in waiters:
                waiter.ready_status = status

    async def _fail_transition(self, what: str, exc: Exception, gen: int) -> None:
        logger.error("%s failed: %s", what, exc, exc_info=exc)
        async with self._lock:
            if gen == self._generation:
                if (orphan := self._adoptable()) is not None:
                    self._begin_stop(orphan)
                self._active = None
                self._state = RuntimeState.STOPPED
                self._wake_all_waiters_locked(error=exc)

    async def _provision_with_fallback(self, desired_tier_name: str, gen: int) -> _OwnedSession:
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
            if gen != self._generation:
                raise self._shutdown_error()
            owned = self._begin_create(session_name, tier)
            create_task = owned.create_task
            assert create_task is not None
            await asyncio.wait([create_task])
            try:
                create_task.result()
            except QuotaUnavailableError as exc:
                logger.warning("Tier %s unavailable (%s); trying fallback...", tier_name, exc)
                self._mark_tier_quota_blocked(tier_name)
                last_err = exc
                continue

            try:
                bootstrap = await self._backend.bootstrap_server(session_name, tier)
                tunnel = await self._backend.open_tunnel(
                    session_name,
                    self._settings.local_tunnel_port,
                    self._settings.remote_port,
                )
                owned.session = ActiveSession(
                    session_name=session_name,
                    tier=tier,
                    bootstrap=bootstrap,
                    tunnel=tunnel,
                    started_at=time.time(),
                    usage_at_start=usage_before,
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
                return owned
            except Exception:
                logger.warning(
                    "Cleaning up partially provisioned session %s after startup failure.",
                    session_name,
                )
                await asyncio.wait([self._begin_stop(owned)])
                raise

        raise ColabDriverError(
            f"All candidate GPU tiers {ordered} failed due to quota/availability: {last_err}"
        )

    async def _stop_active_locked(self, reason: str) -> None:
        owned = self._detach_active(reason)
        if owned is None:
            return
        # Not awaited directly: cancelling the caller must not interrupt the stop.
        await asyncio.wait([self._begin_stop(owned)])
        usage_after: UsageSnapshot | None = None
        try:
            usage_after = await self._backend.get_usage()
        except Exception as exc:
            # The session is gone; a failed measurement must not leave the state unfinished.
            logger.warning("Could not measure usage after stopping %s: %r", owned.name, exc)
        self._record_history(owned, usage_after)

    def _record_history(self, owned: _OwnedSession, usage_after: UsageSnapshot | None) -> None:
        if owned not in self._unrecorded:
            return  # a shutdown has already recorded it
        self._unrecorded.remove(owned)
        session = owned.session
        assert session is not None and owned.stop_reason is not None
        stopped_at = owned.stopped_at or time.time()
        duration = max(0.0, stopped_at - session.started_at)

        cu_before = session.usage_at_start.balance_cu if session.usage_at_start else None
        cu_after = usage_after.balance_cu if usage_after is not None else None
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
            stop_reason=owned.stop_reason,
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
        epoch = self._shutdown_epoch

        while True:
            started = False
            async with self._request_lock(epoch):
                if self._state == RuntimeState.READY and self._active is not None:
                    if TIER_RANK.get(self._active.tier.name, 0) >= TIER_RANK.get(target_tier, 0):
                        self._last_activity = time.monotonic()
                        return self.get_status()
                    started = True
                    self._generation += 1
                    if self._in_flight > 0:
                        self._state = RuntimeState.PROMOTING
                        self._transition_task = self._spawn(
                            self._run_drain_and_promote(target_tier, self._generation),
                            name="colab-serve-prewarm-promote",
                        )
                    else:
                        self._state = RuntimeState.STARTING
                        self._transition_task = self._spawn(
                            self._run_prewarm(target_tier, self._generation),
                            name="colab-serve-prewarm",
                        )
                elif self._state not in {
                    RuntimeState.COALESCING,
                    RuntimeState.STARTING,
                    RuntimeState.PROMOTING,
                    RuntimeState.STOPPING,
                }:
                    started = True
                    self._generation += 1
                    self._state = RuntimeState.STARTING
                    self._transition_task = self._spawn(
                        self._run_prewarm(target_tier, self._generation),
                        name="colab-serve-prewarm",
                    )
                if started:
                    # Asked for ahead of any request, so it goes on even if every caller leaves.
                    self._prewarm_generation = self._generation
                waiter = _Waiter(estimated_ctx=max(1024, context))
                self._waiters.append(waiter)

            await self._wait_for_gpu(waiter)
            if started and waiter.ready_status is not None:
                # Done even if only a smaller tier was available; do not start a second GPU.
                self._raise_if_shut_down(epoch)
                return waiter.ready_status

    def begin_drain(self) -> None:
        """Start the service exit: take no new work, but let running responses finish.

        Must be called inside the event loop. `shutdown(final=True)` completes the exit and
        shares the deadline that is set here.
        """
        if self._drain_deadline is not None:
            return
        self._drain_deadline = time.monotonic() + self._settings.shutdown_timeout_seconds
        self._closed = True
        self._interrupt()
        if self._active is not None:
            self._state = RuntimeState.READY
        else:
            self._state = RuntimeState.STOPPING if self._owned else RuntimeState.STOPPED

    async def shutdown(self, reason: str = "manual_shutdown", *, final: bool = False) -> None:
        """Stop every Colab session and fail waiting requests, within the shutdown budget.

        `final=True` is for the exit of the service: the manager accepts no work afterwards.
        """
        deadline = time.monotonic() + self._settings.shutdown_timeout_seconds
        if final:
            self._closed = True
            if self._drain_deadline is not None:
                deadline = self._drain_deadline

        self._interrupt()
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            self._reaper_task = None
        if self._orphan_task is not None:
            self._orphan_task.cancel()
            self._orphan_task = None
        self._state = RuntimeState.STOPPING
        self._detach_active(reason)

        run = self._spawn(
            self._finish_shutdown(deadline, final, list(self._shutdown_runs)),
            name="colab-serve-shutdown",
        )
        self._shutdown_runs.append(run)
        # Cancelling the caller does not stop the shutdown itself.
        await asyncio.shield(run)

    async def _finish_shutdown(
        self, deadline: float, final: bool, earlier_runs: list[asyncio.Task[None]]
    ) -> None:
        try:
            await self._wait_owned(deadline)
            overran = bool(self._owned)
            if overran:
                logger.error(
                    "Shutdown budget of %.1fs ran out before these Colab sessions were stopped: "
                    "%s. Run `colab sessions` and stop any that are still running.",
                    self._settings.shutdown_timeout_seconds,
                    ", ".join(self._owned),
                )
                if final:
                    # A create that succeeds despite the cancel starts one more stop. Cancel that
                    # early enough for its process to be gone when the extra second is over.
                    deadline = time.monotonic() + 1.0
                    self._cancel_owned()
                    await self._wait_owned(deadline - 0.2)
                    self._cancel_owned()
                    await self._wait_owned(deadline)
            elif earlier_runs:
                # An overlapping shutdown may still be measuring usage.
                remaining = max(0.0, deadline - time.monotonic())
                await asyncio.wait(earlier_runs, timeout=remaining)

            unrecorded = list(self._unrecorded)
            if unrecorded:
                usage = None if overran else await self._measure_final_usage(deadline)
                for owned in unrecorded:
                    self._record_history(owned, usage)

            if final:
                # Let cancelled steps kill their child processes before the service exits.
                cancelled = self._tasks - set(self._shutdown_runs)
                timeout = min(1.0, deadline - time.monotonic())
                if cancelled and timeout > 0:
                    await asyncio.wait(cancelled, timeout=timeout)
        finally:
            self._state = RuntimeState.STOPPED
            current = asyncio.current_task()
            self._shutdown_runs = [run for run in self._shutdown_runs if run is not current]

    def _cancel_owned(self) -> None:
        for owned in self._owned.values():
            task = owned.stop_task or owned.create_task
            if task is not None:
                task.cancel()

    async def _measure_final_usage(self, deadline: float) -> UsageSnapshot | None:
        timeout = min(
            self._settings.shutdown_usage_timeout_seconds, deadline - time.monotonic()
        )
        if timeout <= 0:
            return None
        try:
            return await asyncio.wait_for(self._backend.get_usage(), timeout=timeout)
        except Exception as exc:
            logger.warning("Could not measure usage during shutdown: %r", exc)
            return None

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
