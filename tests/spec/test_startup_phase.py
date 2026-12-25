"""Which phase a GPU start is in, how long it has been there, and on which GPU."""

from __future__ import annotations

import asyncio
import time

import pytest
import pytest_asyncio

from colab_serve.colab_driver import ColabDriverError
from colab_serve.scheduler import RuntimeState
from tests.spec.connect_support import connect_fails
from tests.spec.orphan_support import OrphanEnv, start, tier
from tests.spec.shutdown_support import (
    eventually,
    expect_driver_error,
    first_session,
    lease_of,
    ticks,
)
from tests.spec.startup_phase_support import (
    KEYS,
    VM_PHASES,
    hold_gpu,
    now,
    phase,
    reporting,
    seen,
    unwatch,
)
from tests.spec.tunnel_lost_support import retry

@pytest_asyncio.fixture
async def oenv():
    e = OrphanEnv()
    yield e
    await e.close()


def ordinary(*reported, gpu="L4"):
    """The (phase, tier) pairs of an ordinary start."""
    return [("checking_sessions", None), ("allocating_vm", gpu), ("connecting_vm", gpu),
            *[(p, gpu) for p in reported], ("opening_tunnel", gpu)]


async def reach(event, timeout: float = 1.0):
    await asyncio.wait_for(event.wait(), timeout)


async def finish(task, timeout: float = 1.0):
    return await asyncio.wait_for(task, timeout)


def newest_session(b) -> str:
    return [name for op, name in b.calls if op == "create"][-1]


# --------------------------------------------------------------------------- AC-1

@pytest.mark.parametrize("kind", ["acquire", "prewarm"])
@pytest.mark.parametrize("reported", [VM_PHASES, ()], ids=["reported", "silent-driver"])
async def test_ac1_the_phases_follow_the_order_of_the_start(env, kind, reported):
    """A start goes through its phases in order; an unreported phase is not made up."""
    b, m = env.new()
    if reported:
        reporting(b, *reported)
    assert phase(m) is None
    out, watching = seen(m)
    watcher = env.spawn(watching)

    await finish(env.spawn(m.acquire() if kind == "acquire" else m.prewarm()), 2)

    await unwatch(watcher)
    assert out == ordinary(*reported)
    assert phase(m) is None


async def test_ac1_only_the_reported_phase_is_shown(env):
    """A driver that reports one phase adds exactly that one."""
    b, m = env.new()
    reporting(b, "downloading_model")
    out, watching = seen(m)
    watcher = env.spawn(watching)

    await lease_of(m)

    await unwatch(watcher)
    assert out == ordinary("downloading_model")


async def test_ac1_the_balance_measurement_belongs_to_allocating(env):
    """The usage measurement before the GPU request is already part of allocating_vm."""
    b, m = env.new()
    b.hold("usage")
    request = env.spawn(m.acquire())
    await reach(b.reached["usage"])

    assert now(m) == ("allocating_vm", "L4")
    assert b.n("create") == 0

    b.gates["usage"].set()
    await finish(request)
    assert phase(m) is None


async def test_ac1_collecting_requests_is_not_a_phase_yet(oenv):
    """While requests are collected the state is COALESCING and nothing is timed yet."""
    b, m = oenv.new(burst_coalesce_seconds=0.4)  # a search that takes a few loop turns
    b.hold("create")
    out, watching = seen(m)
    watcher = oenv.spawn(watching)
    request = oenv.spawn(m.acquire())
    await ticks(5)

    assert m.state == RuntimeState.COALESCING
    assert phase(m) is None

    await reach(b.reached["create"], 2)
    assert now(m) == ("allocating_vm", "L4")
    assert phase(m)["total_seconds"] <= 0.2, phase(m)  # collecting took 0.4 s

    b.gates["create"].set()
    await finish(request)
    await unwatch(watcher)
    assert out == ordinary()
    assert phase(m) is None


async def test_ac1_tunnel_retries_stay_in_opening_tunnel(env, monkeypatch):
    """Retries of the tunnel are part of opening_tunnel and do not restart its time."""
    retry(monkeypatch, 5, 0.3)
    b, m = env.new()
    connect_fails(b, 1)
    failing = b.open_tunnel
    second, gate, attempts = asyncio.Event(), asyncio.Event(), []
    b.gates["second attempt"] = gate

    async def open_tunnel(*args, **kwargs):
        attempts.append(None)
        if len(attempts) == 2:
            second.set()
            await gate.wait()
        return await failing(*args, **kwargs)

    b.open_tunnel = open_tunnel
    request = env.spawn(m.acquire())
    await reach(second, 2)

    assert now(m) == ("opening_tunnel", "L4")
    assert phase(m)["phase_seconds"] >= 0.2

    gate.set()
    await finish(request)
    assert phase(m) is None


# --------------------------------------------------------------------------- AC-2

async def test_ac2_a_refused_gpu_is_listed(env):
    """After a refused GPU the status names it next to the GPU that was obtained."""
    b, m = env.new()
    b.quota_fail = {"L4"}
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])

    current = phase(m)
    assert set(current) == KEYS
    assert now(m) == ("connecting_vm", "A100")
    assert current["unavailable_tiers"] == ["L4"]

    b.hold("tunnel")
    b.gates["bootstrap"].set()
    await reach(b.reached["tunnel"])
    assert now(m) == ("opening_tunnel", "A100")
    assert phase(m)["unavailable_tiers"] == ["L4"]

    b.gates["tunnel"].set()
    await finish(request)
    assert phase(m) is None


async def test_ac2_every_refused_gpu_is_listed(env):
    """All refused GPUs are listed, one after the other."""
    b, m = env.new()
    b.quota_fail = {"L4", "A100"}
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])

    assert now(m) == ("connecting_vm", "G4")
    assert phase(m)["unavailable_tiers"] == ["L4", "A100"]

    b.gates["bootstrap"].set()
    await finish(request)


async def test_ac2_refused_gpus_are_listed_in_the_order_they_were_asked_for(env):
    """The list follows the order of the requests, not the order of the catalog."""
    b, m = env.new()
    b.quota_fail = {"G4", "A100"}
    b.hold("bootstrap")
    request = env.spawn(m.prewarm(agents=8))
    await reach(b.reached["bootstrap"])

    assert now(m) == ("connecting_vm", "L4")
    assert phase(m)["unavailable_tiers"] == ["G4", "A100"]

    b.gates["bootstrap"].set()
    await finish(request)


async def test_ac2_allocating_starts_again_for_the_next_gpu(env):
    """The next GPU after a refusal restarts the time of allocating_vm, not the total."""
    b, m = env.new()
    b.quota_fail = {"L4"}
    l4_reached, l4_gate = hold_gpu(b, "L4")
    a100_reached, a100_gate = hold_gpu(b, "A100")
    request = env.spawn(m.acquire())
    await reach(l4_reached)

    assert now(m) == ("allocating_vm", "L4")
    assert phase(m)["unavailable_tiers"] == []

    await asyncio.sleep(0.4)
    l4_gate.set()
    await reach(a100_reached)

    current = phase(m)
    assert now(m) == ("allocating_vm", "A100")
    assert current["unavailable_tiers"] == ["L4"]
    assert current["phase_seconds"] <= 0.2
    assert current["total_seconds"] >= 0.3

    a100_gate.set()
    await finish(request)


async def test_ac2_the_list_belongs_to_one_start(env):
    """A GPU skipped because it was just refused is not asked for and therefore not listed."""
    b, m = env.new()
    b.quota_fail = {"L4"}
    held = await lease_of(m)
    await asyncio.wait_for(held.release(), 1)
    await asyncio.wait_for(m.shutdown(), 3)
    asked = b.n("create")

    b.quota_fail = set()
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])

    assert now(m) == ("connecting_vm", "A100")
    assert phase(m)["unavailable_tiers"] == []
    assert b.n("create") == asked + 1

    b.gates["bootstrap"].set()
    await finish(request)


async def test_ac2_gpus_in_cooldown_are_listed_when_all_are_asked_for_again(env):
    """With every GPU in cooldown all are asked for again and a refused one is listed."""
    b, m = env.new()
    b.quota_fail = {"L4", "A100", "G4"}
    await expect_driver_error(env.spawn(m.acquire()))
    assert phase(m) is None
    asked = b.n("create")

    b.quota_fail = {"L4"}
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])

    assert now(m) == ("connecting_vm", "A100")
    assert phase(m)["unavailable_tiers"] == ["L4"]
    assert b.n("create") == asked + 2

    b.gates["bootstrap"].set()
    await finish(request)


# --------------------------------------------------------------------------- AC-3

def assert_tenths(current: dict) -> None:
    for key in ("phase_seconds", "total_seconds"):
        assert current[key] == round(current[key], 1), current


async def test_ac3_durations_and_reports_of_the_running_setup(env):
    """The phase time restarts on a change only, and only the running setup may change it."""
    b, m = env.new()
    assert callable(b.on_phase), "the manager did not set on_phase"
    b.hold("create")
    request = env.spawn(m.acquire())
    await reach(b.reached["create"])
    name = first_session(b)

    b.on_phase(name, "loading_model")  # no setup is running yet
    assert now(m) == ("allocating_vm", "L4")

    await asyncio.sleep(0.4)
    b.hold("bootstrap")
    b.gates["create"].set()
    await reach(b.reached["bootstrap"])

    current = phase(m)
    assert current["phase_seconds"] <= 0.2, current
    assert 0.3 <= current["total_seconds"] <= 0.8, current
    assert_tenths(current)

    b.on_phase("other", "loading_model")
    assert now(m) == ("connecting_vm", "L4")

    await asyncio.sleep(0.4)
    b.on_phase(name, "downloading_model")
    current = phase(m)
    assert now(m) == ("downloading_model", "L4")
    assert current["phase_seconds"] <= 0.2, current
    assert current["total_seconds"] >= 0.7, current

    await asyncio.sleep(0.4)
    b.on_phase(name, "downloading_model")
    current = phase(m)
    assert current["phase_seconds"] >= 0.3, current
    assert_tenths(current)

    b.hold("tunnel")
    b.gates["bootstrap"].set()
    await reach(b.reached["tunnel"])
    b.on_phase(name, "loading_model")  # the setup call has ended
    assert now(m) == ("opening_tunnel", "L4")

    b.gates["tunnel"].set()
    await finish(request)
    b.on_phase(name, "loading_model")
    assert phase(m) is None
    assert m.state == RuntimeState.READY


async def test_ac3_a_wall_clock_jump_does_not_change_the_durations(env, monkeypatch):
    """Durations come from the monotonic clock."""
    b, m = env.new()
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])

    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 3600)
    current = phase(m)
    monkeypatch.setattr(time, "time", real)

    assert 0 <= current["phase_seconds"] <= 0.5, current
    assert 0 <= current["total_seconds"] <= 0.8, current

    b.gates["bootstrap"].set()
    await finish(request)


# --------------------------------------------------------------------------- AC-4

@pytest.mark.parametrize("op", ["bootstrap", "tunnel"])
async def test_ac4_a_failed_start_shows_cleaning_up_until_the_gpu_is_stopped(
        env, monkeypatch, op):
    """When the start fails after the GPU was obtained, the phase is cleaning_up."""
    retry(monkeypatch, 0)
    b, m = env.new()
    b.fail[op] = ColabDriverError("x")
    b.hold("stop")
    request = env.spawn(m.acquire())
    await reach(b.reached["stop"])
    await ticks(5)

    assert now(m) == ("cleaning_up", "L4")
    assert phase(m)["unavailable_tiers"] == []
    b.on_phase(first_session(b), "loading_model")  # the setup call has ended
    assert now(m) == ("cleaning_up", "L4")
    assert not request.done()

    b.gates["stop"].set()
    await expect_driver_error(request)
    assert phase(m) is None


# --------------------------------------------------------------------------- AC-5

async def test_ac5_stopping_an_orphan_is_cleaning_up_without_a_gpu(oenv):
    """While an unusable earlier session is stopped the phase is cleaning_up, tier null."""
    b, m = oenv.new()
    b.add_orphan("o1")
    b.hold("list")
    b.hold("stop")
    b.hold("create")
    request = oenv.spawn(m.acquire())
    await reach(b.reached["list"])
    assert now(m) == ("checking_sessions", None)

    b.gates["list"].set()
    await reach(b.reached["stop"])
    await ticks(5)
    assert now(m) == ("cleaning_up", None)

    b.gates["stop"].set()
    await reach(b.reached["create"])
    assert now(m) == ("allocating_vm", "L4")

    b.gates["create"].set()
    lease = await finish(request)
    assert lease.session_name != "o1"
    assert phase(m) is None


@pytest.mark.parametrize("by", ["request", "background"])
async def test_ac5_taking_over_a_session_is_opening_tunnel(oenv, by):
    """Connecting to an earlier session is opening_tunnel on that session's GPU."""
    b, m = oenv.new(orphan_check_seconds=0)
    b.add_orphan("o1", tier("L4"))
    b.hold("reconnect")
    out, watching = seen(m)
    watcher = oenv.spawn(watching)
    if by == "request":
        request = oenv.spawn(m.acquire())
    else:
        await asyncio.wait_for(start(m), 1)
    await reach(b.reached["reconnect"])

    assert now(m) == ("opening_tunnel", "L4")
    assert phase(m)["unavailable_tiers"] == []

    b.gates["reconnect"].set()
    if by == "request":
        await finish(request)
    await eventually(lambda: m.state == RuntimeState.READY, 1, "state READY")
    assert phase(m) is None
    await unwatch(watcher)
    checking = [("checking_sessions", None)] if by == "request" else []
    assert out == [*checking, ("opening_tunnel", "L4")]


async def test_ac5_the_tier_is_that_of_the_session_taken_over(oenv):
    """The tier of a taken over session is its own, also when it is a larger GPU."""
    b, m = oenv.new()
    b.add_orphan("o1", tier("A100"))
    b.hold("reconnect")
    request = oenv.spawn(m.prewarm(agents=4, context=32768))
    await reach(b.reached["reconnect"])

    assert now(m) == ("opening_tunnel", "A100")

    b.gates["reconnect"].set()
    await finish(request)


# --------------------------------------------------------------------------- AC-6

async def test_ac6_draining_removes_the_phase_at_once(env):
    """As soon as begin_drain changes the state there is no startup_phase."""
    b, m = env.new()
    b.hold("bootstrap")
    request = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])
    name = first_session(b)
    assert now(m) == ("connecting_vm", "L4")

    m.begin_drain()
    assert phase(m) is None
    b.on_phase(name, "loading_model")
    assert phase(m) is None
    await expect_driver_error(request)


async def test_ac6_a_late_report_does_not_change_the_next_start(env):
    """A report of an ended start is ignored by the next one, which counts from zero."""
    b, m = env.new()
    b.hold("bootstrap")
    first = env.spawn(m.acquire())
    await reach(b.reached["bootstrap"])
    old = first_session(b)
    await asyncio.sleep(0.4)

    await asyncio.wait_for(m.shutdown(), 3)
    assert phase(m) is None
    await expect_driver_error(first)

    b.hold("create")
    b.hold("bootstrap")
    second = env.spawn(m.acquire())
    await reach(b.reached["create"])
    assert newest_session(b) != old

    b.on_phase(old, "loading_model")
    current = phase(m)
    assert now(m) == ("allocating_vm", "L4")
    assert current["total_seconds"] <= 0.3, current

    b.gates["create"].set()
    await reach(b.reached["bootstrap"])
    b.on_phase(old, "loading_model")  # while the new setup call is running
    assert now(m) == ("connecting_vm", "L4")

    b.gates["bootstrap"].set()
    await finish(second)


@pytest.mark.parametrize("op, running", [("create", "allocating_vm"),
                                         ("bootstrap", "connecting_vm")])
async def test_ac6_the_phase_ends_with_the_first_step_of_shutdown(env, op, running):
    """shutdown() is STOPPING at once; no phase is shown while the machine is stopped."""
    b, m = env.new()
    b.hold(op)
    b.hold("stop")
    request = env.spawn(m.acquire())
    await reach(b.reached[op])
    out, watching = seen(m)
    watcher = env.spawn(watching)
    await ticks(3)

    closing = env.spawn(m.shutdown())
    assert now(m) == (running, "L4")  # the task has not taken its first step
    await asyncio.sleep(0)
    assert m.state == RuntimeState.STOPPING
    assert phase(m) is None

    if op == "create":  # the request under way is waited for
        await ticks(5)
        assert phase(m) is None
        b.gates["create"].set()
    await reach(b.reached["stop"])
    await ticks(5)
    assert m.state == RuntimeState.STOPPING
    assert phase(m) is None

    b.gates["stop"].set()
    await finish(closing, 3)
    await unwatch(watcher)
    assert phase(m) is None
    assert out == [(running, "L4")]
    await expect_driver_error(request)
