"""The driver passes on the phases that the VM script prints, as soon as they appear."""

from __future__ import annotations

import asyncio
import threading

import pytest

from colab_serve.scheduler import ColabRuntimeManager
from tests.spec.shutdown_support import eventually
from tests.spec.startup_phase_support import VM_PHASES, remote

WAIT = 15

# A progress bar ends without a newline, so the next line of the script follows it.
PROGRESS_BAR = "Fetching 1 files:   0%|          | 0/1 [00:00<?, ?it/s]"


def mark(name: str) -> str:
    return f"[colab-serve] Phase: {name}"


def record(b) -> list:
    """Set `on_phase` to a function that records its calls and checks the calling thread."""
    loop_thread, calls = threading.get_ident(), []

    def on_phase(session_name, name):
        assert threading.get_ident() == loop_thread, "on_phase was called outside the loop"
        calls.append((session_name, name))

    b.on_phase = on_phase
    return calls


async def test_ac8_the_driver_has_no_listener_by_default(rig):
    """A new backend has no `on_phase`; the manager sets one."""
    backend = rig.backend()
    assert backend.on_phase is None

    ColabRuntimeManager(rig.settings(), backend)

    assert callable(backend.on_phase)


async def test_ac8_phases_are_reported_while_the_script_runs(rig):
    """A mark anywhere in a line is reported as soon as the line is read; others are not."""
    backend = rig.backend()
    assert backend.on_phase is None
    await rig.create(backend)
    calls = record(backend)
    remote(rig, mark("installing_llama_cpp"), mark("something_else"), "Phase: loading_model",
           PROGRESS_BAR + mark("downloading_model"), "@go", mark("loading_model"))
    early = [("s1", "installing_llama_cpp"), ("s1", "downloading_model")]

    setup = asyncio.ensure_future(backend.bootstrap_server("s1", rig.tier()))
    try:
        await eventually(lambda: len(calls) >= 2 or setup.done(), WAIT, "two reports")
        assert calls == early
        await asyncio.sleep(0.2)
        assert calls == early
        assert not setup.done()

        rig.write("go")
        result = await asyncio.wait_for(setup, WAIT)
        assert calls == [*early, ("s1", "loading_model")]
        assert result.gpu_name == "Fake L4"

        backend.on_phase = None
        again = await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier()), WAIT)
        assert again.gpu_name == "Fake L4"
        assert calls == [*early, ("s1", "loading_model")]
    finally:
        rig.write("go")
        setup.cancel()
        await asyncio.gather(setup, return_exceptions=True)


async def test_ac8_only_the_names_of_the_vm_script_are_passed_on(rig):
    """Phase names of the scheduler and other remote text never reach `on_phase`."""
    backend = rig.backend()
    await rig.create(backend)
    calls = record(backend)
    others = ("checking_sessions", "allocating_vm", "connecting_vm", "opening_tunnel",
              "cleaning_up", "ready", "TOKEN-SECRET-9", "")
    remote(rig, *[mark(name) for name in others], *[mark(name) for name in VM_PHASES])

    await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier()), WAIT)

    assert calls == [("s1", name) for name in VM_PHASES]


@pytest.mark.parametrize("rest, reported", [
    ("loading_model  50%|", True),
    ("loading_model\r 50%|", True),
    ("loading_model_x", False),
    ("loading_model2", False),
    ("loading_modelFetching 1 files", False),
], ids=["space", "carriage-return", "underscore", "digit", "letters"])
async def test_ac8_the_name_is_the_whole_word_after_the_mark(rig, rest, reported):
    """The name is the whole run of letters, digits and underscores after the mark."""
    backend = rig.backend()
    await rig.create(backend)
    calls = record(backend)
    remote(rig, mark(rest), mark("installing_llama_cpp"))  # the second line always counts

    await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier()), WAIT)

    first = [("s1", "loading_model")] if reported else []
    assert calls == [*first, ("s1", "installing_llama_cpp")]
