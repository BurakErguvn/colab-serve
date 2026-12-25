"""Helpers for the tests about the phase a GPU start is in (`startup_phase`)."""

from __future__ import annotations

import asyncio

from colab_serve.scheduler import RuntimeState
from tests.spec.shutdown_support import ticks

KEYS = {"phase", "phase_seconds", "total_seconds", "tier", "unavailable_tiers"}
VM_PHASES = ("installing_llama_cpp", "downloading_model", "loading_model")


def phase(m):
    """The `startup_phase` field of the status."""
    return m.get_status()["startup_phase"]


def now(m) -> tuple:
    """(phase, tier) as the status reports them at this moment."""
    current = phase(m)
    assert current is not None, f"no startup_phase although the state is {m.state}"
    return current["phase"], current["tier"]


def reporting(b, *phases):
    """Make the fake driver report these phases while it sets up the server."""
    real = b.bootstrap_server

    async def bootstrap_server(name, tier):
        await ticks(3)
        for p in phases:
            b.on_phase(name, p)
            await ticks(3)
        return await real(name, tier)

    b.bootstrap_server = bootstrap_server


def seen(m):
    """(list, watcher): every change of (phase, tier), looked at on each loop turn.

    The watcher also checks that `startup_phase` is set exactly while the state is
    STARTING. Start it as a task and end it with `unwatch`.
    """
    out = []

    async def watch():
        while True:
            s = phase(m)
            assert (s is None) == (m.state != RuntimeState.STARTING), (m.state, s)
            if s is not None and (not out or out[-1] != (s["phase"], s["tier"])):
                out.append((s["phase"], s["tier"]))
            await asyncio.sleep(0)

    return out, watch()


async def unwatch(task) -> None:
    """End the watcher; raise what it found, if it found something."""
    if task.done():
        task.result()
    task.cancel()
    await asyncio.wait([task])


def hold_gpu(b, gpu: str):
    """(reached, gate): block only the request for this GPU until `gate` is set."""
    reached, gate = asyncio.Event(), asyncio.Event()
    b.gates[f"create:{gpu}"] = gate  # opened by the cleanup of the fixture
    real = b.create_session

    async def create_session(session_name, wanted, high_mem):
        if wanted == gpu:
            reached.set()
            await gate.wait()
        await real(session_name, wanted, high_mem)

    b.create_session = create_session
    return reached, gate


def remote(rig, *lines):
    """Make the fake VM script print these lines; "@name" waits for `rig.write("name")`."""
    text, mark = rig.colab.read_text(), 'if cmd == "ssh":\n'
    assert text.count(mark) == 1
    code = "".join(
        "    while not (D / %r).exists(): time.sleep(0.01)\n" % line[1:]
        if line.startswith("@") else "    print(%r, flush=True)\n" % line
        for line in lines)
    rig.colab.write_text(text.replace(mark, mark + code))
