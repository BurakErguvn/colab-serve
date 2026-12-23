"""The command that the scheduler suggests when it cannot stop a session."""

from __future__ import annotations

import asyncio
import logging

import pytest

from tests.spec.shutdown_support import (
    error_records,
    error_text,
    eventually,
    first_session,
    idle_session,
    settle,
)

HINT = "colab-serve stop --force-colab"


def assert_suggests_the_command(caplog, name: str) -> None:
    matching = [r.getMessage() for r in error_records(caplog) if name in r.getMessage()]
    assert matching, "no ERROR record names the session"
    assert any(HINT in text for text in matching), matching
    assert "colab sessions" not in error_text(caplog)


# --------------------------------------------------------------------------- AC-26

@pytest.mark.parametrize("case", ["create", "stop"])
async def test_ac26_an_exhausted_shutdown_budget_suggests_force_colab(env, caplog, case):
    """The sessions left at the end of the budget come with the command that stops them."""
    caplog.set_level(logging.DEBUG)
    b, m = env.new(shutdown_timeout_seconds=0.3)
    request = None
    if case == "create":
        b.hold("create")
        request = env.spawn(m.acquire())
        await asyncio.wait_for(b.reached["create"].wait(), 1)
        name = first_session(b)
    else:
        name = (await idle_session(m)).session_name
        b.hold("stop")
    await asyncio.wait_for(m.shutdown(), 3)
    assert_suggests_the_command(caplog, name)
    b.gates[case].set()
    await eventually(lambda: not b.server, 1, "session removed after the gate opened")
    if request is not None:
        await settle([request])


async def test_ac26_a_failed_stop_suggests_force_colab(env, caplog):
    """A stop that raises is logged with the command that stops the session."""
    caplog.set_level(logging.DEBUG)
    b, m = env.new()
    name = (await idle_session(m)).session_name
    b.fail["stop"] = OSError("boom")
    await asyncio.wait_for(m.shutdown(), 3)
    assert_suggests_the_command(caplog, name)
