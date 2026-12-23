"""Tokens, machine addresses and the project id stay out of logs, errors, records
and command lines, whatever the API or the `colab` tool answers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys

import pytest

from colab_serve.colab_driver import ColabDriverError
from tests.spec.api_fakes import PROJECT
from tests.spec.api_support import (
    WAIT,
    assert_no_secrets,
    chain_text,
    log_text,
    mutate,
    our_records,
    read_api,
    session_entries,
)
from tests.spec.fake_scripts import free_port, read_calls

# The four texts that must not travel, as they would appear in an answer.
LEAK = (f"ya29.OAUTH-SECRET TOKEN-SECRET-9 https://8080-x-a.us-west4.prod.r.colab.dev "
        f"{PROJECT}")

# What `colab upload` and `colab ssh` print when the proxy answers with an error.
NOISY = ("boom 404 for url: https://8080-x-a.us-west4.prod.r.colab.dev/api"
         "?colab-runtime-proxy-token=TOKEN-SECRET-9&a=1 "
         "host='8080-x-a.us-west4.prod.r.colab.dev'")


def assert_private(rig, caplog, capfd, error: BaseException | None = None) -> None:
    assert_no_secrets("".join(capfd.readouterr()), "the output of the process")
    assert_no_secrets(log_text(caplog), "a log record")
    if error is not None:
        assert_no_secrets(chain_text(error), "an error or its cause")
    for path in rig.state_files():
        assert_no_secrets(path.read_text(errors="replace"), f"the record {path.name}")
    argvs = [r["argv"] for r in [*read_api(rig.workdir), *read_calls(rig.workdir)]]
    assert_no_secrets(json.dumps(argvs), "a command line")


# --------------------------------------------------------------------------- AC-27

async def test_ac27_a_whole_session_leaks_nothing(checked_rig, caplog, capfd):
    """Create, set up, connect, list and stop, with debug logging on."""
    caplog.set_level(logging.DEBUG)
    rig = checked_rig
    backend = rig.backend()
    await rig.create(backend)
    assert session_entries()["s1"]["token"].startswith("TOKEN-SECRET-")
    await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier()), 30)
    handle = await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 20)
    assert_private(rig, caplog, capfd)
    await asyncio.wait_for(backend.list_sessions(), WAIT)
    await asyncio.wait_for(backend.stop_session("s1", handle), WAIT)
    assert_private(rig, caplog, capfd)


def error_answer(reason: str) -> dict:
    return {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": LEAK,
                      "details": [{"reason": reason, "metadata": {"consumer": LEAK}}]}}


def add_crash(rig) -> None:
    """Make the fake session write the secrets to stderr, then fail with an error that
    `except Exception` does not catch."""
    mutate(rig.workdir, "auth", '        if "raise" in fault:',
           '        if "crash" in fault:\n'
           '            (D / "crashed").touch()\n'
           '            print(fault["crash"], file=sys.stderr, flush=True)\n'
           '            raise type("Crash", (BaseException,), {})(fault["crash"])\n'
           '        if "raise" in fault:')


def crash(rig, op: str) -> None:
    add_crash(rig)
    rig.fault(op, crash=LEAK)


def network_after_and_failed_delete(rig) -> None:
    rig.fault("create", **{"raise": LEAK, "after": True})
    rig.fault("delete", http=500, body=LEAK)


CREATE_FAILURES = {
    "refused": lambda rig: rig.write("refuse", json.dumps({
        "code": 9, "message": LEAK,
        "details": [{"reason": "NO_RUNTIMES", "metadata": {"consumer": LEAK}}]})),
    "reason-is-free-text": lambda rig: rig.refuse(9, reason=LEAK, message=LEAK),
    "project-denied": lambda rig: rig.fault(
        "create", http=403, body=error_answer("SERVICE_DISABLED")),
    "bad-request-text": lambda rig: rig.fault("create", http=400, body=LEAK),
    "network": lambda rig: rig.fault("create", **{"raise": LEAK, "after": True}),
    "server-error": lambda rig: rig.fault("create", http=503, body=LEAK, after=True),
    "unreadable": lambda rig: rig.fault("create", http=200, body=LEAK, after=True),
    "poll-not-found": lambda rig: rig.fault("poll", http=404, body=LEAK),
    "operation-internal": lambda rig: rig.refuse(13, message=LEAK),
    "failed-delete": network_after_and_failed_delete,
    "script-traceback": lambda rig: crash(rig, "create"),
}


@pytest.mark.parametrize("break_it", CREATE_FAILURES.values(), ids=CREATE_FAILURES.keys())
async def test_ac27_a_failed_creation_leaks_nothing(rig, caplog, capfd, break_it):
    """Refusals and uncertain outcomes do not repeat what the API or the script wrote."""
    caplog.set_level(logging.DEBUG)
    break_it(rig)
    with pytest.raises(ColabDriverError) as info:
        await rig.create(rig.backend())
    if break_it is CREATE_FAILURES["script-traceback"]:
        assert (rig.workdir / "crashed").exists(), "the injected crash was not reached"
    assert_private(rig, caplog, capfd, info.value)


@pytest.mark.parametrize("op,fault", [
    ("get", {"http": 500, "body": LEAK}),
    ("get", {"http": 200, "body": LEAK}),
    ("get", {"raise": LEAK}),
    ("get", {"crash": LEAK}),
    ("list", {"http": 500, "body": LEAK}),
    ("list", {"http": 200, "body": LEAK}),
    ("list", {"http": 200, "body": {"runtimes": LEAK}}),
    ("list", {"raise": LEAK}),
    ("list", {"crash": LEAK}),
], ids=["tunnel-500", "tunnel-unreadable", "tunnel-network", "tunnel-traceback",
        "list-500", "list-unreadable", "list-wrong-shape", "list-network",
        "list-traceback"])
async def test_ac27_a_failed_refresh_or_listing_leaks_nothing(
        checked_rig, caplog, capfd, op, fault):
    """Errors of the connection refresh and of the listing are not passed on as they are."""
    caplog.set_level(logging.DEBUG)
    rig = checked_rig
    backend = rig.backend()
    await rig.create(backend)
    if "crash" in fault:
        add_crash(rig)
    rig.fault(op, **fault)
    with pytest.raises(ColabDriverError) as info:
        if op == "get":
            await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), WAIT)
        else:
            await asyncio.wait_for(backend.list_sessions(), WAIT)
    if "crash" in fault:
        assert (rig.workdir / "crashed").exists(), "the injected crash was not reached"
    assert_private(rig, caplog, capfd, info.value)


@pytest.mark.parametrize("fault", [
    {"http": 500, "body": LEAK}, {"raise": LEAK}, {"crash": LEAK},
], ids=["500", "network", "traceback"])
async def test_ac27_a_failed_stop_leaks_nothing(rig, caplog, capfd, fault):
    """The warning about a failed delete holds nothing secret."""
    caplog.set_level(logging.DEBUG)
    backend = rig.backend()
    await rig.create(backend)
    if "crash" in fault:
        add_crash(rig)
    rig.fault("delete", **fault)
    await asyncio.wait_for(backend.stop_session("s1"), WAIT)
    if "crash" in fault:
        assert (rig.workdir / "crashed").exists(), "the injected crash was not reached"
    assert our_records(caplog, logging.WARNING)
    assert_private(rig, caplog, capfd)


@pytest.mark.parametrize("command", ["upload", "ssh"])
async def test_ac27_the_output_of_the_colab_tool_is_redacted(rig, caplog, capfd, command):
    """Proxy tokens and machine host names are hidden; the rest of the message stays."""
    caplog.set_level(logging.DEBUG)
    backend = rig.backend()
    await rig.create(backend)
    rig.write(f"fail_{command}", NOISY)
    with pytest.raises(ColabDriverError) as info:
        await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier()), 30)
    assert "boom 404" in str(info.value)
    assert_private(rig, caplog, capfd, info.value)


async def test_ac27_the_output_of_a_failing_tunnel_is_redacted(
        rig, monkeypatch, tmp_path, caplog, capfd):
    """What the tunnel process prints is redacted before it reaches a log or an error."""
    caplog.set_level(logging.DEBUG)
    bindir = tmp_path / "noisy-ssh"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(f"#!{sys.executable}\nimport sys\nsys.exit({NOISY!r})\n")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    backend = rig.backend()
    await rig.create(backend)
    with pytest.raises(ColabDriverError) as info:
        await asyncio.wait_for(backend.open_tunnel("s1", free_port(), 18080), 45)
    assert "boom 404" in str(info.value), "the rest of the output was dropped"
    assert_private(rig, caplog, capfd, info.value)
