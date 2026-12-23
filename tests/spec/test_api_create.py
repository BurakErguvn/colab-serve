"""Creating a GPU machine through the Colab API: one request, then wait for the outcome.

A refusal means that there is no machine. Every other failure may have left one
behind, so it is deleted once and our record of it is kept.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import stat
import time
import uuid
from datetime import datetime, timezone

import pytest

from colab_serve.colab_driver import ColabDriverError, QuotaUnavailableError
from tests.spec.api_support import (
    API_URL,
    COLAB_URL,
    PROJECT_ENV,
    WAIT,
    assert_no_secrets,
    chain_text,
    mutate,
    ops,
    requests_of,
    servers,
    session_entries,
    session_file,
    wait_requests,
)
from tests.spec.fake_scripts import free_port, is_reaped, wait_record


def body(accelerator: str, shape: str = "SHAPE_STANDARD") -> dict:
    return {"runtimeSpec": {
        "variant": "VARIANT_GPU", "accelerator": accelerator, "shape": shape}}


async def failed_create(rig, backend=None) -> ColabDriverError:
    with pytest.raises(ColabDriverError) as info:
        await rig.create(backend or rig.backend())
    return info.value


async def finish(task) -> None:
    """Cancel a task that a failed assertion may have left running."""
    task.cancel()
    await asyncio.wait([task], timeout=5)


# --------------------------------------------------------------------------- AC-9

async def test_ac9_one_request_creates_the_machine(rig):
    """One POST, named after the session, with a UUID4 request id and the machine shape."""
    await rig.create(rig.backend())
    assert ops(rig.workdir, "create") == 1
    (request,) = requests_of(rig.workdir, "create")
    assert request["query"]["runtimeId"] == "s1"
    assert uuid.UUID(request["query"]["requestId"]).version == 4
    assert request["body"] == body("L4")


@pytest.mark.parametrize("gpu,high_mem,shape", [
    ("A100", True, "SHAPE_HIGHMEM"),
    ("A100", False, "SHAPE_STANDARD"),
    ("L4", True, "SHAPE_STANDARD"),
])
async def test_ac9_the_shape_follows_the_memory_setting_except_on_l4(
        rig, gpu, high_mem, shape):
    """High memory is asked for only when wanted, and never for an L4."""
    await rig.create(rig.backend(), gpu=gpu, high_mem=high_mem)
    (request,) = requests_of(rig.workdir, "create")
    assert request["body"] == body(gpu, shape)


async def test_ac9_every_creation_has_its_own_request_id(rig):
    """Two creations never share a request id."""
    backend = rig.backend()
    await rig.create(backend, "s1")
    await rig.create(backend, "s2")
    ids = [r["query"]["requestId"] for r in requests_of(rig.workdir, "create")]
    assert len(set(ids)) == 2


# --------------------------------------------------------------------------- AC-10

OTHER = {
    "name": "other", "token": "other-token", "url": "https://example.invalid",
    "endpoint": "gpu-l4-s-other", "token_expires_at": "2030-01-01T00:00:00+00:00",
    "variant": "GPU", "accelerator": "L4", "machine_shape": "STANDARD",
}


def mode() -> int:
    return stat.S_IMODE(session_file().stat().st_mode)


def minutes_left(name: str = "s1") -> float:
    ends = datetime.fromisoformat(session_entries()[name]["token_expires_at"])
    return (ends - datetime.now(timezone.utc)).total_seconds() / 60


async def test_ac10_the_record_is_added_to_the_session_file_and_made_private(rig):
    """The new record keeps other sessions as they were and leaves the file at 0600."""
    path = session_file()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"other": OTHER}))
    path.chmod(0o644)

    await rig.create(rig.backend())

    entries = session_entries()
    assert entries["other"] == OTHER
    entry = entries["s1"]
    assert entry["endpoint"] == "s1"
    assert entry["variant"] == "GPU"
    assert entry["accelerator"] == "L4"
    assert entry["token"].startswith("TOKEN-SECRET-")
    assert entry["url"].endswith(".colab.dev")
    assert mode() == 0o600


async def test_ac10_a_new_session_file_is_private(rig):
    """A session file that did not exist is created with mode 0600."""
    assert not session_file().exists()
    await rig.create(rig.backend())
    assert mode() == 0o600


@pytest.mark.parametrize("ttl,low,high", [(None, 55, 65), ("60", 9, 11)],
                         ids=["one-hour-token", "nearly-expired-token"])
async def test_ac10_the_recorded_expiry_is_at_least_ten_minutes_away(rig, ttl, low, high):
    """The later of the API's expiry and now plus ten minutes is recorded."""
    if ttl is not None:
        rig.write("token_ttl", ttl)
    await rig.create(rig.backend())
    assert low <= minutes_left() <= high


EXPIRY = 'expireTime=ends.strftime("%Y-%m-%dT%H:%M:%S.%f") + "789Z"))'
OTHER_FORMS = {
    "no-fraction": 'expireTime=ends.strftime("%Y-%m-%dT%H:%M:%SZ")))',
    "milliseconds": 'expireTime=ends.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"))',
    "microseconds": 'expireTime=ends.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"))',
    "offset": ('expireTime=ends.astimezone(timezone(timedelta(hours=3)))'
               '.strftime("%Y-%m-%dT%H:%M:%S+03:00")))'),
}


@pytest.mark.parametrize("form", OTHER_FORMS.values(), ids=OTHER_FORMS.keys())
async def test_ac10_every_timestamp_form_of_the_api_is_understood(rig, form):
    """Expiry times with 0, 3 or 6 fraction digits, or an offset, are read correctly."""
    mutate(rig.workdir, "auth", EXPIRY, form)
    await rig.create(rig.backend())
    assert 55 <= minutes_left() <= 65


# --------------------------------------------------------------------------- AC-11

@pytest.mark.parametrize("name", ["My_s1", "1s", "s1-", "a" * 64],
                         ids=["capital-underscore", "leading-digit", "trailing-hyphen",
                              "64-characters"])
async def test_ac11_a_name_the_api_would_reject_is_refused_locally(rig, name):
    """An invalid machine name sends nothing and names the prefix setting."""
    with pytest.raises(ColabDriverError) as info:
        await rig.create(rig.backend(), name)
    assert not isinstance(info.value, QuotaUnavailableError)
    assert "COLAB_SERVE_SESSION_PREFIX" in str(info.value)
    assert not (rig.workdir / "api.jsonl").exists()
    assert rig.state_files() == []
    assert session_entries() == {}


async def test_ac11_a_name_of_63_characters_is_accepted(rig):
    """The longest allowed name is sent as it is."""
    await rig.create(rig.backend(), "a" * 63)
    assert servers(rig.workdir) == ["a" * 63]


# --------------------------------------------------------------------------- AC-12

async def test_ac12_the_operation_is_polled_until_it_is_done(rig):
    """A creation that takes a while is asked about roughly once a second."""
    rig.write("hold_new")
    task = asyncio.ensure_future(rig.backend().create_session("s1", "L4", False))
    try:
        await wait_requests(rig.workdir, "create")
        await asyncio.sleep(2.5)  # the length of the allocation itself
        assert not task.done()
        rig.remove("hold_new")
        await asyncio.wait_for(task, WAIT)
    finally:
        await finish(task)
    assert 2 <= ops(rig.workdir, "poll") <= 6
    assert ops(rig.workdir, "create") == 1


@pytest.mark.parametrize("fault", [{"raise": "x"}, {"http": 503}, {"http": 429}],
                         ids=["network", "503", "429"])
async def test_ac12_a_passing_poll_error_does_not_give_up_the_machine(rig, fault):
    """Network errors, 429 and 5xx while waiting are simply asked again."""
    rig.fault("poll", **fault)
    task = asyncio.ensure_future(rig.backend().create_session("s1", "L4", False))
    try:
        await wait_requests(rig.workdir, "poll", 2)  # the first has failed by now
        rig.remove("fault_poll")
        await asyncio.wait_for(task, WAIT)
    finally:
        await finish(task)
    assert ops(rig.workdir, "create") == 1
    assert ops(rig.workdir, "delete") == 0
    assert servers(rig.workdir) == ["s1"]


# --------------------------------------------------------------------------- AC-13

REFUSALS = {
    "no-runtimes": (dict(code=9, reason="NO_RUNTIMES"), True, ["NO_RUNTIMES"]),
    "too-many": (dict(code=9, reason="TOO_MANY_ACTIVE_RUNTIMES"), True,
                 ["TOO_MANY_ACTIVE_RUNTIMES", COLAB_URL]),
    "invalid-argument": (dict(code=3), True, []),
    "resource-exhausted": (dict(code=8), False, []),
    "already-exists": (dict(code=6), False, []),
    "permission-denied": (dict(code=7), False, []),
}


def check_refused(rig, error, quota: bool, expected: list[str]) -> None:
    assert isinstance(error, QuotaUnavailableError) == quota, f"{error!r}"
    for text in ["L4", *expected]:
        assert text in str(error)
    assert ops(rig.workdir, "create") == 1
    assert ops(rig.workdir, "delete") == 0
    assert rig.state_files() == []


@pytest.mark.parametrize("refusal,quota,expected", REFUSALS.values(), ids=REFUSALS.keys())
async def test_ac13_a_refused_operation_leaves_nothing_behind(rig, refusal, quota, expected):
    """Capacity refusals allow a fallback GPU, the others do not; nothing is deleted."""
    rig.refuse(**refusal)
    check_refused(rig, await failed_create(rig), quota, expected)


@pytest.mark.parametrize("status,quota", [(400, True), (429, False), (409, False)])
async def test_ac13_a_refused_request_leaves_nothing_behind(rig, status, quota):
    """An HTTP error answer to the creation is sorted the same way."""
    rig.fault("create", http=status, body="refused")
    check_refused(rig, await failed_create(rig), quota, [])


@pytest.mark.parametrize("reason", ["projects/123456789 is busy", "X" * 64],
                         ids=["free-text", "too-long"])
async def test_ac13_an_unexpected_reason_is_replaced_by_the_code(rig, reason):
    """Only a short upper-case reason is repeated; otherwise the code is named."""
    rig.refuse(9, reason=reason, message="free text 987654321")
    error = await failed_create(rig)
    message = str(error)
    assert isinstance(error, QuotaUnavailableError)
    assert reason not in message
    assert "987654321" not in message
    assert "FAILED_PRECONDITION" in message or re.search(r"\b9\b", message), message


# --------------------------------------------------------------------------- AC-14

def denial(code: int, status: str, reason: str) -> dict:
    return {"error": {
        "code": code, "status": status,
        "message": "... project 123456789 ...",
        "details": [{"reason": reason, "metadata": {"consumer": "projects/123456789"}}]}}


DENIALS = {
    "service-disabled": (403, denial(403, "PERMISSION_DENIED", "SERVICE_DISABLED"),
                         "SERVICE_DISABLED"),
    "consumer-invalid": (400, denial(400, "INVALID_ARGUMENT", "CONSUMER_INVALID"),
                         "CONSUMER_INVALID"),
    "user-project-denied": (403, denial(403, "PERMISSION_DENIED", "USER_PROJECT_DENIED"),
                            "USER_PROJECT_DENIED"),
    "resource-project-invalid": (
        400, denial(400, "INVALID_ARGUMENT", "RESOURCE_PROJECT_INVALID"),
        "RESOURCE_PROJECT_INVALID"),
    "plain-403": (403, "Forbidden for project 123456789", None),
    "unauthenticated": (401, "Unauthorized for project 123456789", None),
}


def check_project_refusal(rig, error, reason: str | None) -> None:
    assert not isinstance(error, QuotaUnavailableError), f"{error!r}"
    message = str(error)
    assert PROJECT_ENV in message
    assert API_URL in message
    if reason is not None:
        assert reason in message
    assert "123456789" not in chain_text(error)
    assert_no_secrets(chain_text(error), "the error")
    assert ops(rig.workdir, "create") == 1
    assert ops(rig.workdir, "delete") == 0
    assert rig.state_files() == []


@pytest.mark.parametrize("status,answer,reason", DENIALS.values(), ids=DENIALS.keys())
async def test_ac14_a_project_problem_says_what_to_set_up(rig, status, answer, reason):
    """Project errors name the setting and the API page, and never the project number."""
    rig.fault("create", http=status, body=answer)
    check_project_refusal(rig, await failed_create(rig), reason)


@pytest.mark.parametrize("code,reason", [
    (7, None), (16, None), (9, "SERVICE_DISABLED"), (3, "USER_PROJECT_DENIED"),
], ids=["permission-denied", "unauthenticated", "reason-before-code-9",
        "reason-before-code-3"])
async def test_ac14_a_project_problem_in_the_operation_is_the_same(rig, code, reason):
    """A project reason or a permission code in the operation is not a capacity refusal."""
    rig.refuse(code, reason=reason, message="project 123456789")
    check_project_refusal(rig, await failed_create(rig), reason)


# --------------------------------------------------------------------------- AC-15, AC-16

async def check_possibly_created(rig, backend, error) -> None:
    """One delete, the record stays, and a machine that shows up late is found and stopped."""
    assert not isinstance(error, QuotaUnavailableError), f"{error!r}"
    assert ops(rig.workdir, "create") == 1
    assert ops(rig.workdir, "delete") == 1
    assert servers(rig.workdir) == []
    assert rig.state_files(), "the record was removed"

    rig.remove("fault_create", "fault_poll", "refuse", "store_broken", "hold_new")
    rig.add_server("s1")
    found = await asyncio.wait_for(backend.list_sessions(), WAIT)
    assert [s.session_name for s in found] == ["s1"]
    assert found[0].tier is None
    await asyncio.wait_for(backend.stop_session("s1"), WAIT)
    assert servers(rig.workdir) == []
    assert rig.state_files() == []


UNKNOWN_OUTCOMES = {
    "network-error": lambda rig: rig.fault("create", **{"raise": "x", "after": True}),
    "503": lambda rig: rig.fault("create", http=503, after=True),
    "unreadable-answer": lambda rig: rig.fault(
        "create", http=200, body="<html>", after=True),
    "poll-404": lambda rig: rig.fault("poll", http=404),
    "poll-403": lambda rig: rig.fault("poll", http=403),
    "operation-cancelled": lambda rig: rig.refuse(1),
    "operation-unknown": lambda rig: rig.refuse(2),
    "operation-deadline": lambda rig: rig.refuse(4),
    "operation-internal": lambda rig: rig.refuse(13),
    "operation-unavailable": lambda rig: rig.refuse(14),
    "operation-data-loss": lambda rig: rig.refuse(15),
    "no-connection-info": lambda rig: mutate(
        rig.workdir, "auth", "connectionInfo=dict(token=", "ignored=dict(token="),
    "record-not-writable": lambda rig: rig.write("store_broken"),
}


@pytest.mark.parametrize("break_it", UNKNOWN_OUTCOMES.values(), ids=UNKNOWN_OUTCOMES.keys())
async def test_ac15_an_uncertain_outcome_is_deleted_once_and_remembered(rig, break_it):
    """When a machine may exist, one DELETE is sent and the record is kept."""
    break_it(rig)
    backend = rig.backend()
    error = await failed_create(rig, backend)
    await check_possibly_created(rig, backend, error)


async def test_ac16_a_script_that_dies_is_an_uncertain_outcome(rig):
    """A creation whose process is killed without a result is treated the same way."""
    rig.write("hold_new")
    backend = rig.backend()
    task = asyncio.ensure_future(backend.create_session("s1", "L4", False))
    try:
        polls = await wait_requests(rig.workdir, "poll")
        os.kill(polls[0]["pid"], signal.SIGKILL)
        with pytest.raises(ColabDriverError) as info:
            await asyncio.wait_for(task, WAIT)
    finally:
        await finish(task)
    await check_possibly_created(rig, backend, info.value)


# --------------------------------------------------------------------------- AC-17

async def test_ac17_an_allocation_that_takes_too_long_is_given_up(rig):
    """At the time limit the process is killed, one DELETE is sent and a fallback is allowed."""
    rig.write("hold_new")
    backend = rig.backend(allocation_timeout_seconds=1)
    started = time.monotonic()
    with pytest.raises(QuotaUnavailableError):
        await rig.create(backend)
    elapsed = time.monotonic() - started
    assert 1.0 <= elapsed <= 10.0, f"gave up after {elapsed:.2f}s"
    (request,) = requests_of(rig.workdir, "create")
    assert is_reaped(request["pid"]), "the process was not killed and collected"
    assert ops(rig.workdir, "delete") == 1
    assert rig.state_files(), "the record was removed"

    rig.add_server("s1")
    found = await asyncio.wait_for(backend.list_sessions(), WAIT)
    assert [s.session_name for s in found] == ["s1"]


# --------------------------------------------------------------------------- AC-18

async def cancel_and_collect(task, pid: int) -> None:
    task.cancel()
    _, pending = await asyncio.wait([task], timeout=2)
    assert not pending, "the call did not finish within 2s after cancellation"
    assert task.cancelled(), "the call did not end with CancelledError"
    assert is_reaped(pid), f"process {pid} was not killed and collected"


async def test_ac18_a_cancelled_creation_sends_no_delete_and_is_found_later(rig):
    """Cancelling while waiting kills the process only; the machine is found by name later."""
    rig.write("hold_new")
    backend = rig.backend()
    task = asyncio.ensure_future(backend.create_session("s1", "L4", False))
    try:
        polls = await wait_requests(rig.workdir, "poll")
        await cancel_and_collect(task, polls[0]["pid"])
    finally:
        await finish(task)
    assert ops(rig.workdir, "delete") == 0
    rig.remove("hold_new")
    found = await asyncio.wait_for(backend.list_sessions(), WAIT)
    assert [s.session_name for s in found] == ["s1"]


@pytest.mark.parametrize("command", ["stop", "sessions", "refresh"],
                         ids=["stop", "list", "tunnel-refresh"])
async def test_ac18_cancelling_another_api_call_collects_its_process(checked_rig, command):
    """A cancelled stop, list or connection refresh leaves no process behind."""
    rig = checked_rig
    backend = rig.backend()
    await rig.create(backend)
    rig.write(f"hold_{command}")
    calls = {
        "stop": lambda: backend.stop_session("s1"),
        "sessions": lambda: backend.list_sessions(),
        "refresh": lambda: backend.open_tunnel("s1", free_port(), 18080),
    }
    task = asyncio.ensure_future(calls[command]())
    try:
        record = await wait_record(rig.workdir, command)
        await cancel_and_collect(task, record["pid"])
    finally:
        await finish(task)
    assert not (rig.workdir / "tunnels.jsonl").exists()
