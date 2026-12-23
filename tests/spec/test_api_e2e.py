"""A real server process against the fake Colab API, `colab` and an `ssh` that checks
the session record."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from pathlib import Path

import httpx
import pytest

from tests.spec.api_fakes import PROJECT, render_checked_ssh
from tests.spec.api_support import (
    PROJECT_ENV,
    SETUP_TEXTS,
    assert_no_secrets,
    read_api,
    tunnels,
    wait_requests,
)
from tests.spec.fake_scripts import (
    hold,
    is_reaped,
    leftover_sessions,
    read_calls,
    release,
    start_pids,
)
from tests.spec.test_orphan_e2e import Service, chat_ends_with_done

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ApiService(Service):
    """`serve` with the checking `ssh`; the project comes from the environment,
    from `.env` in the working folder, or from nowhere."""

    def __init__(self, tmp_path: Path, project_from: str | None = "environment"):
        super().__init__(tmp_path)
        checked = tmp_path / "checked-ssh"
        render_checked_ssh(self.workdir, checked, tmp_path / "sshbin" / "ssh")
        self.env["PATH"] = f"{checked}{os.pathsep}{self.env['PATH']}"
        if project_from != "environment":
            del self.env[PROJECT_ENV]
        if project_from == "dotenv":
            (self.cwd / ".env").write_text(f"{PROJECT_ENV}={PROJECT}\n")

    @property
    def session_file(self) -> Path:
        return Path(self.env["HOME"]) / ".config" / "colab-cli" / "sessions.json"

    def warnings(self) -> list[str]:
        """WARNING records of the server output, each with its continuation lines."""
        records, current = [], None
        for line in self.output().splitlines():
            if any(level in line for level in LEVELS):
                current = None
                if "WARNING" in line:
                    records.append(line)
                    current = len(records) - 1
            elif current is not None:
                records[current] += "\n" + line
        return records


async def wait_until(condition, timeout: float, message) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, message()
        await asyncio.sleep(0.05)


# --------------------------------------------------------------------------- AC-3

async def test_ac3_without_a_project_the_service_runs_and_says_what_to_do(tmp_path):
    """The service starts, warns, and answers a chat request with 503 and the setup steps."""
    service = ApiService(tmp_path, project_from=None)
    try:
        service.start()
        await service.health(time.monotonic() + 30)
        await wait_until(
            lambda: any(PROJECT_ENV in w for w in service.warnings()), 10,
            lambda: f"no WARNING names the setting:\n{service.output()}")
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{service.url}/v1/chat/completions", json=payload, timeout=30)
        assert response.status_code == 503, response.text
        for text in SETUP_TEXTS:
            assert text in str(response.json()["detail"])
        assert not (service.workdir / "api.jsonl").exists()
        assert not [r for r in read_calls(service.workdir) if r["cmd"].startswith("legacy_")]
    finally:
        service.cleanup()


# --------------------------------------------------------------------------- AC-31

@pytest.mark.parametrize("project_from", ["environment", "dotenv"])
async def test_ac31_the_project_reaches_the_api_and_a_long_session_survives(
        tmp_path, project_from):
    """A lost record and a dead tunnel are recovered with a new token, without a new GPU."""
    service = ApiService(tmp_path, project_from)
    try:
        service.start()
        await service.health(time.monotonic() + 30)
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(f"{service.url}/admin/prewarm", json={}, timeout=30)
        assert response.status_code == 200, response.text
        requests = read_api(service.workdir)
        assert requests
        assert {r["headers"].get("x-goog-user-project") for r in requests} == {PROJECT}

        first_token = tunnels(service.workdir)[0]["entry"]["token"]
        service.session_file.unlink()
        tunnel = start_pids(service.workdir, "tunnel")[-1]
        os.kill(tunnel, signal.SIGKILL)
        await wait_until(lambda: is_reaped(tunnel), 5,
                         lambda: "the dead tunnel was not collected")

        (service.workdir / "stream_stop").touch()
        await chat_ends_with_done(service)
        assert len(start_pids(service.workdir, "new")) == 1
        assert len(tunnels(service.workdir)) >= 2
        assert tunnels(service.workdir)[-1]["entry"]["token"] != first_token

        async with httpx.AsyncClient(trust_env=False) as client:
            for path in ("/health", "/admin/status"):
                answer = await client.get(f"{service.url}{path}", timeout=5)
                assert answer.status_code == 200, answer.text
                assert_no_secrets(answer.text, path)

        await service.terminate(15)
        assert leftover_sessions(service.workdir) == []
        assert_no_secrets(service.output(), "the server output")
    finally:
        service.cleanup()


# --------------------------------------------------------------------------- AC-32

async def test_ac32_a_crash_during_creation_is_cleaned_up_after_a_restart(tmp_path):
    """A machine whose creation was cut short is stopped by the next start, unasked."""
    service = ApiService(tmp_path)
    try:
        hold(service.workdir, "new")
        service.start()
        await service.health(time.monotonic() + 30)
        async with httpx.AsyncClient(trust_env=False) as client:
            request = asyncio.ensure_future(
                client.post(f"{service.url}/admin/prewarm", json={}, timeout=None))
            try:
                polls = await wait_requests(service.workdir, "poll", timeout=20)
                service.crash()
                os.kill(polls[0]["pid"], signal.SIGKILL)
                await asyncio.wait([request], timeout=5)
            finally:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
        assert len(leftover_sessions(service.workdir)) == 1

        release(service.workdir, "new")
        restarted = time.monotonic()
        service.start()
        await wait_until(
            lambda: not leftover_sessions(service.workdir),
            restarted + 10 - time.monotonic(),
            lambda: f"the machine was not stopped:\n{service.output()}")
        assert len(start_pids(service.workdir, "new")) == 1
    finally:
        service.cleanup()
