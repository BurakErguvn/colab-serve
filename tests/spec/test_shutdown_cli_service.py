"""Server lifespan, CLI shutdown settings and service unit files for the shutdown fix."""

from __future__ import annotations

import asyncio
import plistlib
import re

import httpx
import pytest
import uvicorn

import colab_serve.cli as cli
from colab_serve.server import create_app
from colab_serve.service import render_launchd_plist, render_systemd_unit
from tests.spec.fake_scripts import render_colab
from tests.spec.shutdown_support import LedgerBackend, settings

# The third argument of the unit renderers is the PATH value for the service.
SERVICE_PATH = "/usr/local/bin:/usr/bin:/bin"


# -------------------------------------------------------------------------- AC-16

async def test_ac16_lifespan_exit_stops_the_session_even_if_closing_http_fails():
    """A failing HTTP client close must not prevent the manager from stopping its session."""
    b = LedgerBackend()
    app = create_app(settings(), b)
    try:
        async with asyncio.timeout(15):
            async with app.router.lifespan_context(app):
                await asyncio.wait_for(app.state.manager.prewarm(), 2)

                async def failing_close():
                    raise RuntimeError("close failed")

                app.state.http_client.aclose = failing_close
    except Exception:  # whether the error propagates is not specified
        pass
    assert not b.server
    assert b.n("stop") == 1


# -------------------------------------------------------------------------- AC-17

@pytest.mark.parametrize("graceful,total,expected", [(30, 20, 10), (7, 50, 7), (30, 4, 0)])
def test_ac17_serve_passes_the_graceful_wait_to_uvicorn(
        monkeypatch, tmp_path, graceful, total, expected):
    """The wait for in-flight replies is the smaller of the setting and the budget minus 10 s."""
    workdir = tmp_path / "fake"
    colab = render_colab(workdir)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    monkeypatch.setenv("COLAB_SERVE_COLAB_BINARY", str(colab))
    monkeypatch.setenv("COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS", str(graceful))
    monkeypatch.setenv("COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS", str(total))
    captured = []

    def fake_run(self, sockets=None):
        captured.append(self.config.timeout_graceful_shutdown)
        self.started = True

    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    assert cli.main(["serve"]) == 0
    assert captured == [expected]


def test_ac17_stop_waits_longer_than_the_shutdown_budget(monkeypatch, tmp_path):
    """`colab-serve stop` waits for the reply at least the shutdown budget plus 10 seconds."""
    workdir = tmp_path / "fake"
    colab = render_colab(workdir)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    monkeypatch.setenv("COLAB_SERVE_COLAB_BINARY", str(colab))
    monkeypatch.setenv("COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS", "7")
    monkeypatch.setenv("COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS", "50")
    seen = []

    def fake_post(*args, **kwargs):
        seen.append(kwargs.get("timeout"))
        raise httpx.ConnectError("offline")

    def no_network(self, request):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(cli.httpx, "post", fake_post)
    # Belt and braces: no request may leave this process even if `post` is bypassed.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)
    try:
        cli.main(["stop"])
    except SystemExit:
        pass
    assert seen, "stop did not call httpx.post"
    timeout = seen[0]
    if isinstance(timeout, httpx.Timeout):
        timeout = timeout.read
    assert timeout is not None and timeout >= 60


# -------------------------------------------------------------------------- AC-18

def test_ac18_defaults_fit_inside_the_service_stop_timeout(tmp_path):
    """The default budgets leave room inside the service manager's stop timeout."""
    s = settings()
    assert s.graceful_shutdown_seconds == 30
    assert s.shutdown_timeout_seconds == 40.0
    assert s.shutdown_usage_timeout_seconds == 5.0

    unit = render_systemd_unit(["colab-serve", "serve"], tmp_path, SERVICE_PATH)
    match = re.search(r"^TimeoutStopSec=(\d+)s?\s*$", unit, re.MULTILINE)
    assert match, "systemd unit has no TimeoutStopSec line"
    stop_timeout = int(match.group(1))
    assert stop_timeout == 45
    assert s.shutdown_timeout_seconds + 5 <= stop_timeout
    assert s.graceful_shutdown_seconds + 10 <= s.shutdown_timeout_seconds


def test_ac18_launchd_plist_sets_exit_timeout(tmp_path):
    """The launchd plist states the same 45 second stop timeout explicitly."""
    data = render_launchd_plist(
        ["colab-serve", "serve"], tmp_path, SERVICE_PATH, tmp_path / "service.log")
    assert plistlib.loads(data)["ExitTimeOut"] == 45
