"""Isolation for the spec tests: no user environment, no real external tools."""

from __future__ import annotations

import os

import pytest
import pytest_asyncio

from tests.spec.fake_scripts import render_shims
from tests.spec.shutdown_support import Env

# Tools that must never be reached from a test. They are shadowed by shims that
# fail; tests that need a fake `ssh` put their own directory in front.
SHADOWED_TOOLS = ("colab", "ssh", "systemctl", "launchctl", "loginctl")


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("COLAB_SERVE_"):
            monkeypatch.delenv(key)
    shim_dir = tmp_path / "shims"
    render_shims(shim_dir, SHADOWED_TOOLS)
    monkeypatch.setenv("PATH", f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)


@pytest_asyncio.fixture
async def env():
    e = Env()
    yield e
    await e.close()
