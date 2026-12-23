"""Shared by all tests."""

from __future__ import annotations

import pytest

from tests.api_fakes import PROJECT


@pytest.fixture(autouse=True)
def _temporary_home(tmp_path_factory, monkeypatch):
    """Keep session records out of the real home directory, for child processes as well.

    COLAB_SERVE_STATE_DIR would not do: some tests clear these variables or check the default.
    """
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(autouse=True)
def _google_cloud_project(monkeypatch):
    monkeypatch.setenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", PROJECT)
