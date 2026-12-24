"""Which llama.cpp release the VM script installs, and how.

Covers the newest release by default, a release chosen with the setting, releases
that are still being uploaded, and leftovers of an earlier installation.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from tests.spec.llama_version_support import (
    LIST_URL,
    Release,
    asset_url,
    fake_machine,
    load_vm,
    marker,
    package_name,
    tag_url,
    web,  # noqa: F401  (fixture)
)


def assert_installed(vm: dict, server: Path, version: str, cuda: str) -> None:
    """`server` is the executable of that package and its CUDA library is installed."""
    assert isinstance(server, Path)
    assert server.name == "llama-server"
    assert server.is_relative_to(vm["LLAMA_DIR"])
    assert marker(version, cuda) in server.read_text()
    assert os.access(server, os.X_OK), f"{server} is not executable"
    libraries = list(vm["LLAMA_DIR"].rglob("libcudart.so.13"))
    assert libraries, "the cudart package was not installed"
    assert all(marker(version, cuda) in path.read_text() for path in libraries)


def files_of(version: str, cuda: str) -> list[str]:
    name = package_name(version, cuda)
    return [asset_url(version, name), asset_url(version, "cudart-" + name)]


# --------------------------------------------------------------------------- AC-1

@pytest.mark.parametrize("setting", [None, ""], ids=["unset", "empty"])
@pytest.mark.parametrize("cuda_major,cuda", [(13, "13.5"), (12, "12.8"), (None, "13.5"),
                                             (14, "13.5")])
def test_ac1_the_newest_release_is_installed_by_default(
        web, monkeypatch, tmp_path, setting, cuda_major, cuda):
    """Without the setting one API request picks the newest release and the matching CUDA."""
    web.publish_list(Release(web, "b13691"), Release(web, "b13689"))
    vm = load_vm(monkeypatch, tmp_path, setting)

    server = vm["ensure_llama_server"](cuda_major)

    assert web.addresses == [LIST_URL, *files_of("b13691", cuda)]
    assert all(timeout is not None and 0 < timeout <= 60 for _, timeout in web.requests), \
        web.requests
    assert_installed(vm, server, "b13691", cuda)


# --------------------------------------------------------------------------- AC-2

def no_files(release: Release) -> None:
    release.drop_all()


def only_windows(release: Release) -> None:
    release.drop_all()
    release.add(f"llama-{release.version}-bin-win-cuda-13.5-x64.zip", b"win")
    release.add("cudart-llama-bin-win-cuda-13.5-x64.zip", b"win")


def companion_missing(release: Release) -> None:
    release.drop("cudart-" + package_name(release.version, "13.5"))


def companion_still_uploading(release: Release) -> None:
    release.asset("cudart-" + package_name(release.version, "13.5")).update(
        state="open", digest=None)


HALF_PUBLISHED = [no_files, only_windows, companion_missing, companion_still_uploading]


@pytest.mark.parametrize("spoil", HALF_PUBLISHED)
def test_ac2_a_half_published_release_is_skipped(
        web, monkeypatch, tmp_path, capsys, caplog, spoil):
    """A newest release that cannot be installed yet is logged and the next one is taken."""
    caplog.set_level(logging.DEBUG)
    newest, older = Release(web, "b13691"), Release(web, "b13689")
    spoil(newest)
    web.publish_list(newest, older)
    vm = load_vm(monkeypatch, tmp_path)

    server = vm["ensure_llama_server"](13)

    assert web.addresses == [LIST_URL, *files_of("b13689", "13.5")]
    assert_installed(vm, server, "b13689", "13.5")
    output = "".join(capsys.readouterr()) + caplog.text
    assert "b13691" in output


@pytest.mark.parametrize("spoil", HALF_PUBLISHED)
def test_ac2_only_half_published_releases_is_an_error(web, monkeypatch, tmp_path, spoil):
    """When no listed release can be installed the error names the release."""
    newest = Release(web, "b13691")
    spoil(newest)
    web.publish_list(newest)
    vm = load_vm(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError) as info:
        vm["ensure_llama_server"](13)

    assert "b13691" in str(info.value)
    assert web.addresses == [LIST_URL]


# --------------------------------------------------------------------------- AC-3

@pytest.mark.parametrize("has_digest", [True, False], ids=["digest", "no-digest"])
def test_ac3_the_chosen_release_is_installed(
        web, monkeypatch, tmp_path, capsys, caplog, has_digest):
    """With the setting only that release is asked for; a missing digest is logged."""
    caplog.set_level(logging.DEBUG)
    release = Release(web, "b11982", cudas=("12.8", "13.4"))
    if not has_digest:
        for asset in release.assets:
            asset["digest"] = None
    web.publish_tag(release)
    vm = load_vm(monkeypatch, tmp_path, "b11982")

    server = vm["ensure_llama_server"](13)

    assert web.addresses == [tag_url("b11982"), *files_of("b11982", "13.4")]
    assert_installed(vm, server, "b11982", "13.4")
    output = "".join(capsys.readouterr()) + caplog.text
    assert ("SHA-256" in output) is not has_digest, output


# --------------------------------------------------------------------------- AC-4

@pytest.mark.parametrize("leftover", ["b13000", "b13691"], ids=["older", "same-version"])
def test_ac4_an_earlier_installation_is_removed(web, monkeypatch, tmp_path, leftover):
    """The folder is emptied first, so a server of unknown version is never used."""
    web.publish_list(Release(web, "b13691"))
    vm = load_vm(monkeypatch, tmp_path)
    stale = vm["LLAMA_DIR"] / f"llama-{leftover}" / "llama-server"
    loose = vm["LLAMA_DIR"] / "llama-server"
    stale.parent.mkdir()
    for path in (stale, loose):
        path.write_text("#!/bin/sh\n# stale\n")
        path.chmod(0o755)

    server = vm["ensure_llama_server"](13)

    assert_installed(vm, server, "b13691", "13.5")
    assert [p for p in vm["LLAMA_DIR"].rglob("llama-server")
            if "# stale" in p.read_text()] == []
    if leftover != "b13691":
        assert not stale.exists()


# --------------------------------------------------------------------------- AC-7

@pytest.mark.parametrize("setting", [None, "b13689"], ids=["newest", "chosen"])
def test_ac7_the_summary_line_names_the_installed_release(
        web, monkeypatch, tmp_path, capsys, setting):
    """The BOOTSTRAP_OK line carries the version that was installed."""
    newest, older = Release(web, "b13691"), Release(web, "b13689")
    web.publish_list(newest, older)
    web.publish_tag(older)
    vm = load_vm(monkeypatch, tmp_path, setting)
    fake_machine(vm, tmp_path)

    vm["main"]()

    (line,) = [x for x in capsys.readouterr().out.splitlines()
               if x.startswith("BOOTSTRAP_OK:")]
    summary = json.loads(line.removeprefix("BOOTSTRAP_OK:"))
    assert summary["llama_cpp_version"] == (setting or "b13691")
