"""The llama.cpp release: how it is chosen, checked on the VM and shown.

The VM script runs in this process with a fake web. Nothing here touches the network.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import sys
import tarfile
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from colab_serve import cli
from colab_serve.colab_driver import ColabCLIBackend, ColabDriverError
from colab_serve.config import Settings
from colab_serve.remote_bootstrap import render_bootstrap_script
from colab_serve.scheduler import ColabRuntimeManager
from colab_serve.service import systemd_unit_path
from tests.api_fakes import PROJECT
from tests.orphan_fakes import OrphanBackend, OrphanCommands
from tests.shutdown_fakes import make_settings
from tests.test_environment_settings import (  # noqa: F401  (the first three are fixtures)
    _nothing_given,
    give,
    install,
    serve,
    write_file,
)

VARIABLE = "COLAB_SERVE_LLAMA_CPP_VERSION"
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
NEWEST = API + "?per_page=10"


def package(version: str, cuda: str) -> str:
    return f"llama-{version}-bin-ubuntu-cuda-{cuda}-x64.tar.gz"


def url(version: str, name: str) -> str:
    return f"https://github.com/ggml-org/llama.cpp/releases/download/{version}/{name}"


def tarball(path: str, content: str) -> bytes:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tf:
        info = tarfile.TarInfo(path)
        info.size = len(content)
        tf.addfile(info, io.BytesIO(content.encode()))
    return data.getvalue()


class FakeWeb:
    """GitHub with the given releases; `pages` maps an address to its content or its error."""

    def __init__(self) -> None:
        self.releases: list[dict[str, Any]] = []
        self.pages: dict[str, bytes | Exception] = {}
        self.requested: list[str] = []
        self.timeouts: list[float | None] = []

    def add(self, version: str, cudas: tuple[str, ...] = ("12.8", "13.5")) -> None:
        assets = []
        for cuda in cudas:
            name = package(version, cuda)
            for asset, content in (
                (name, tarball(f"llama-{version}/llama-server", f"{version} {cuda}")),
                (f"cudart-{name}", tarball(f"llama-{version}/libcudart.so.13", "")),
            ):
                self.pages[url(version, asset)] = content
                digest = "sha256:" + hashlib.sha256(content).hexdigest()
                assets.append(
                    {
                        "name": asset,
                        "browser_download_url": url(version, asset),
                        "digest": digest,
                        "state": "uploaded",
                    }
                )
        self.releases.append({"tag_name": version, "assets": assets})

    def asset(self, name: str) -> dict[str, Any]:
        (found,) = [a for r in self.releases for a in r["assets"] if a["name"] == name]
        return found

    def urlopen(self, request: Any, timeout: float | None = None) -> io.BytesIO:
        address = getattr(request, "full_url", request)
        self.requested.append(address)
        self.timeouts.append(timeout)
        page = self.pages.get(address)
        if page is None and address == NEWEST:
            page = json.dumps(self.releases).encode()
        for release in self.releases:
            if page is None and address == f"{API}/tags/{release['tag_name']}":
                page = json.dumps(release).encode()
        if page is None:
            page = urllib.error.HTTPError(address, 404, "Not Found", None, io.BytesIO())  # type: ignore[arg-type]
        if isinstance(page, Exception):
            raise page
        return io.BytesIO(page)


@pytest.fixture
def web(monkeypatch) -> FakeWeb:
    fake = FakeWeb()
    monkeypatch.setattr(urllib.request, "urlopen", fake.urlopen)
    return fake


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Load the VM script; everything of `main()` except the installation is fake."""
    monkeypatch.setenv("PATH", os.environ["PATH"])  # `main()` changes it

    def _load(version: str | None = None) -> dict[str, Any]:
        monkeypatch.delenv("LLAMA_CPP_VERSION", raising=False)
        if version is not None:
            monkeypatch.setenv("LLAMA_CPP_VERSION", version)
        ns: dict[str, Any] = {"__name__": "vm_script"}
        exec(render_bootstrap_script(), ns)
        models: list[str] = []

        def download_model() -> tuple[str, float]:
            models.append("model.gguf")
            return "model.gguf", 1.0

        ns.update(
            LLAMA_DIR=tmp_path / "llama-bin",
            LOG_PATH=tmp_path / "llama-server.log",
            subprocess=SimpleNamespace(
                run=lambda *_, **__: SimpleNamespace(stdout="", stderr=""),
                Popen=lambda *_, **__: SimpleNamespace(pid=42),
                STDOUT=None,
                DEVNULL=None,
            ),
            detect_hardware=lambda: dict(gpu_name="L4", vram_mib=23034, ram_mib=1, cuda_major=13),
            download_model=download_model,
            stop_existing_server=lambda: None,
            wait_for_health=lambda *_, **__: 2.0,
            models=models,
        )
        return ns

    return _load


# --- Which release ----------------------------------------------------------------------------


@pytest.mark.parametrize("given", [None, ""])
@pytest.mark.parametrize("major, cuda", [(13, "13.5"), (12, "12.8"), (None, "13.5"), (14, "13.5")])
def test_newest_release_for_the_cuda_version(web, load, capsys, given, major, cuda):
    web.add("b13691")
    web.add("b13689")
    ns = load(given)
    server = ns["ensure_llama_server"](major)
    name = package("b13691", cuda)
    assert web.requested == [NEWEST, url("b13691", name), url("b13691", f"cudart-{name}")]
    assert server.read_text() == f"b13691 {cuda}" and os.access(server, os.X_OK)
    assert list(ns["LLAMA_DIR"].rglob("libcudart.so.13"))
    assert not list(ns["LLAMA_DIR"].rglob("*.tar.gz"))
    assert all(t is not None and 0 < t <= 60 for t in web.timeouts)
    assert "SHA-256" not in capsys.readouterr().out


def no_files(web: FakeWeb) -> None:
    web.releases[0]["assets"] = []


def only_windows(web: FakeWeb) -> None:
    for asset in web.releases[0]["assets"]:
        asset["name"] = asset["name"].replace("ubuntu", "win")


def no_cudart(web: FakeWeb) -> None:
    web.releases[0]["assets"].remove(web.asset("cudart-" + package("b13691", "13.5")))


def unfinished_cudart(web: FakeWeb) -> None:
    web.asset("cudart-" + package("b13691", "13.5")).update(state="open", digest=None)


@pytest.mark.parametrize("break_release", [no_files, only_windows, no_cudart, unfinished_cudart])
def test_incomplete_release_is_skipped(web, load, capsys, break_release):
    web.add("b13691")
    web.add("b13689")
    break_release(web)
    assert load()["ensure_llama_server"](13).read_text() == "b13689 13.5"
    assert "b13691" in capsys.readouterr().out
    assert not any("b13691" in address for address in web.requested)
    del web.releases[1]
    with pytest.raises(RuntimeError, match=f"b13691.*{VARIABLE}"):
        load()["ensure_llama_server"](13)


def test_chosen_release_without_a_digest(web, load, capsys):
    web.add("b13691")
    web.add("b11982", ("12.8", "13.4"))
    name = package("b11982", "13.4")
    for asset in web.releases[1]["assets"]:
        asset["digest"] = None
    assert load("b11982")["ensure_llama_server"](13).read_text() == "b11982 13.4"
    assert web.requested == [
        f"{API}/tags/b11982",
        url("b11982", name),
        url("b11982", f"cudart-{name}"),
    ]
    assert "SHA-256" in capsys.readouterr().out


def test_leftover_server_is_replaced(web, load):
    web.add("b13691")
    ns = load()
    old = ns["LLAMA_DIR"] / "llama-b13000" / "llama-server"
    old.parent.mkdir(parents=True)
    old.write_text("old")
    assert ns["ensure_llama_server"](13).read_text() == "b13691 13.5"
    assert not old.exists()


# --- Errors on the VM -------------------------------------------------------------------------

Q = package("b11982", "13.4")


def install_error(ns: dict[str, Any]) -> str:
    with pytest.raises(RuntimeError) as error:
        ns["main"]()
    assert ns["models"] == []
    return str(error.value)


@pytest.mark.parametrize(
    "case, expected",
    [("missing", "404"), ("windows", "ubuntu-cuda"), ("cudart", f"cudart-{Q}")],
)
def test_chosen_release_that_cannot_be_installed(web, load, case, expected):
    web.add("b11982", ("12.8", "13.4"))
    if case == "missing":
        web.releases.clear()
    elif case == "windows":
        only_windows(web)
    else:
        web.releases[0]["assets"].remove(web.asset(f"cudart-{Q}"))
    message = install_error(load("b11982"))
    assert all(text in message for text in ("b11982", VARIABLE, expected))
    assert web.requested == [f"{API}/tags/b11982"]


@pytest.mark.parametrize("version", ["b11982", None])
@pytest.mark.parametrize(
    "file, change, has_digest, expected",
    [
        (Q, lambda _: None, True, "404"),
        (f"cudart-{Q}", lambda _: TimeoutError("timed out"), True, "timed out"),
        (f"cudart-{Q}", lambda content: content[:-1], True, "SHA-256"),
        (f"cudart-{Q}", lambda _: b"<html>", False, ""),
        (f"cudart-{Q}", lambda content: content[:-30], False, ""),
        (Q, lambda _: tarball("README", "x"), False, "llama-server"),
    ],
    ids=["not-found", "timeout", "damaged", "html", "cut-short", "no-server"],
)
def test_failed_installation(web, load, version, file, change, has_digest, expected):
    web.add("b11982", ("12.8", "13.4"))
    web.add("b11981", ("12.8", "13.4"))
    web.pages[url("b11982", file)] = change(web.pages[url("b11982", file)])
    if not has_digest:
        web.asset(file)["digest"] = None
    ns = load(version)
    message = install_error(ns)
    assert all(text in message for text in ("b11982", VARIABLE, file, expected))
    assert not any("b11981" in address for address in web.requested)
    if has_digest:  # nothing is unpacked before both files are checked
        assert not list(ns["LLAMA_DIR"].rglob("llama-server"))


@pytest.mark.parametrize("version", ["b11982", None])
@pytest.mark.parametrize(
    "error, expected",
    [
        (urllib.error.HTTPError(API, 403, "rate limit exceeded", None, None), "403"),  # type: ignore[arg-type]
        (urllib.error.URLError("no route"), "no route"),
    ],
)
def test_unreachable_api(web, load, version, error, expected):
    web.pages[f"{API}/tags/b11982" if version else NEWEST] = error
    message = install_error(load(version))
    assert "api.github.com" in message and expected in message
    assert VARIABLE not in message  # it would not help
    assert len(web.requested) == 1


@pytest.mark.parametrize("address", [NEWEST, url("b11982", Q)])
def test_error_without_a_text_is_named(web, load, address):
    web.add("b11982", ("12.8", "13.4"))
    web.pages[address] = TimeoutError()
    assert "TimeoutError" in install_error(load())


def test_result_names_the_installed_release(web, load, capsys):
    web.add("b13691")
    load()["main"]()
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("BOOTSTRAP_OK:")]
    assert json.loads(line.removeprefix("BOOTSTRAP_OK:"))["llama_cpp_version"] == "b13691"


def test_release_is_at_the_end_when_the_server_does_not_start(web, load):
    def wait_for_health(*_: Any, **__: Any) -> float:
        raise RuntimeError("exited early" + 3000 * "x")

    web.add("b13691")
    ns = load()
    ns["wait_for_health"] = wait_for_health
    with pytest.raises(RuntimeError) as error:
        ns["main"]()
    message = str(error.value)
    assert message.startswith("exited early")
    assert "b13691" in message[-400:] and VARIABLE in message[-400:]


# --- The setting ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value", ["latest", "13689", "B13689", "v1.2.0", "b", "b13689; reboot", "b\uff11"]
)
def test_wrong_value_is_reported(give, capsys, monkeypatch, value):  # noqa: F811
    def answer(address: str, **_: Any) -> httpx.Response:
        return httpx.Response(200, json={}, request=httpx.Request("GET", address))

    monkeypatch.setattr(httpx, "get", answer)  # a real colab-serve may be running here
    monkeypatch.setattr(sys, "platform", "linux")
    give("environment", {"LLAMA_CPP_VERSION": value})
    for command in (["serve"], ["plan"], ["service", "install"]):
        assert cli.main(command) == 1
        error = capsys.readouterr().err
        assert all(text in error for text in (VARIABLE, value, "b13689")), command
    assert not systemd_unit_path().exists()
    assert cli.main(["status"]) == 0
    assert VARIABLE not in capsys.readouterr().err


@pytest.mark.parametrize(
    "value, expected", [(" b13000 ", "b13000"), ("", None), (" ", None), (None, None)]
)
def test_value_is_cleaned(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(VARIABLE, value)
    assert Settings().llama_cpp_version == expected


@pytest.mark.parametrize("flags", [[], ["--preset", "glm-4.7-flash"]])
def test_value_from_every_source(give, install, flags):  # noqa: F811
    for source in ("environment", "dotenv"):
        give(source, {"LLAMA_CPP_VERSION": "b13000"})
        assert serve(*flags).llama_cpp_version == "b13000", source
        for platform in ("linux", "darwin"):
            service = install(platform, *flags)
            assert service.settings().llama_cpp_version == "b13000", (source, platform)


@pytest.mark.parametrize("value, expected", [("b13000", "b13000"), ("", None)])
def test_environment_wins_over_dotenv(monkeypatch, value, expected):
    write_file(".env", {"LLAMA_CPP_VERSION": "b13001"})
    monkeypatch.setenv(VARIABLE, value)
    assert serve().llama_cpp_version == expected


# --- From the setting to the VM, and back to the user -----------------------------------------


@pytest.fixture
def commands(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", PROJECT)
    fake = OrphanCommands(tmp_path)
    yield fake
    fake.kill_all()


@pytest.mark.parametrize(
    "before, now",
    [
        (None, None),
        ("b13000", "b13000"),
        (None, "b13000"),
        ("b13000", None),
        ("b13000", "b13001"),
    ],
)
async def test_vm_environment_and_adoption(commands, before, now):
    commands.options["llama_cpp_version"] = before
    commands.run_owner("s1")
    calls = [json.loads(x) for x in (commands.root / "calls.jsonl").read_text().splitlines()]
    (argv,) = [call["argv"] for call in calls if call["cmd"] == "ssh"]
    versions = [arg for arg in argv if "LLAMA_CPP_VERSION" in arg]
    assert versions == ([f"LLAMA_CPP_VERSION={before}"] if before else [])

    commands.options["llama_cpp_version"] = now
    backend = ColabCLIBackend(Settings(_env_file=None, **commands.options))
    (orphan,) = await backend.list_sessions()
    assert (orphan.tier is not None) == (orphan.bootstrap is not None) == (before == now)
    if orphan.bootstrap is not None:  # the fake VM does not report a release
        assert orphan.bootstrap.llama_cpp_version is None


async def test_driver_passes_on_the_error_of_the_vm(commands):
    commands.fail("ssh", 5000 * "x" + f"\nRuntimeError: llama.cpp b11982: {Q}")
    settings = Settings(_env_file=None, **commands.options)
    backend, tier = ColabCLIBackend(settings), settings.gpu_tiers["L4"]
    await backend.create_session("s1", tier.colab_gpu, tier.high_mem)
    with pytest.raises(ColabDriverError, match=f"b11982: {re.escape(Q)}"):
        await backend.bootstrap_server("s1", tier)
    await backend.stop_session("s1")
    assert commands.leaked == []


async def test_failed_installation_stops_the_gpu_and_tries_no_other():
    backend = OrphanBackend()
    backend.fail["bootstrap"] = ColabDriverError(f"llama.cpp b11982: {Q}")
    manager = ColabRuntimeManager(make_settings(), backend)
    with pytest.raises(ColabDriverError, match=re.escape(Q)):
        await manager.acquire()
    assert (backend.n("create"), backend.n("stop"), backend.server) == (1, 1, set())
    await manager.shutdown()


async def test_status_log_and_history_show_the_running_release(monkeypatch, caplog):
    backend = OrphanBackend()
    original = backend.bootstrap_server

    async def bootstrap_server(*args: Any) -> Any:
        result = await original(*args)
        result.llama_cpp_version = "b11982"
        return result

    monkeypatch.setattr(backend, "bootstrap_server", bootstrap_server)
    caplog.set_level(logging.INFO)
    manager = ColabRuntimeManager(make_settings(), backend)
    lease = await manager.acquire()
    assert manager.get_status()["active_session"]["llama_cpp_version"] == "b11982"
    (ready,) = [r.getMessage() for r in caplog.records if "READY" in r.getMessage()]
    assert "b11982" in ready
    await lease.release()
    await manager.shutdown()
    assert manager.get_status()["history"][0]["llama_cpp_version"] == "b11982"
