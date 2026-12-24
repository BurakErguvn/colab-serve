"""Fake GitHub releases and a fake GPU machine for the llama.cpp version tests.

The VM script is loaded with `load_vm` and driven through its namespace. The
`web` fixture replaces `urllib.request.urlopen`; an address that no test
announced answers 404 and fails the test at teardown.
"""

from __future__ import annotations

import email.message
import hashlib
import io
import json
import os
import socket
import subprocess
import tarfile
import urllib.error
import urllib.request

import pytest

from colab_serve.remote_bootstrap import render_bootstrap_script
from tests.spec.fake_scripts import render_shims

API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
LIST_URL = API + "?per_page=10"
DOWNLOADS = "https://github.com/ggml-org/llama.cpp/releases/download/"
SETTING = "COLAB_SERVE_LLAMA_CPP_VERSION"


def package_name(version: str, cuda: str) -> str:
    return f"llama-{version}-bin-ubuntu-cuda-{cuda}-x64.tar.gz"


def tag_url(version: str) -> str:
    return f"{API}/tags/{version}"


def asset_url(version: str, name: str) -> str:
    return f"{DOWNLOADS}{version}/{name}"


def http_error(url: str, code: int, reason: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, reason, email.message.Message(), io.BytesIO(b""))


class Stalled(io.BytesIO):
    """A response that opens but never delivers its data."""

    def read(self, *args):
        raise TimeoutError("timed out")


class FakeWeb:
    """Answers per address: bytes, an exception to raise, or a factory of responses."""

    def __init__(self):
        self.routes = {}
        self.requests = []  # (address, timeout)
        self.unknown = []

    def urlopen(self, url, data=None, timeout=None, **kwargs):
        address = url.full_url if isinstance(url, urllib.request.Request) else url
        self.requests.append((address, timeout))
        if address not in self.routes:
            self.unknown.append(address)
            raise http_error(address, 404, "Not Found")
        answer = self.routes[address]
        if isinstance(answer, BaseException):
            raise answer
        return answer() if callable(answer) else io.BytesIO(answer)

    @property
    def addresses(self) -> list[str]:
        return [address for address, _ in self.requests]

    def publish_list(self, *releases: Release) -> None:
        """Announce the release list; later changes to the releases still show up."""
        self.routes[LIST_URL] = lambda: io.BytesIO(
            json.dumps([r.describe() for r in releases]).encode())

    def publish_tag(self, release: Release) -> None:
        self.routes[tag_url(release.version)] = lambda: io.BytesIO(
            json.dumps(release.describe()).encode())


def tar_gz(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(content), 0o755
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def marker(version: str, cuda: str) -> str:
    """The line inside every packaged file that says where it came from."""
    return f"# built from {version} for cuda {cuda}"


def digest_of(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


class Release:
    """One release with a server package and its `cudart-` companion per CUDA version."""

    def __init__(self, web: FakeWeb, version: str, cudas=("12.8", "13.5")):
        self.web, self.version, self.assets = web, version, []
        for cuda in cudas:
            text = f"#!/bin/sh\n{marker(version, cuda)}\n".encode()
            name = package_name(version, cuda)
            self.add(name, tar_gz({f"llama-{version}/llama-server": text}))
            self.add("cudart-" + name, tar_gz({f"llama-{version}/libcudart.so.13": text}))

    def add(self, name: str, data: bytes) -> None:
        url = asset_url(self.version, name)
        self.web.routes[url] = data
        self.assets.append(dict(name=name, browser_download_url=url,
                                digest=digest_of(data), state="uploaded"))

    def asset(self, name: str) -> dict:
        (found,) = [a for a in self.assets if a["name"] == name]
        return found

    def drop(self, name: str) -> None:
        self.web.routes.pop(self.asset(name)["browser_download_url"])
        self.assets.remove(self.asset(name))

    def drop_all(self) -> None:
        for asset in list(self.assets):
            self.drop(asset["name"])

    def serve(self, name: str, answer) -> None:
        """Answer the download of one file differently; its announced digest stays."""
        self.web.routes[self.asset(name)["browser_download_url"]] = answer

    def describe(self) -> dict:
        return dict(tag_name=self.version, assets=self.assets)


@pytest.fixture
def web(monkeypatch, tmp_path):
    """No request and no process of the real machine; an unknown address fails the test."""
    shims = tmp_path / "vm-shims"
    render_shims(shims, ("pkill", "curl", "wget", "nvidia-smi", "llama-server"))
    monkeypatch.setenv("PATH", f"{shims}{os.pathsep}{os.environ['PATH']}")
    fake = FakeWeb()
    monkeypatch.setattr(urllib.request, "urlopen", fake.urlopen)

    def refuse(*args, **kwargs):
        fake.unknown.append(f"socket: {args!r}")
        raise OSError("no network in tests")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    environment = dict(os.environ)
    yield fake
    os.environ.clear()  # `main()` changes the environment
    os.environ.update(environment)
    assert not fake.unknown, f"requests to unknown addresses: {fake.unknown}"


def load_vm(monkeypatch, tmp_path, version: str | None = None) -> dict:
    """The namespace of the VM script, installing into a temporary folder."""
    if version is None:
        monkeypatch.delenv("LLAMA_CPP_VERSION", raising=False)
    else:
        monkeypatch.setenv("LLAMA_CPP_VERSION", version)
    namespace = {"__name__": "vm_script"}
    exec(render_bootstrap_script(), namespace)
    namespace["LLAMA_DIR"] = tmp_path / "llama"
    namespace["LLAMA_DIR"].mkdir()
    return namespace


class FakeServer:
    """A `llama-server` process that keeps running."""

    pid = 2**22 + 1  # above the largest pid Linux gives out
    returncode = None
    stdout = stderr = None

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        pass

    def kill(self):
        pass

    def send_signal(self, signum):
        pass


class FakeSubprocess:
    """Stands in for the `subprocess` module of the VM script; nothing is started."""

    PIPE, STDOUT, DEVNULL = subprocess.PIPE, subprocess.STDOUT, subprocess.DEVNULL
    CalledProcessError = subprocess.CalledProcessError
    TimeoutExpired = subprocess.TimeoutExpired
    SubprocessError = subprocess.SubprocessError

    def Popen(self, *args, **kwargs):
        return FakeServer()

    @staticmethod
    def _nothing(kwargs):
        text = any(kwargs.get(k) for k in ("text", "encoding", "universal_newlines"))
        return "" if text else b""

    def run(self, command, *args, **kwargs):
        out = self._nothing(kwargs)
        return subprocess.CompletedProcess(command, 0, out, out)

    def check_output(self, command, *args, **kwargs):
        return self._nothing(kwargs)


def fake_machine(namespace: dict, tmp_path, cuda_major=13, health_error=None) -> list[str]:
    """Replace what `main()` does besides installing llama.cpp; returns the steps it ran."""
    steps = []
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")

    def download_model(*args, **kwargs):
        steps.append("download_model")
        return str(model), 1.0

    def wait_for_health(*args, **kwargs):
        steps.append("wait_for_health")
        if health_error is not None:
            raise health_error
        return 1.0

    namespace.update(
        stop_existing_server=lambda *args, **kwargs: None,
        detect_hardware=lambda *args, **kwargs: dict(
            gpu_name="Fake L4", vram_mib=23034, ram_mib=54000, cuda_major=cuda_major),
        download_model=download_model,
        wait_for_health=wait_for_health,
        subprocess=FakeSubprocess(),
        LOG_PATH=type(namespace["LOG_PATH"])(tmp_path / "llama-server.log"),
    )
    return steps
