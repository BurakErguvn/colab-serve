"""What is reported when llama.cpp cannot be installed or started, and where it arrives."""

from __future__ import annotations

import asyncio
import urllib.error

import httpx
import pytest

from colab_serve.colab_driver import ColabDriverError
from colab_serve.server import create_app
from tests.spec.llama_version_support import (
    LIST_URL,
    SETTING,
    Release,
    Stalled,
    asset_url,
    fake_machine,
    http_error,
    load_vm,
    package_name,
    tag_url,
    tar_gz,
    web,  # noqa: F401  (fixture)
)
from tests.spec.shutdown_support import (
    LedgerBackend,
    assert_clean,
    eventually,
    expect_driver_error,
    settings,
    ticks,
)

VERSION = "b11982"
PACKAGE = package_name(VERSION, "13.4")
COMPANION = "cudart-" + PACKAGE


# --------------------------------------------------------------------------- AC-5

def api_404(web, release):
    web.routes[tag_url(VERSION)] = http_error(tag_url(VERSION), 404, "Not Found")


def only_windows(web, release):
    release.drop_all()
    release.add(f"llama-{VERSION}-bin-win-cuda-13.4-x64.zip", b"win")
    release.add("cudart-llama-bin-win-cuda-13.4-x64.zip", b"win")


def companion_missing(web, release):
    release.drop(COMPANION)


def package_404(web, release):
    url = asset_url(VERSION, PACKAGE)
    release.serve(PACKAGE, http_error(url, 404, "Not Found"))


def companion_times_out(web, release):
    release.serve(COMPANION, TimeoutError("timed out"))


def companion_stalls(web, release):
    release.serve(COMPANION, Stalled)


def companion_truncated(web, release):
    release.serve(COMPANION, web.routes[asset_url(VERSION, COMPANION)][:-1])


def companion_is_html(web, release):
    release.asset(COMPANION)["digest"] = None
    release.serve(COMPANION, b"<html>")


def package_without_server(web, release):
    data = tar_gz({f"llama-{VERSION}/README.md": b"nothing to run"})
    release.asset(PACKAGE)["digest"] = None
    release.serve(PACKAGE, data)


# break, texts that the message has to contain, no server may be left installed
PICKED = [  # the release itself cannot be used; only reachable when it is named
    pytest.param(api_404, ["404"], True, id="a-api-404"),
    pytest.param(only_windows, ["ubuntu-cuda"], True, id="b-only-windows"),
    pytest.param(companion_missing, [COMPANION], True, id="c-no-companion"),
]
DOWNLOAD = [  # the release looks fine; its files turn out to be bad
    pytest.param(package_404, [PACKAGE, "404"], True, id="d-package-404"),
    pytest.param(companion_times_out, [COMPANION, "timed out"], True, id="e-timeout"),
    pytest.param(companion_stalls, [COMPANION, "timed out"], True, id="e-stall"),
    pytest.param(companion_truncated, [COMPANION, "SHA-256"], True, id="f-truncated"),
    pytest.param(companion_is_html, [COMPANION], False, id="g-html"),
    pytest.param(package_without_server, [PACKAGE, "llama-server"], False, id="h-no-server"),
]


def check_install_error(web, monkeypatch, tmp_path, spoil, texts, nothing_left, setting):
    broken = Release(web, VERSION, cudas=("12.8", "13.4"))
    healthy = Release(web, "b11981", cudas=("12.8", "13.4"))
    web.publish_list(broken, healthy)
    web.publish_tag(broken)
    spoil(web, broken)
    vm = load_vm(monkeypatch, tmp_path, setting)
    steps = fake_machine(vm, tmp_path, cuda_major=13)

    with pytest.raises(RuntimeError) as info:
        vm["main"]()

    message = str(info.value)
    for text in (VERSION, SETTING, *texts):
        assert text in message, f"{text!r} is missing from: {message}"
    assert "download_model" not in steps
    assert not [url for url in web.addresses if "b11981" in url], web.addresses
    if nothing_left:
        assert list(vm["LLAMA_DIR"].rglob("llama-server")) == []


@pytest.mark.parametrize("spoil,texts,nothing_left", PICKED + DOWNLOAD)
def test_ac5_a_chosen_release_that_fails_is_an_error(
        web, monkeypatch, tmp_path, spoil, texts, nothing_left):
    """The message names the release, the file, the reason and the setting; no other is used."""
    check_install_error(web, monkeypatch, tmp_path, spoil, texts, nothing_left, VERSION)


@pytest.mark.parametrize("spoil,texts,nothing_left", DOWNLOAD)
def test_ac5_a_failed_download_of_the_newest_release_does_not_fall_back(
        web, monkeypatch, tmp_path, spoil, texts, nothing_left):
    """A bad file of the selected newest release is an error, not a reason to take an older one."""
    check_install_error(web, monkeypatch, tmp_path, spoil, texts, nothing_left, None)


# --------------------------------------------------------------------------- AC-6

@pytest.mark.parametrize("setting", [None, VERSION], ids=["newest", "chosen"])
@pytest.mark.parametrize("failure,reason", [("403", "403"), ("no-route", "no route")])
def test_ac6_an_unreachable_api_is_reported_without_a_retry(
        web, monkeypatch, tmp_path, setting, failure, reason):
    """One request, naming api.github.com and the reason; the setting would not help."""
    url = LIST_URL if setting is None else tag_url(setting)
    web.routes[url] = (http_error(url, 403, "Forbidden") if failure == "403"
                       else urllib.error.URLError("no route"))
    vm = load_vm(monkeypatch, tmp_path, setting)
    steps = fake_machine(vm, tmp_path, cuda_major=13)

    with pytest.raises(RuntimeError) as info:
        vm["main"]()

    message = str(info.value)
    assert "api.github.com" in message, message
    assert reason in message, message
    assert SETTING not in message, message
    assert web.addresses == [url]
    assert "download_model" not in steps


# --------------------------------------------------------------------------- AC-7

def test_ac7_a_server_that_does_not_start_names_the_release_at_the_end(
        web, monkeypatch, tmp_path):
    """The original message stays, and the release and the setting are added at its end."""
    web.publish_list(Release(web, "b13691"))
    vm = load_vm(monkeypatch, tmp_path)
    original = "exited early" + 3000 * "x"
    fake_machine(vm, tmp_path, health_error=RuntimeError(original))

    with pytest.raises(RuntimeError) as info:
        vm["main"]()

    message = str(info.value)
    assert "exited early" in message
    assert original in message
    assert "b13691" in message[-400:], message[-400:]
    assert SETTING in message[-400:], message[-400:]


# --------------------------------------------------------------------------- AC-11

async def test_ac11_the_driver_keeps_the_end_of_the_output(rig):
    """The version and the file at the end of a long output are part of the driver error."""
    backend = rig.backend()
    await rig.create(backend)
    rig.write("fail_ssh", 5000 * "x" + f"\nRuntimeError: llama.cpp {VERSION}: {PACKAGE}")

    with pytest.raises(ColabDriverError) as info:
        await asyncio.wait_for(backend.bootstrap_server("s1", rig.tier("L4")), 30)

    assert VERSION in str(info.value)
    assert PACKAGE in str(info.value)


async def test_ac11_the_request_fails_and_the_session_is_stopped_once(env):
    """The waiting request gets the message; one GPU is opened and stopped, no other is tried."""
    b, m = env.new()
    text = f"llama.cpp {VERSION}: {PACKAGE}"
    b.fail["bootstrap"] = ColabDriverError(text)

    error = await expect_driver_error(env.spawn(m.acquire()))

    assert text in str(error)
    await eventually(lambda: not b.server, what="the session being stopped")
    await ticks(50)
    assert b.n("create") == 1
    assert b.n("stop") == 1
    assert_clean(b, m)


async def test_ac11_the_client_gets_the_message_with_status_503():
    """An HTTP client sees the installation error as 503."""
    b = LedgerBackend()
    b.fail["bootstrap"] = ColabDriverError(f"llama.cpp {VERSION}: {PACKAGE}")
    app = create_app(settings(), b)
    async with asyncio.timeout(15):
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "x"}]})

    assert response.status_code == 503
    assert PACKAGE in response.text
    assert b.n("create") == 1
