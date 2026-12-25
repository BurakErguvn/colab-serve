"""The phase lines of the VM script, and what must stay as it was."""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path

from colab_serve.colab_driver import ColabCLIBackend
from tests.spec.llama_version_support import (
    Release,
    fake_machine,
    load_vm,
    web,  # noqa: F401  (fixture)
)

ROOT = Path(__file__).resolve().parents[2]
STEPS = ("detect_hardware", "ensure_llama_server", "download_model", "wait_for_health")


def announced(name, function):
    """Print `STEP <name>` whenever the function is called."""
    def step(*args, **kwargs):
        print(f"STEP {name}", flush=True)
        return function(*args, **kwargs)
    return step


def run_main(web, monkeypatch, tmp_path, capsys) -> list[str]:
    """Run `main()` of the VM script; its STEP and Phase lines in the order printed."""
    web.publish_list(Release(web, "b13689"))
    vm = load_vm(monkeypatch, tmp_path)
    fake_machine(vm, tmp_path)
    for name in STEPS:
        vm[name] = announced(name, vm[name])
    start_process = vm["subprocess"].Popen

    def popen(*args, **kwargs):
        if "llama-server" in str(args[0] if args else kwargs.get("args")):
            print("STEP start_server", flush=True)
        return start_process(*args, **kwargs)

    vm["subprocess"].Popen = popen
    capsys.readouterr()
    monkeypatch.setattr(sys, "stderr", sys.stdout)  # one stream keeps the order

    vm["main"]()

    lines = capsys.readouterr().out.splitlines()
    return [x for x in lines if x.startswith("STEP ") or "Phase:" in x]


def test_ac9_each_phase_is_printed_before_its_work(web, monkeypatch, tmp_path, capsys):
    """The script names the install, download and load phases before doing each of them."""
    lines = run_main(web, monkeypatch, tmp_path, capsys)

    assert [x for x in lines if x != "STEP start_server"] == [
        "[colab-serve] Phase: installing_llama_cpp",
        "STEP detect_hardware",
        "STEP ensure_llama_server",
        "[colab-serve] Phase: downloading_model",
        "STEP download_model",
        "[colab-serve] Phase: loading_model",
        "STEP wait_for_health",
    ]


def test_ac9_loading_is_printed_before_the_server_is_started(
        web, monkeypatch, tmp_path, capsys):
    """`loading_model` follows the download and precedes the start of llama-server."""
    lines = run_main(web, monkeypatch, tmp_path, capsys)

    assert "STEP start_server" in lines, lines
    loading = "[colab-serve] Phase: loading_model"
    assert loading in lines, lines
    assert lines.index("STEP download_model") < lines.index(loading) \
        < lines.index("STEP start_server"), lines


def test_ac10_the_setup_call_keeps_its_signature():
    """Phases are reported through an attribute; `bootstrap_server` takes no new parameter."""
    parameters = inspect.signature(ColabCLIBackend.bootstrap_server).parameters
    assert list(parameters) == ["self", "session_name", "tier"]


def test_ac10_the_model_diagrams_still_match_the_code():
    """The diagram check passes."""
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_model.py")],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
