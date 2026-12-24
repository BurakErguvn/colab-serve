"""Model settings from the environment, `.env` and the flags: `serve`, `plan`, `service install`."""

from __future__ import annotations

import json
import os
import plistlib
import re
import shlex
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from dotenv import dotenv_values

from colab_serve import cli
from colab_serve.config import MODEL_FIELDS, Settings
from colab_serve.service import (
    LAUNCHD_LABEL,
    build_service_path,
    launchd_log_path,
    launchd_plist_path,
    systemd_unit_path,
)

LLAMA = "bartowski/Llama-3.3-70B-Instruct-GGUF"
QWEN = "unsloth/Qwen4-35B-A3B-GGUF"
OTHER_QWEN = "bartowski/Qwen4-35B-A3B-GGUF"
GLM = "unsloth/GLM-4.7-Flash-GGUF"
A100_ONLY = json.dumps(
    {
        "A100": {
            "name": "A100",
            "colab_gpu": "A100",
            "quant": "Q5_K_M",
            "parallel_slots": 1,
            "total_ctx": 32768,
        }
    }
)
# The model lines that `.env.example` contained when people copied it.
OLD_EXAMPLE = {
    "MODEL_ID": "qwen4-35b-a3b",
    "HF_REPO": QWEN,
    "ENABLE_REASONING_CONTROLS": "true",
    "ENABLE_ENGRAM_OFFLOAD": "true",
    "DEFAULT_REASONING_EFFORT": "high",
}
TOO_LARGE = "bartowski/Llama-3.1-405B-Instruct-GGUF"  # fits on no GPU
ODD_NAME = 'a%b$c "d"\\e'
PRESET_GLM = ("--preset", "glm-4.7-flash")
SOURCES = pytest.mark.parametrize("source", ["environment", "dotenv"])
PLATFORMS = pytest.mark.parametrize("platform", ["linux", "darwin"])


class ServerStarted(Exception):
    pass


@pytest.fixture(autouse=True)
def _nothing_given(tmp_path, monkeypatch):
    clear_environment(monkeypatch)
    monkeypatch.chdir(tmp_path)

    def create_app(settings):
        raise ServerStarted(settings)

    monkeypatch.setattr(cli, "create_app", create_app)


def clear_environment(monkeypatch) -> None:
    for name in list(os.environ):
        if name.startswith("COLAB_SERVE_"):
            monkeypatch.delenv(name)


def write_file(path: Path | str, values: dict[str, str]) -> None:
    Path(path).write_text("".join(f"COLAB_SERVE_{k}='{v}'\n" for k, v in values.items()))


@pytest.fixture
def give(monkeypatch):
    """Provide settings in the environment or in `.env`, and in no other place."""

    def _give(source: str, values: dict[str, str]) -> None:
        clear_environment(monkeypatch)
        Path(".env").unlink(missing_ok=True)
        if source == "dotenv":
            write_file(".env", values)
        else:
            for name, value in values.items():
                monkeypatch.setenv(f"COLAB_SERVE_{name}", value)

    return _give


def serve(*flags: str) -> Settings:
    """Return the settings that `serve` would start with."""
    with pytest.raises(ServerStarted) as started:
        cli.main(["serve", *flags])
    return started.value.args[0]


def result(settings: Settings) -> dict:
    return {
        **{name: getattr(settings, name) for name in MODEL_FIELDS},
        "profile": settings.model_profile,
    }


def tiers(settings: Settings) -> list[str]:
    return [t.name for t in sorted(settings.gpu_tiers.values(), key=lambda t: t.rank)]


@pytest.fixture
def plan(capsys):
    def _plan(*flags: str) -> str:
        capsys.readouterr()
        assert cli.main(["plan", *flags]) == 0
        return capsys.readouterr().out

    return _plan


def plan_line(output: str, start: str) -> str:
    (line,) = [x for x in output.splitlines() if x.startswith(start)]
    return line.removeprefix(start).strip()


def plan_tiers(output: str) -> dict[str, str]:
    """Return the quant that `plan` shows for each GPU."""
    table = output.split("CU/HR")[1].split("\n\n")[0].splitlines()[1:]
    return {line.split()[0]: line.split()[1] for line in table}


# --- One effect for every source ------------------------------------------------------------


@pytest.mark.parametrize(
    "values, flags, expected",
    [
        (
            {"ENABLE_ENGRAM_OFFLOAD": "false"},
            ["--no-engram-offload"],
            {"enable_engram_offload": False},
        ),
        (
            {"ENABLE_REASONING_CONTROLS": "false"},
            ["--no-reasoning"],
            {"enable_reasoning_controls": False, "tiers": ["L4", "A100", "G4"]},
        ),
        (
            {"MODEL_ID": "my-model"},
            ["--model-id", "my-model"],
            {
                "model_id": "my-model",
                "upstream_model_alias": "my-model",
                "tiers": ["L4", "A100", "G4"],
            },
        ),
        (
            {"HF_REPO": LLAMA, "MODEL_ID": "llama-3.3-70b"},
            ["--hf-repo", LLAMA, "--model-id", "llama-3.3-70b"],
            {"hf_repo": LLAMA, "enable_reasoning_controls": False, "tiers": ["G4"]},
        ),
        (
            {"PRESET": "qwen4-35b-a3b", "HF_REPO": OTHER_QWEN},
            ["--preset", "qwen4-35b-a3b", "--hf-repo", OTHER_QWEN],
            {"hf_repo": OTHER_QWEN},
        ),
        ({"PRESET": "glm-4.7-flash"}, PRESET_GLM, {"hf_repo": GLM}),
        (
            {"DEFAULT_QUANT": "UD-Q4_K_M"},
            ["--quant", "UD-Q4_K_M"],
            {"default_quant": "UD-Q4_K_M"},
        ),
    ],
    ids=["engram", "reasoning", "model-id", "custom", "preset-and-repo", "preset", "quant"],
)
def test_same_effect_as_the_flag(give, plan, values, flags, expected):
    expected = {
        "hf_repo": QWEN,
        "enable_reasoning_controls": True,
        "tiers": ["A100", "G4"],
        **expected,
    }
    results, plans = [], []
    for source, given_flags in (("environment", []), ("dotenv", []), ("flags", flags)):
        give(source, values if source != "flags" else {})
        settings = serve(*given_flags)
        actual = {**result(settings), "tiers": tiers(settings)}
        assert {name: actual[name] for name in expected} == expected, source
        results.append(result(settings))
        plans.append(plan(*given_flags))
    assert results[0] == results[1] == results[2]
    assert plans[0] == plans[1] == plans[2]
    assert list(plan_tiers(plans[0])) == expected["tiers"]
    assert plan_line(plans[0], "HF Repo:") == expected["hf_repo"]
    assert (plan_line(plans[0], "Reasoning:") != "disabled") == expected["enable_reasoning_controls"]


@SOURCES
def test_settings_without_a_flag(give, source):
    give(source, {"DEFAULT_REASONING_EFFORT": "low"})
    assert serve().default_reasoning_effort == "low"
    give(source, {"UPSTREAM_MODEL_ALIAS": "foo", "MODEL_ID": "bar"})
    settings = serve()
    assert (settings.upstream_model_alias, settings.model_id) == ("foo", "bar")


@SOURCES
def test_given_gpu_tiers(give, plan, source):
    give(source, {"GPU_TIERS": A100_ONLY})
    for flags, quant, repo in (
        ([], "Q5_K_M", QWEN),
        (["--quant", "Q4_0"], "Q4_0", QWEN),
        (PRESET_GLM, "Q5_K_M", GLM),
    ):
        settings = serve(*flags)
        (tier,) = settings.gpu_tiers.values()
        assert (tier.name, tier.parallel_slots, tier.total_ctx) == ("A100", 1, 32768)
        assert tier.quant == "Q5_K_M"
        assert settings.hf_repo == repo
        output = plan(*flags)
        assert plan_tiers(output) == {"A100": quant}
        assert plan_line(output, "HF Repo:") == repo
    give(source, {"GPU_TIERS": "{}"})
    assert tiers(serve()) == ["L4", "A100", "G4"]
    assert list(plan_tiers(plan())) == ["L4", "A100", "G4"]


# --- Precedence -----------------------------------------------------------------------------


@SOURCES
def test_repo_flag_keeps_the_given_preset(give, plan, source):
    give(source, {"PRESET": "glm-4.7-flash"})
    settings, output = serve("--hf-repo", LLAMA), plan("--hf-repo", LLAMA)
    assert settings.hf_repo == LLAMA
    assert settings.model_profile.preset_id == "glm-4.7-flash"
    assert tiers(settings) == ["A100", "G4"]
    give(source, {})
    assert result(serve(*PRESET_GLM, "--hf-repo", LLAMA)) == result(settings)
    assert plan(*PRESET_GLM, "--hf-repo", LLAMA) == output


@pytest.mark.parametrize(
    "environment, dotenv, flags, has_l4",
    [
        ("true", "false", [], True),
        ("false", "true", [], False),
        ("true", None, ["--no-engram-offload"], False),
        (None, "true", ["--no-engram-offload"], False),
    ],
)
def test_flag_then_environment_then_dotenv(monkeypatch, plan, environment, dotenv, flags, has_l4):
    if environment:
        monkeypatch.setenv("COLAB_SERVE_ENABLE_ENGRAM_OFFLOAD", environment)
    if dotenv:
        write_file(".env", {"ENABLE_ENGRAM_OFFLOAD": dotenv})
    assert ("L4" in tiers(serve(*flags))) == has_l4
    assert ("L4" in plan_tiers(plan(*flags))) == has_l4


@SOURCES
def test_quant_flag_wins(give, plan, source):
    give(source, {"DEFAULT_QUANT": "UD-Q4_K_M"})
    settings = serve("--quant", "UD-IQ4_XS")
    assert "L4" in tiers(settings) and settings.default_quant == "UD-IQ4_XS"
    assert plan_tiers(plan("--quant", "UD-IQ4_XS"))["L4"] == "UD-IQ4_XS"


@SOURCES
@pytest.mark.parametrize(
    "values, flags",
    [
        ({"PRESET": "gemma-4-12b"}, PRESET_GLM),
        ({"HF_REPO": GLM}, ["--hf-repo", LLAMA]),
        ({"UPSTREAM_MODEL_ALIAS": "foo"}, ["--model-id", "bar"]),
        # The first profile has no thinking, which must not turn it off in the second one.
        (
            {"PRESET": "qwen3-coder-30b", "ENABLE_REASONING_CONTROLS": "true"},
            ["--preset", "glm-4.7-flash"],
        ),
    ],
)
def test_overridden_value_leaves_no_trace(give, plan, source, values, flags):
    give(source, values)
    settings, output = serve(*flags), plan(*flags)
    give(source, {})
    assert result(settings) == result(serve(*flags))
    assert output == plan(*flags)


@SOURCES
@pytest.mark.parametrize(
    "values, flags",
    [
        ({"HF_REPO": TOO_LARGE}, PRESET_GLM),
        ({"HF_REPO": TOO_LARGE}, ["--hf-repo", LLAMA]),
        ({"HF_REPO": LLAMA, "DEFAULT_QUANT": "F16"}, ["--hf-repo", LLAMA, "--quant", "Q4_K_M"]),
    ],
)
def test_flag_replaces_a_model_that_fits_nowhere(give, plan, install, source, values, flags):
    give(source, values)
    settings, output = serve(*flags), plan(*flags)
    installed = result(install("linux", *flags).settings())
    give(source, {})
    assert result(settings) == installed == result(serve(*flags))
    assert output == plan(*flags)


@SOURCES
@pytest.mark.parametrize("command", [["plan"], ["serve"], ["service", "install"]])
def test_model_that_fits_nowhere_is_reported(give, capsys, monkeypatch, source, command):
    monkeypatch.setattr(sys, "platform", "linux")
    give(source, {"HF_REPO": TOO_LARGE})
    assert cli.main(command) == 1
    error = capsys.readouterr().err
    assert "exceeds the usable VRAM" in error and "Traceback" not in error
    assert not systemd_unit_path().exists()
    # Code that creates the settings by itself gets the exception, as before.
    with pytest.raises(ValueError, match="exceeds the usable VRAM"):
        Settings()


WRONG_SETTINGS = [
    {"HF_REPO": TOO_LARGE},
    {"PRESET": "no-such-preset"},
    {"GPU_TIERS": "{broken"},
    {"GPU_TIERS": '{"A100": {}}'},
    {"ENABLE_ENGRAM_OFFLOAD": "maybe"},
]


@SOURCES
@pytest.mark.parametrize("values", WRONG_SETTINGS)
def test_commands_without_a_model_ignore_its_settings(give, monkeypatch, capsys, source, values):
    def answer(url, **_):
        return httpx.Response(200, json={}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", answer)
    monkeypatch.setattr(httpx, "post", answer)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0))
    give(source, values)
    for command in (
        ["stop"],
        ["status"],
        ["presets"],
        ["service", "uninstall"],
        ["service", "restart"],
        ["service", "status"],
        ["service", "logs"],
    ):
        assert cli.main(command) == 0, command
        assert capsys.readouterr().err == "", command
    for command in (["serve"], ["plan"], ["service", "install"]):
        assert cli.main(command) == 1, command
        assert "colab-serve: error:" in capsys.readouterr().err, command


# --- Values that are not a choice -----------------------------------------------------------


@SOURCES
def test_empty_values_are_not_given(give, plan, source):
    default, default_plan = serve(), plan()
    names = ("PRESET", "HF_REPO", "MODEL_ID", "UPSTREAM_MODEL_ALIAS", "DEFAULT_QUANT")
    give(source, dict.fromkeys(names, ""))
    settings = serve()
    assert result(settings) == result(default)
    assert plan() == default_plan
    assert settings.hf_repo == QWEN
    assert tiers(settings) == ["L4", "A100", "G4"]
    assert settings.enable_reasoning_controls


def test_empty_variable_hides_the_value_in_dotenv(monkeypatch, plan):
    default, default_plan = serve(), plan()
    monkeypatch.setenv("COLAB_SERVE_HF_REPO", "")
    write_file(".env", {"HF_REPO": LLAMA})
    assert result(serve()) == result(default)
    assert plan() == default_plan


def test_copy_of_the_old_example_file(give, plan):
    default, default_plan = serve(), plan()
    give("dotenv", OLD_EXAMPLE)
    assert result(serve()) == result(default)
    assert plan() == default_plan
    assert serve().upstream_model_alias == "Qwen4-35B-A3B"
    from_flag = serve(*PRESET_GLM), plan(*PRESET_GLM)
    give("dotenv", {**OLD_EXAMPLE, "PRESET": "glm-4.7-flash"})
    for settings, output in (from_flag, (serve(), plan())):
        assert (settings.hf_repo, settings.model_id) == (GLM, "glm-4.7-flash")
        assert settings.upstream_model_alias == "glm-4.7-flash"
        assert tiers(settings) == list(plan_tiers(output)) == ["A100", "G4"]
        assert plan_line(output, "HF Repo:") == GLM


@SOURCES
def test_defaults_are_recognized_in_any_spelling(give, source):
    values = {"HF_REPO": f" {QWEN.upper()} ", "MODEL_ID": "Qwen4-35B-A3B ", "PRESET": "glm-4.7-flash"}
    give(source, values)
    settings = serve()
    assert (settings.hf_repo, settings.model_id) == (GLM, "glm-4.7-flash")


@SOURCES
def test_preset_flag_chooses_the_model(give, plan, source):
    values = {
        "HF_REPO": LLAMA,
        "MODEL_ID": "my-model",
        "UPSTREAM_MODEL_ALIAS": "foo",
        "DEFAULT_QUANT": "Q5_K_M",
    }
    give(source, values)
    settings, output = serve(*PRESET_GLM), plan(*PRESET_GLM)
    assert (settings.hf_repo, settings.model_id) == (GLM, "glm-4.7-flash")
    assert settings.upstream_model_alias == "glm-4.7-flash"
    assert settings.default_quant == "Q5_K_M"
    assert set(plan_tiers(output).values()) == {"Q5_K_M"}
    # A given flag counts, even with the default value.
    assert serve(*PRESET_GLM, "--hf-repo", QWEN).hf_repo == QWEN


@SOURCES
def test_reasoning_controls_turned_on(give, plan, source):
    custom = {
        "ENABLE_REASONING_CONTROLS": "true",
        "HF_REPO": LLAMA,
        "MODEL_ID": "llama-3.3-70b",
    }
    give(source, custom)
    assert serve().enable_reasoning_controls
    assert plan_line(plan(), "Reasoning:") == "off/low/high"
    assert not serve("--no-reasoning").enable_reasoning_controls
    assert plan_line(plan("--no-reasoning"), "Reasoning:") == "disabled"
    give(source, {"ENABLE_REASONING_CONTROLS": "true", "PRESET": "qwen3-coder-30b"})
    assert not serve().enable_reasoning_controls
    assert plan_line(plan(), "Reasoning:") == "disabled"


def test_defaults_and_flags_alone(give, plan):
    settings = serve()
    l4 = settings.gpu_tiers["L4"]
    assert (l4.quant, l4.parallel_slots, l4.total_ctx) == ("UD-IQ4_XS", 2, 131072)
    assert tiers(settings) == list(plan_tiers(plan())) == ["L4", "A100", "G4"]
    assert settings.enable_reasoning_controls

    settings = serve(*PRESET_GLM)
    assert settings.hf_repo == GLM and tiers(settings) == ["A100", "G4"]
    assert not settings.enable_engram_offload

    flags = ["--hf-repo", LLAMA, "--model-id", "llama-3.3-70b", "--quant", "Q4_K_M", "--no-reasoning"]
    settings = serve(*flags)
    assert settings.hf_repo == LLAMA and tiers(settings) == ["G4"]
    assert not settings.enable_reasoning_controls


@SOURCES
def test_engram_offload_for_a_model_without_it(give, plan, source):
    give(source, {"ENABLE_ENGRAM_OFFLOAD": "true", "PRESET": "glm-4.7-flash"})
    assert tiers(serve()) == list(plan_tiers(plan())) == ["A100", "G4"]


# --- The background service -----------------------------------------------------------------


def systemd_words(text: str, special: str) -> list[str]:
    """Split a line of a unit as systemd does; the `special` characters have to be doubled."""
    line_breaks = {"n": "\n", "r": "\r"}
    words = shlex.split(re.sub(r"\\(.)", lambda m: line_breaks.get(m[1], m[0]), text))
    for char in special:
        for word in words:
            assert all(len(run) % 2 == 0 for run in re.findall(f"{re.escape(char)}+", word)), word
        words = [word.replace(char * 2, char) for word in words]
    return words


class InstalledService:
    def __init__(self, platform: str, monkeypatch) -> None:
        self.monkeypatch = monkeypatch
        self.path = systemd_unit_path() if platform == "linux" else launchd_plist_path()

    @property
    def definition(self) -> str:
        return self.path.read_text()

    def read(self) -> tuple[dict[str, str], list[str]]:
        """Return the environment and the command line of the service process."""
        if self.path.suffix == ".plist":
            plist = plistlib.loads(self.path.read_bytes())
            return plist["EnvironmentVariables"], plist["ProgramArguments"]
        lines = [line.partition("=") for line in self.definition.splitlines()]
        environment: dict[str, str] = {}
        for key, _, value in lines:
            if key == "Environment":
                environment |= dict(word.split("=", 1) for word in systemd_words(value, "%"))
        for key, _, value in lines:
            if key == "EnvironmentFile":
                environment |= dotenv_values(value.removeprefix("-"))
        (command,) = [value for key, _, value in lines if key == "ExecStart"]
        words = systemd_words(command, "%$")
        if words[0] == "/usr/bin/env":
            del words[0]
            while "=" in words[0]:
                name, value = words.pop(0).split("=", 1)
                environment[name] = value
            if words[:3] == ["/bin/sh", "-c", 'exec "$0" "$@"']:
                del words[:3]
        return environment, words

    def settings(self) -> Settings:
        """Return the settings that the service runs with."""
        environment, command = self.read()
        assert command[:4] == [sys.executable, "-m", "colab_serve.cli", "serve"]
        with self.monkeypatch.context() as context:
            clear_environment(context)
            for name, value in environment.items():
                if name.startswith("COLAB_SERVE_"):
                    context.setenv(name, value)
            return serve(*command[4:])


@pytest.fixture
def install(monkeypatch):
    def _install(platform: str, *flags: str) -> InstalledService:
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(
            subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0)
        )
        assert cli.main(["service", "install", *flags]) == 0
        return InstalledService(platform, monkeypatch)

    return _install


@PLATFORMS
@pytest.mark.parametrize(
    "values, flags",
    [
        ({"ENABLE_ENGRAM_OFFLOAD": "false"}, []),
        ({"ENABLE_REASONING_CONTROLS": "false"}, []),
        ({"MODEL_ID": "my-model"}, []),
        ({"HF_REPO": LLAMA, "MODEL_ID": "llama-3.3-70b"}, []),
        ({"PRESET": "qwen4-35b-a3b", "HF_REPO": OTHER_QWEN}, []),
        ({"PRESET": "glm-4.7-flash"}, []),
        ({"DEFAULT_QUANT": "UD-Q4_K_M"}, []),
        ({"DEFAULT_REASONING_EFFORT": "low"}, []),
        ({"UPSTREAM_MODEL_ALIAS": "foo", "MODEL_ID": "bar"}, []),
        ({"GPU_TIERS": A100_ONLY}, []),
        ({"GPU_TIERS": json.dumps(json.loads(A100_ONLY), indent=2)}, []),
        ({"MODEL_ID": ODD_NAME}, []),
        ({"MODEL_ID": "two\nlines"}, []),
        ({"ENABLE_ANTI_LOOP": "true"}, []),
        ({"HF_REPO": LLAMA}, PRESET_GLM),
        ({}, ["--model-id", ODD_NAME]),
        ({}, ["--model-id", "two\nlines"]),
        ({}, ["--model-id", "it's $HOME"]),
    ],
)
def test_service_uses_the_settings_of_serve(give, install, platform, values, flags):
    default = result(serve())
    give("environment", values)
    expected = result(serve(*flags))
    assert expected != default
    assert result(install(platform, *flags).settings()) == expected


@pytest.mark.parametrize(
    "values, enabled",
    [({"ENABLE_ANTI_LOOP": "true"}, True), ({"ENABLE_ANTI_LOOP": "false"}, False), ({}, False)],
)
def test_repetition_penalty_is_off_unless_turned_on(give, install, values, enabled):
    for source in ("environment", "dotenv"):
        give(source, values)
        assert serve().enable_anti_loop is enabled, source
        for platform in ("linux", "darwin"):
            assert install(platform).settings().enable_anti_loop is enabled, (source, platform)


@PLATFORMS
def test_environment_of_the_installation_wins_over_dotenv(give, install, platform, monkeypatch):
    write_file(".env", {"HF_REPO": QWEN, "DEFAULT_REASONING_EFFORT": "high"})
    monkeypatch.setenv("COLAB_SERVE_HF_REPO", LLAMA)
    monkeypatch.setenv("COLAB_SERVE_DEFAULT_REASONING_EFFORT", "low")
    service = install(platform)
    settings = service.settings()
    assert (settings.hf_repo, settings.default_reasoning_effort) == (LLAMA, "low")
    if platform == "linux":
        assert f"EnvironmentFile=-{Path.cwd() / '.env'}" in service.definition.splitlines()


@PLATFORMS
def test_empty_variable_of_the_installation_hides_dotenv(install, platform, monkeypatch):
    write_file(".env", {"HF_REPO": LLAMA})
    monkeypatch.setenv("COLAB_SERVE_HF_REPO", "")
    assert install(platform).settings().hf_repo == QWEN


@pytest.mark.parametrize(
    "platform, file, flags",
    [
        ("linux", ".env", []),
        ("darwin", ".env", []),
        ("linux", "given.env", ["--env-file", "given.env"]),
    ],
)
def test_service_follows_changes_in_the_file(install, platform, file, flags):
    write_file(file, {"ENABLE_ENGRAM_OFFLOAD": "false"})
    service = install(platform, *flags)
    assert "ENGRAM" not in service.definition
    assert "L4" not in tiers(service.settings())
    write_file(file, {"ENABLE_ENGRAM_OFFLOAD": "true"})
    assert "L4" in tiers(service.settings())


@PLATFORMS
@pytest.mark.parametrize("own", ["gemma-4-12b", None])
def test_given_file_wins_over_the_environment(install, platform, own, monkeypatch):
    write_file("given.env", {"PRESET": "glm-4.7-flash"})
    if own:
        monkeypatch.setenv("COLAB_SERVE_PRESET", own)
    monkeypatch.setenv("COLAB_SERVE_DEFAULT_REASONING_EFFORT", "low")
    settings = install(platform, "--env-file", "given.env").settings()
    assert settings.hf_repo == GLM
    assert settings.model_profile.preset_id == "glm-4.7-flash"
    # What the file does not contain still comes from the environment.
    assert settings.default_reasoning_effort == "low"


@PLATFORMS
def test_given_file_replaces_a_model_that_fits_nowhere(install, platform, monkeypatch):
    write_file("given.env", {"HF_REPO": LLAMA})
    monkeypatch.setenv("COLAB_SERVE_HF_REPO", TOO_LARGE)
    assert install(platform, "--env-file", "given.env").settings().hf_repo == LLAMA


@PLATFORMS
@pytest.mark.parametrize(
    "values", [{"MODEL_ID": ODD_NAME}, {"MODEL_ID": "two\nlines"}, {"GPU_TIERS": A100_ONLY}]
)
def test_values_beside_a_given_file_arrive_unchanged(give, install, platform, values):
    write_file("given.env", {"DEFAULT_REASONING_EFFORT": "low"})
    give("environment", {**values, "DEFAULT_REASONING_EFFORT": "low"})
    expected = result(serve())
    give("environment", values)
    service = install(platform, "--env-file", "given.env")
    assert result(service.settings()) == expected
    if platform == "linux":  # in `Environment=`, `$` is an ordinary character
        assert "$$" not in service.definition


@pytest.mark.parametrize("in_flag", [False, True])
def test_line_breaks_stay_inside_the_value(install, in_flag, monkeypatch):
    name = "a\r\nExecStartPre=/bin/false\rb"
    flags = ["--model-id", name] if in_flag else []
    if not in_flag:
        monkeypatch.setenv("COLAB_SERVE_MODEL_ID", name)
    service = install("linux", *flags)
    assert service.settings().model_id == name
    assert not [x for x in service.definition.splitlines() if x.startswith("ExecStartPre")]


@pytest.mark.parametrize("model", ["", "my-model"])
@pytest.mark.parametrize("folder", ["a$b", "a${HOME}b", "a%hb", "a\\eb", "it's", 'a"b', "a b", "a=b"])
def test_path_of_python_arrives_unchanged(install, monkeypatch, folder, model):
    if model:
        monkeypatch.setenv("COLAB_SERVE_MODEL_ID", model)
    monkeypatch.setattr(sys, "executable", f"/opt/{folder}/bin/python")
    service = install("linux")
    assert service.settings().model_id == (model or "qwen4-35b-a3b")
    # systemd refuses these characters in the path of the program itself.
    program = re.search(r"^ExecStart=(.*)$", service.definition, re.MULTILINE)[1]
    if set(folder) & set("\\'\""):
        assert program.startswith("/usr/bin/env ")


def test_equals_sign_in_the_path_of_python(install, monkeypatch, tmp_path):
    """`env` takes a path with `=` for a variable, so the command line has to really run."""
    python = tmp_path / "a=b$c" / "python"
    python.parent.mkdir()
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$0 $COLAB_SERVE_MODEL_ID $*"\n')
    python.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setenv("COLAB_SERVE_MODEL_ID", ODD_NAME)
    run = subprocess.run
    definition = install("linux", *PRESET_GLM).definition
    command = re.search(r"^ExecStart=(.*)$", definition, re.MULTILINE)[1]
    output = run(systemd_words(command, "%$"), capture_output=True, text=True, check=True).stdout
    assert output == f"{python} {ODD_NAME} -m colab_serve.cli serve {' '.join(PRESET_GLM)}\n"


def test_definition_without_model_settings_stays_the_same(install, monkeypatch):
    monkeypatch.setenv("COLAB_SERVE_GOOGLE_CLOUD_PROJECT", "project-1")
    command = [sys.executable, "-m", "colab_serve.cli", "serve", "--port", "8001"]
    assert install("linux", "--port", "8001").definition == (
        "[Unit]\n"
        "Description=colab-serve OpenAI-compatible scale-to-zero Colab LLM proxy\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={Path.cwd()}\n"
        f'Environment="PATH={build_service_path(platform="linux")}"\n'
        'Environment="COLAB_SERVE_GOOGLE_CLOUD_PROJECT=project-1"\n'
        f"ExecStart={shlex.join(command)}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "KillSignal=SIGTERM\n"
        "TimeoutStopSec=45\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    assert plistlib.loads(install("darwin", "--port", "8001").path.read_bytes()) == {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": command,
        "WorkingDirectory": str(Path.cwd()),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ExitTimeOut": 45,
        "EnvironmentVariables": {
            "PATH": build_service_path(platform="darwin"),
            "COLAB_SERVE_GOOGLE_CLOUD_PROJECT": "project-1",
        },
        "StandardOutPath": str(launchd_log_path()),
        "StandardErrorPath": str(launchd_log_path()),
    }


@PLATFORMS
@pytest.mark.parametrize("in_file", [False, True])
def test_hugging_face_token_is_not_written(install, platform, in_file, monkeypatch, capfd):
    values = {"HF_TOKEN": "hf_secret", "MODEL_ID": "my-model"}
    flags = []
    if in_file:
        write_file("given.env", values)
        flags = ["--env-file", "given.env"]
    else:
        for name, value in values.items():
            monkeypatch.setenv(f"COLAB_SERVE_{name}", value)
    service = install(platform, *flags)
    assert service.settings().model_id == "my-model"
    assert "hf_secret" not in service.definition
    captured = capfd.readouterr()
    assert "hf_secret" not in captured.out + captured.err
