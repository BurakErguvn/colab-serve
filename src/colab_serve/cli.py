"""Command-line interface for colab-serve (serve, presets, plan, check, status, stop)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import uvicorn
from pydantic import create_model
from pydantic_settings import DotEnvSettingsSource, EnvSettingsSource
from uvicorn.config import STARTUP_FAILURE

from colab_serve import __version__
from colab_serve.catalog import MODEL_PRESETS
from colab_serve.colab_driver import (
    PROJECT_REQUIRED,
    PROJECT_VARIABLE,
    ColabCLIBackend,
    ColabDriverError,
)
from colab_serve.config import MODEL_FIELDS, Settings, clean_project_id
from colab_serve.server import create_app
from colab_serve.service import (
    install_service,
    restart_service,
    service_logs,
    service_status,
    uninstall_service,
)
from colab_serve.tier_selector import (
    build_tiers_for_profile,
    largest_slot_ctx,
    select_tier_for_demand,
)


class _CommandSettings(Settings):
    """Settings whose model is not resolved yet, because a flag may still replace it."""

    def model_post_init(self, __context: Any) -> None:
        pass


# For the commands that do not use the model. They take any value for its settings, so that a wrong
# one does not keep `stop` from stopping a GPU.
_SettingsWithoutModel = create_model(
    "_SettingsWithoutModel",
    __base__=_CommandSettings,
    **{name: (Any, None) for name in MODEL_FIELDS},
)


def _load_settings(args: argparse.Namespace) -> Settings:
    """Load the settings of a command. A flag wins over the environment, and that over `.env`."""
    if args.command not in ("serve", "plan") and getattr(args, "service_action", None) != "install":
        return _SettingsWithoutModel()

    env_file = getattr(args, "env_file", None)
    from_file: dict[str, Any] = {}
    if env_file:  # given to `service install`, where it wins over the environment
        from_file = DotEnvSettingsSource(Settings, env_file=env_file)()
    settings = _CommandSettings(**{k: v for k, v in from_file.items() if k in MODEL_FIELDS})

    # An empty value means that the setting is not given.
    given = {
        name: value
        for name in MODEL_FIELDS
        if name in settings.model_fields_set and (value := getattr(settings, name)) != ""
    }
    # `.env.example` used to contain these defaults, so in a copy of it they are not a choice.
    for name in ("hf_repo", "model_id"):
        if given.get(name, "").strip().lower() == Settings.model_fields[name].default.lower():
            del given[name]

    if args.preset:  # chooses the model, so the one from the environment does not apply
        for name in ("hf_repo", "model_id", "upstream_model_alias"):
            given.pop(name, None)
        given["preset"] = args.preset
    if args.hf_repo:
        given["hf_repo"] = args.hf_repo
    if args.model_id:
        given["model_id"] = given["upstream_model_alias"] = args.model_id
    elif "model_id" in given:
        given.setdefault("upstream_model_alias", given["model_id"])
    if args.quant:
        given["default_quant"] = args.quant
    if args.no_reasoning:
        given["enable_reasoning_controls"] = False
    if args.no_engram_offload:
        given["enable_engram_offload"] = False

    for name in MODEL_FIELDS:
        default = Settings.model_fields[name].get_default(call_default_factory=True)
        setattr(settings, name, given.get(name, default))
    settings.recompute_profile_and_tiers(explicit_fields=set(given))
    return settings


def _cmd_presets() -> int:
    rows = [("PRESET", "ARCH", "4-BIT", "ELIGIBLE GPUS", "MAX SLOTS", "REASONING", "HF REPO")]
    for preset_id, prof in MODEL_PRESETS.items():
        tiers = build_tiers_for_profile(prof)
        ordered = sorted(tiers.values(), key=lambda t: t.rank)
        gpu_list = " -> ".join(t.name for t in ordered)
        arch = f"{prof.total_params_b:g}B" + (
            f"/A{prof.active_params_b:g}B" if prof.is_moe else " Dense"
        )
        size_str = f"~{prof.vram_weights_gb:g} GB"
        max_slots = f"{ordered[0].parallel_slots}-{ordered[-1].parallel_slots}" if len(ordered) > 1 else str(ordered[0].parallel_slots)
        reason = "/".join(prof.reasoning_efforts) if prof.supports_reasoning else "off"
        rows.append((preset_id, arch, size_str, gpu_list, max_slots, reason, prof.hf_repo))

    widths = [max(len(value) for value in column) for column in zip(*rows)]
    header, *lines = (
        "  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip() for row in rows
    )
    print(header)
    print("-" * len(header))
    for line in lines:
        print(line)
    return 0


def _cmd_plan(settings: Settings) -> int:
    prof = settings.model_profile
    tiers = settings.gpu_tiers
    ordered = sorted(tiers.values(), key=lambda t: t.rank)

    print(f"Model:     {settings.model_id} ({prof.description})")
    print(f"HF Repo:   {settings.hf_repo}")
    print(f"Reasoning: {'/'.join(prof.reasoning_efforts) if settings.enable_reasoning_controls else 'disabled'}")
    print()
    print("Eligible Colab GPU Tiers:")
    print(f"  {'GPU':<6} {'QUANT':<11} {'SLOTS':<7} {'TOTAL CTX':<11} {'MAX/SLOT':<10} {'CU/HR':<7} {'FALLBACK'}")
    for t in ordered:
        fb = " -> ".join(t.fallback_tiers) if t.fallback_tiers else "-"
        print(
            f"  {t.name:<6} {settings.effective_quant(t):<11} {t.parallel_slots:<7} "
            f"{t.total_ctx:<11} {t.max_ctx_per_slot:<10} ~{t.est_cu_per_hour:<6.1f} {fb}"
        )

    print()
    print("Automatic Routing Matrix (GPU requested first, by context per request):")
    contexts = [32768, 65536, 131072]
    longest = largest_slot_ctx(tiers)
    first = [select_tier_for_demand(tiers, 1, c) if c <= longest else "-" for c in contexts]
    for label, cells in (("CONTEXT", [f"{c // 1024}K" for c in contexts]), ("FIRST GPU", first)):
        print(f"  {label:<11}" + "".join(f"{cell:<6}" for cell in cells).rstrip())
    print()
    print("More requests than slots wait for a free one; a running GPU is never replaced by another.")
    return 0


def _cmd_check(settings: Settings) -> int:
    print(f"colab-serve v{__version__} environment check\n")

    colab_path = shutil.which(settings.colab_binary)
    if colab_path:
        print(f"[OK] colab CLI found: {colab_path}")
    else:
        print(
            f"[FAIL] '{settings.colab_binary}' not found in PATH. "
            "Install with: uv tool install google-colab-cli==0.8.1"
        )
        return 1

    failed = False

    def _fail(message: str) -> None:
        nonlocal failed
        failed = True
        print(f"[FAIL] {message}")

    ssh_path = shutil.which("ssh")
    if ssh_path:
        print(f"[OK] ssh client found: {ssh_path}")
    else:
        _fail("'ssh' not found in PATH.")

    key_path = settings.expanded_ssh_identity
    pub_path = key_path.with_suffix(key_path.suffix + ".pub")
    if key_path.exists():
        print(f"[OK] SSH identity found: {key_path} (pub exists: {pub_path.exists()})")
    else:
        print(f"[WARN] SSH identity not found at {key_path}. Generate with: ssh-keygen -t ed25519")

    backend = ColabCLIBackend(settings)

    api_usable = settings.google_cloud_project is not None
    if api_usable:
        print("[OK] Google Cloud project is set")
    else:
        _fail(PROJECT_REQUIRED)

    async def _run_checks() -> None:
        nonlocal api_usable
        try:
            await backend.check_bridge()
        except ColabDriverError as exc:
            _fail(str(exc))
            api_usable = False

        auth = await backend.check_auth()
        if auth.authenticated:
            who = f" ({auth.email})" if auth.email else ""
            print(f"[OK] colab CLI authenticated{who}")
        else:
            print("[WARN] colab CLI is NOT authenticated yet.")
            print("       Run `colab whoami` once in your terminal to complete Google OAuth login.")
            return

        if api_usable:
            try:
                await backend.list_runtimes()
                print("[OK] Colab API works with this account and project")
            except ColabDriverError as exc:
                _fail(str(exc))

        usage = await backend.get_usage()
        if usage.balance_cu is not None or usage.burn_rate_cu_per_hour is not None:
            print(
                f"[OK] colab usage: balance={usage.balance_cu} CU, "
                f"rate={usage.burn_rate_cu_per_hour} CU/hr"
            )
        elif usage.raw_output:
            print(f"[INFO] colab usage output:\n{usage.raw_output}")

    asyncio.run(_run_checks())
    return 1 if failed else 0


class _DrainingServer(uvicorn.Server):
    """uvicorn server that reports the start of its shutdown before waiting for open requests."""

    def __init__(self, config: uvicorn.Config, on_shutdown: Callable[[], None]) -> None:
        super().__init__(config)
        self._on_shutdown = on_shutdown

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._on_shutdown()
        await super().shutdown(sockets=sockets)


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    if args.idle_timeout is not None:
        settings.idle_timeout_seconds = args.idle_timeout
    if args.coalesce is not None:
        settings.burst_coalesce_seconds = args.coalesce

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    app = create_app(settings=settings)
    # Keep 10s of the shutdown budget for closing the tunnel and stopping the Colab session.
    graceful_seconds = min(
        settings.graceful_shutdown_seconds,
        max(0, int(settings.shutdown_timeout_seconds - 10)),
    )
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level="debug" if args.debug else "info",
        timeout_graceful_shutdown=graceful_seconds,
    )
    server = _DrainingServer(config, on_shutdown=lambda: app.state.manager.begin_drain())
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    return 0 if server.started else STARTUP_FAILURE


def _cmd_status(settings: Settings) -> int:
    url = f"http://{settings.host}:{settings.port}/admin/status"
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    try:
        resp = httpx.get(url, headers=headers, timeout=5.0)
        resp.raise_for_status()
        print(json.dumps(resp.json(), indent=2))
        return 0
    except Exception as exc:
        print(f"Could not reach colab-serve server at {url}: {exc}", file=sys.stderr)
        return 1


def _cmd_stop(args: argparse.Namespace, settings: Settings) -> int:
    url = f"http://{settings.host}:{settings.port}/admin/shutdown"
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    stopped_via_api = False
    try:
        # The server may use its whole shutdown budget before it answers.
        timeout = settings.shutdown_timeout_seconds + 10.0
        resp = httpx.post(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        print(json.dumps(resp.json(), indent=2))
        stopped_via_api = True
    except Exception as exc:
        print(f"Proxy at {url} unreachable ({exc}).", file=sys.stderr)

    if args.force_colab:
        backend = ColabCLIBackend(settings)

        async def _force_stop() -> bool:
            """Return False if a VM that colab-serve started may still be running."""
            complete = True
            if settings.google_cloud_project is None:
                print(f"Not looking for VMs that colab-serve started: {PROJECT_REQUIRED}")
            else:
                try:
                    complete = await backend.stop_recorded_sessions()
                except ColabDriverError as exc:
                    print(exc, file=sys.stderr)
                    complete = False
            code, out, err = await backend._run_colab(["stop", "--all"], timeout=30.0)
            print((out or err).strip() or f"colab stop --all exited with {code}")
            return complete

        return 0 if asyncio.run(_force_stop()) else 1

    return 0 if stopped_via_api else 1


def _collect_serve_args(args: argparse.Namespace) -> list[str]:
    forwarded: list[str] = []
    if args.host:
        forwarded.extend(["--host", args.host])
    if args.port:
        forwarded.extend(["--port", str(args.port)])
    if args.preset:
        forwarded.extend(["--preset", args.preset])
    if args.hf_repo:
        forwarded.extend(["--hf-repo", args.hf_repo])
    if args.model_id:
        forwarded.extend(["--model-id", args.model_id])
    if args.quant:
        forwarded.extend(["--quant", args.quant])
    if args.no_reasoning:
        forwarded.append("--no-reasoning")
    if args.no_engram_offload:
        forwarded.append("--no-engram-offload")
    if args.idle_timeout is not None:
        forwarded.extend(["--idle-timeout", str(args.idle_timeout)])
    if args.coalesce is not None:
        forwarded.extend(["--coalesce", str(args.coalesce)])
    return forwarded


def _service_project(env_file: Path | None) -> tuple[str | None, str | None]:
    """Return the project to write to the service definition, and the one the service will use.

    The service does not see the environment of this command. It reads the `.env` file of the
    working directory by itself, so a project that is only there is not written.
    """

    def read(path: Path) -> str | None:
        return DotEnvSettingsSource(Settings, env_file=path)().get("google_cloud_project")

    own = clean_project_id(EnvSettingsSource(Settings)().get("google_cloud_project"))
    local = read(Path(".env"))
    given = read(env_file) if env_file is not None else local
    if sys.platform == "darwin":  # launchd cannot read a file
        written = own if env_file is None or given is None else clean_project_id(given)
        return written, written or clean_project_id(local)
    # In a systemd unit, the file wins over the variables that are written there.
    return own, clean_project_id(given if given is not None else own or local)


def _model_variables(source: EnvSettingsSource) -> dict[str, str]:
    """Return the model settings of `source` as environment variables."""
    variables: dict[str, str] = {}
    for name in MODEL_FIELDS:
        value = source.env_vars.get(f"colab_serve_{name}")
        if value is None:
            continue
        if name == "gpu_tiers":  # a value in a systemd unit has to fit on one line
            value = json.dumps(json.loads(value))
        variables[f"COLAB_SERVE_{name.upper()}"] = value
    return variables


def _cmd_service(args: argparse.Namespace, settings: Settings) -> int:
    action = args.service_action
    if action == "install":
        serve_args = _collect_serve_args(args)
        env_file = Path(args.env_file) if args.env_file else None
        written, used = _service_project(env_file)
        environment = {PROJECT_VARIABLE: written} if written else {}
        overrides = _model_variables(EnvSettingsSource(Settings))
        if env_file is not None:  # wins over the environment of this command, unlike `.env`
            environment |= overrides
            overrides = {}
            if sys.platform == "darwin":  # launchd cannot read a file
                environment |= _model_variables(DotEnvSettingsSource(Settings, env_file=env_file))
        path = install_service(
            serve_args,
            colab_binary=settings.colab_binary,
            env_file=env_file,
            environment=environment,
            overrides=overrides,
        )
        print(f"[OK] Installed and started background service: {path}")
        print("     Zero Colab credits are used while idle; GPUs only start on incoming requests.")
        if used is None:
            print(f"[WARN] {PROJECT_REQUIRED}")
        return 0

    if action == "uninstall":
        existed = uninstall_service()
        if existed:
            print("[OK] Stopped and removed colab-serve background service.")
        else:
            print("[INFO] colab-serve background service was not installed.")
        return 0

    if action == "restart":
        code = restart_service()
        if code == 0:
            print("[OK] Restarted colab-serve background service.")
        return code

    if action == "status":
        code = service_status()
        url = f"http://{settings.host}:{settings.port}/health"
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code == 200:
                print("\nHealth endpoint:", json.dumps(resp.json()))
        except Exception:
            pass
        return code

    if action == "logs":
        return service_logs(lines=args.lines, follow=args.follow)

    return 1


def _add_model_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Built-in model preset (run `colab-serve presets` to list them)",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Hugging Face GGUF repository (default: unsloth/Qwen4-35B-A3B-GGUF)",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Public OpenAI model ID exposed on /v1/models",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default=None,
        help="Override GGUF quant tag across all tiers (e.g. Q4_K_M, UD-IQ4_XS)",
    )
    parser.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Disable reasoning_effort / thinking template controls",
    )
    parser.add_argument(
        "--no-engram-offload",
        action="store_true",
        help="Disable Qwen4 per_layer_token_embd CPU offload flag",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-serve",
        description="Scale-to-zero OpenAI-compatible LLM server on Google Colab GPUs.",
    )
    parser.add_argument("--version", action="version", version=f"colab-serve {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the local OpenAI-compatible proxy server")
    serve_p.add_argument("--host", type=str, default=None, help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port (default: 8000)")
    _add_model_flags(serve_p)
    serve_p.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Idle seconds before automatically stopping the Colab GPU (default: 600)",
    )
    serve_p.add_argument(
        "--coalesce",
        type=float,
        default=None,
        help="Cold-start burst coalescing window in seconds (default: 2.5)",
    )
    serve_p.add_argument("--debug", action="store_true", help="Enable debug logging")

    sub.add_parser("presets", help="List all built-in open-source model presets and eligible Colab GPUs")

    plan_p = sub.add_parser(
        "plan",
        help="Preview automatic GPU tier selection and routing matrix for a preset or custom GGUF",
    )
    _add_model_flags(plan_p)

    sub.add_parser("check", help="Check colab CLI, SSH key, auth status, Colab API, and compute-unit balance")
    sub.add_parser(
        "status", help="Show active Colab runtime and usage history from the running proxy"
    )

    stop_p = sub.add_parser("stop", help="Immediately stop the active Colab GPU runtime")
    stop_p.add_argument(
        "--force-colab",
        action="store_true",
        help="Also stop every VM that colab-serve started from this computer, and run "
        "`colab stop --all`, which stops the sessions you opened with `colab` by hand",
    )

    svc_p = sub.add_parser(
        "service",
        help="Manage colab-serve as an auto-start background service (Linux systemd / macOS launchd)",
    )
    svc_sub = svc_p.add_subparsers(dest="service_action", required=True)

    svc_install = svc_sub.add_parser("install", help="Install and start the background service")
    svc_install.add_argument("--host", type=str, default=None, help="Bind host (default: 127.0.0.1)")
    svc_install.add_argument("--port", type=int, default=None, help="Bind port (default: 8000)")
    _add_model_flags(svc_install)
    svc_install.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Idle seconds before automatically stopping the Colab GPU (default: 600)",
    )
    svc_install.add_argument(
        "--coalesce",
        type=float,
        default=None,
        help="Cold-start burst coalescing window in seconds (default: 2.5)",
    )
    svc_install.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional .env file path for systemd EnvironmentFile (on macOS, only the Google Cloud "
        "project and the model settings are taken from it)",
    )

    svc_sub.add_parser("uninstall", help="Stop, disable, and remove the background service")
    svc_sub.add_parser("status", help="Show background service and /health status")
    svc_sub.add_parser("restart", help="Restart the background service")

    svc_logs = svc_sub.add_parser("logs", help="View background service logs")
    svc_logs.add_argument("-n", "--lines", type=int, default=50, help="Number of log lines (default: 50)")
    svc_logs.add_argument("-f", "--follow", action="store_true", help="Follow logs live")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = _load_settings(args)
    except ValueError as exc:  # for example an unknown preset, or a model that fits on no GPU
        print(f"colab-serve: error: {exc}", file=sys.stderr)
        return 1

    if args.command == "presets":
        return _cmd_presets()
    if args.command == "plan":
        return _cmd_plan(settings)
    if args.command == "check":
        return _cmd_check(settings)
    if args.command == "serve":
        return _cmd_serve(args, settings)
    if args.command == "status":
        return _cmd_status(settings)
    if args.command == "stop":
        return _cmd_stop(args, settings)
    if args.command == "service":
        return _cmd_service(args, settings)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
