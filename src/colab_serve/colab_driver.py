"""Async wrapper around the Colab API, google-colab-cli and OpenSSH local port-forwarding."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import socket
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import TypeAdapter

from colab_serve.config import GPUTierConfig, Settings
from colab_serve.remote_bootstrap import render_bootstrap_script
from colab_serve.session_records import _SessionRecords

logger = logging.getLogger(__name__)

# How long one attempt to open a tunnel waits until llama-server answers through it.
TUNNEL_READY_TIMEOUT_SECONDS = 30.0

# Service managers and Ctrl+C also signal our child processes. Ignored signals survive exec, so
# the child outlives them and keeps its PID. `preexec_fn` has no such effect under uvloop.
_IGNORE_STOP_SIGNALS = ("/bin/sh", "-c", 'trap "" TERM INT; exec "$@"', "sh")

_BRIDGE = Path(__file__).with_name("colab_api_bridge.py")
PROJECT_VARIABLE = "COLAB_SERVE_GOOGLE_CLOUD_PROJECT"
_ENABLE_API_URL = "https://console.cloud.google.com/apis/library/colaboratory.googleapis.com"
_COLAB_URL = "https://colab.research.google.com"

PROJECT_REQUIRED = (
    f"{PROJECT_VARIABLE} is not set to a valid Google Cloud project ID, so no Colab GPU can be "
    "requested. Create a project at https://console.cloud.google.com/projectcreate, enable the "
    f"Colab API at {_ENABLE_API_URL}, and set {PROJECT_VARIABLE} to the ID of the project (not "
    "its display name)."
)
_NOT_SIGNED_IN = (
    "colab-cli is not authenticated. Run `colab whoami` once interactively in your terminal."
)
_INCOMPATIBLE_CLI = (
    "The installed `colab` command is not compatible with this version of colab-serve. Run "
    "`uv tool install google-colab-cli==0.8.1`."
)

# Reasons and codes with which the Colab API refuses a request
_PROJECT_REASONS = {
    "SERVICE_DISABLED",
    "USER_PROJECT_DENIED",
    "CONSUMER_INVALID",
    "RESOURCE_PROJECT_INVALID",
}
_NO_PERMISSION = {"PERMISSION_DENIED", "UNAUTHENTICATED", "HTTP 401", "HTTP 403"}
_GPU_UNAVAILABLE = {"FAILED_PRECONDITION", "INVALID_ARGUMENT", "HTTP 400"}

# Found anywhere in a line: progress bars end without a newline, so the next line sticks to them.
_PHASE_REPORT = re.compile(
    r"\[colab-serve\] Phase: (installing_llama_cpp|downloading_model|loading_model)"
    r"(?![A-Za-z0-9_])"
)

_RUNTIME_NAME = re.compile(r"[a-z]([a-z0-9-]{0,61}[a-z0-9])?")


def _shielded_cmd(cmd: list[str]) -> list[str]:
    """Wrap `cmd` so that SIGTERM and SIGINT do not interrupt it."""
    if shutil.which(cmd[0]) is None:
        # Without the wrapper the spawn itself fails like this; keep it that way.
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), cmd[0])
    return [*_IGNORE_STOP_SIGNALS, *cmd]


async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    await proc.wait()


async def _error_output(proc: asyncio.subprocess.Process) -> str:
    """Return the end of what an ended process wrote to stderr, for an error message."""
    assert proc.stderr is not None
    output = b""
    try:
        # A child of the process, like the ProxyCommand of ssh, can keep the pipe open.
        async with asyncio.timeout(1.0):
            while chunk := await proc.stderr.read(65536):
                output += chunk
    except TimeoutError:
        pass
    # Shortened last: a token that was cut in two would not be recognized.
    return _redact(output.decode("utf-8", errors="replace")).strip()[-2000:] or "no output"


class ColabDriverError(RuntimeError):
    """Base error for Colab CLI / tunnel operations."""


class AuthRequiredError(ColabDriverError):
    """Raised when colab-cli is not authenticated yet."""


class QuotaUnavailableError(ColabDriverError):
    """Raised when the requested GPU tier cannot be allocated due to quota/entitlement."""


class _UnclearOutcomeError(ColabDriverError):
    """Raised when a request to the Colab API may or may not have taken effect."""

    timed_out = False


@dataclass
class AuthInfo:
    authenticated: bool
    email: str | None = None
    raw_output: str = ""


@dataclass
class UsageSnapshot:
    balance_cu: float | None = None
    burn_rate_cu_per_hour: float | None = None
    raw_output: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class BootstrapResult:
    gpu_name: str
    vram_mib: int
    ram_mib: int
    cuda_major: int | None
    quant: str
    parallel_slots: int
    total_ctx: int
    offload_engram_cpu: bool
    download_sec: float
    load_sec: float
    pid: int | None = None
    llama_cpp_version: str | None = None


@dataclass
class TunnelHandle:
    local_port: int
    remote_port: int
    base_url: str
    process: asyncio.subprocess.Process | None = None

    @property
    def is_alive(self) -> bool:
        if self.process is None:
            return True
        return self.process.returncode is None

    async def close(self) -> None:
        if self.process is None:
            return
        if self.process.returncode is None:
            # The tunnel ignores SIGTERM (see _IGNORE_STOP_SIGNALS); SIGHUP ends it at once.
            try:
                self.process.send_signal(signal.SIGHUP)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                await _kill_and_reap(self.process)
            except asyncio.CancelledError:
                await _kill_and_reap(self.process)
                raise


@dataclass
class OrphanedSession:
    """A running session of ours that no colab-serve process managed until it was found.

    `tier` and `bootstrap` are None unless the session is what the current settings would start.
    """

    session_name: str
    tier: GPUTierConfig | None = None
    bootstrap: BootstrapResult | None = None
    started_at: float | None = None  # when the model server became ready


@runtime_checkable
class RuntimeBackend(Protocol):
    # Called in the event loop with (session_name, phase) when the VM script starts a new phase.
    on_phase: Callable[[str, str], None] | None

    async def check_auth(self) -> AuthInfo: ...
    async def get_usage(self) -> UsageSnapshot: ...
    async def create_session(self, session_name: str, gpu: str, high_mem: bool) -> None: ...
    async def bootstrap_server(self, session_name: str, tier: GPUTierConfig) -> BootstrapResult: ...
    async def open_tunnel(
        self,
        session_name: str,
        local_port: int,
        remote_port: int,
        force: bool = False,
    ) -> TunnelHandle: ...
    async def stop_session(
        self,
        session_name: str,
        tunnel: TunnelHandle | None = None,
    ) -> None: ...
    async def list_sessions(self) -> list[OrphanedSession]:
        """Take over all orphaned sessions; from then on they belong to the caller."""
        ...


def _is_auth_prompt(text: str) -> bool:
    low = text.lower()
    return (
        "to authorize colab-cli" in low
        or "enter the authorization code" in low
        or "visit this url in any browser" in low
    )


def _redact(text: str) -> str:
    """Hide the connection tokens and addresses of VMs in the output of a command."""
    text = re.sub(r"(colab-runtime-proxy-token=)[^\s&\"'<>]+", r"\1[redacted]", text, flags=re.I)
    return re.sub(r"(?<![\w.-])[\w.-]+\.colab\.dev\b", "[redacted]", text, flags=re.I)


def _python_of(command: str) -> str:
    """Return the Python interpreter that runs a Python script, from its first lines."""
    script = shutil.which(command)
    if script is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), command)
    python: str | None = None
    try:
        with open(script, encoding="utf-8", errors="replace") as file:
            first, second = file.readline(4096), file.readline(4096)
        if first.startswith("#!/bin/sh") and second.startswith("'''exec'"):
            python = shlex.split(second)[1]  # written for paths that a first line cannot hold
        elif first.startswith("#!"):
            program, *arguments = first[2:].split()
            python = arguments[0] if os.path.basename(program) == "env" else program
    except (OSError, ValueError, IndexError):
        pass
    if python is not None and os.path.basename(python).lower().startswith("python"):
        python = shutil.which(python)
        if python is not None:
            return python
    raise ColabDriverError(_INCOMPATIBLE_CLI)


def parse_usage_output(raw: str) -> UsageSnapshot:
    """Best-effort parser for `colab usage` output (balance and CU/hr rate)."""
    balance: float | None = None
    rate: float | None = None

    bal_match = re.search(
        r"(?:balance|remaining|available)[^\d]*(\d+(?:\.\d+)?)",
        raw,
        re.IGNORECASE,
    )
    if bal_match:
        balance = float(bal_match.group(1))

    rate_match = re.search(
        r"(?:rate|burn|usage)[^\d]*(\d+(?:\.\d+)?)\s*(?:cu|units?|/h|per\s*hour)?",
        raw,
        re.IGNORECASE,
    )
    if rate_match:
        rate = float(rate_match.group(1))

    return UsageSnapshot(
        balance_cu=balance,
        burn_rate_cu_per_hour=rate,
        raw_output=raw.strip(),
    )


async def _accepts_connections(port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 1.0)
    except TimeoutError:
        return True  # a listener that is too busy to accept; a free port refuses at once
    except OSError:
        return False
    # Without a listener, the system can by chance connect a socket to itself.
    connected = writer.get_extra_info("sockname") != writer.get_extra_info("peername")
    writer.close()
    return connected


async def _usable_local_port(preferred: int) -> int:
    """Return the preferred port, or a free one if something already uses it.

    The tunnel of a crashed colab-serve can outlive it. Its `/health` would answer for ours.
    """
    with socket.socket() as probe:
        # As ssh does; otherwise connections that were just closed would make the port look used.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", preferred))
            in_use = False
        except OSError as exc:
            in_use = exc.errno == errno.EADDRINUSE  # ssh reports any other problem
    # On macOS, bind() succeeds although another process listens on all addresses.
    if not in_use and not await _accepts_connections(preferred):
        return preferred
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class ColabCLIBackend:
    """Concrete RuntimeBackend powered by google-colab-cli and OpenSSH."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._records = _SessionRecords(Path(settings.state_dir))
        self._reported_runtimes: set[str] = set()
        self.on_phase: Callable[[str, str], None] | None = None

    def _base_cmd(self) -> list[str]:
        cmd = [self._settings.colab_binary, "--auth", self._settings.colab_auth]
        if self._settings.colab_config_path:
            cmd.extend(["--config", self._settings.colab_config_path])
        return cmd

    async def _run(
        self,
        cmd: list[str],
        *,
        timeout: float | None,
        ignore_stop_signals: bool = False,
        env: dict[str, str] | None = None,
    ) -> tuple[int, bytes, bytes]:
        """Run a command to its end; a timeout (TimeoutError) or a cancellation kills it."""
        logger.debug("Running command: %s", " ".join(cmd))
        proc = await asyncio.create_subprocess_exec(
            *(_shielded_cmd(cmd) if ignore_stop_signals else cmd),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            limit = timeout if timeout is not None and timeout > 0 else None
            stdout, stderr = await asyncio.wait_for(proc.communicate(), limit)
        except BaseException:
            await _kill_and_reap(proc)
            raise
        return proc.returncode or 0, stdout, stderr

    def _api_command(self, operation: str, *args: str) -> list[str]:
        """Return the command for an operation of the bridge; raise if the API cannot be used."""
        python = _python_of(self._settings.colab_binary)
        if self._settings.google_cloud_project is None and operation != "check":
            raise ColabDriverError(PROJECT_REQUIRED)
        cmd = [python, "-I", str(_BRIDGE), "--auth", self._settings.colab_auth]
        if self._settings.colab_config_path:
            cmd.extend(["--config", self._settings.colab_config_path])
        return [*cmd, operation, *args]

    async def _call_api(
        self,
        purpose: str,
        cmd: list[str],
        *,
        timeout: float | None = 20.0,
        ignore_stop_signals: bool = False,
        creating: bool = False,
    ) -> dict[str, Any]:
        """Run the bridge and return its result. `purpose` completes "Could not ..."."""
        # Not on the command line, where every user of the computer could read it.
        env = {**os.environ, PROJECT_VARIABLE: self._settings.google_cloud_project or ""}
        try:
            _, stdout, _ = await self._run(
                cmd, timeout=timeout, ignore_stop_signals=ignore_stop_signals, env=env
            )
        except TimeoutError:
            error = _UnclearOutcomeError(f"Could not {purpose}: timed out after {timeout}s")
            error.timed_out = True
            raise error from None
        try:
            result = json.loads(stdout)
        except ValueError:
            result = {"error": "unclear", "detail": "the Colab API bridge ended without a result"}
        match result.get("error"):
            case None:
                return result
            case "auth":
                raise AuthRequiredError(_NOT_SIGNED_IN)
            case "incompatible":
                raise ColabDriverError(_INCOMPATIBLE_CLI)
            case "refused":
                raise self._refusal(purpose, result["status"], result["reason"], creating)
            case "failed":
                raise ColabDriverError(f"Could not {purpose}: {result['detail']}")
        raise _UnclearOutcomeError(f"Could not {purpose}: {result['detail']}")

    @staticmethod
    def _refusal(
        purpose: str, status: str, reason: str | None, creating: bool
    ) -> ColabDriverError:
        message = f"Could not {purpose}: Colab answered {reason or status}."
        if reason in _PROJECT_REASONS or status in _NO_PERMISSION:
            return ColabDriverError(
                f"{message} Check that {PROJECT_VARIABLE} is the ID of a project that your "
                f"Google account may use, and that the Colab API is enabled in it: "
                f"{_ENABLE_API_URL}"
            )
        if reason == "TOO_MANY_ACTIVE_RUNTIMES":
            message += f" You can close a runtime that you do not need at {_COLAB_URL}."
        if creating and status in _GPU_UNAVAILABLE:
            return QuotaUnavailableError(message)
        return ColabDriverError(message)

    async def _run_colab(
        self,
        args: list[str],
        *,
        timeout: float | None = 60.0,
    ) -> tuple[int, str, str]:
        cmd = self._base_cmd() + args
        try:
            code, stdout_b, stderr_b = await self._run(cmd, timeout=timeout)
        except TimeoutError:
            raise ColabDriverError(f"Command timed out after {timeout}s: {' '.join(cmd)}")

        stdout = _redact(stdout_b.decode("utf-8", errors="replace"))
        stderr = _redact(stderr_b.decode("utf-8", errors="replace"))
        if _is_auth_prompt(f"{stdout}\n{stderr}"):
            raise AuthRequiredError(_NOT_SIGNED_IN)
        return code, stdout, stderr

    async def _run_colab_streaming(
        self,
        args: list[str],
        *,
        timeout: float | None = None,
    ) -> tuple[int, str]:
        """Run a colab CLI command for a session (`-s`) and pass its output on line by line.

        Every line goes to the logger, and the phases that the VM script reports to `on_phase`.
        """
        session_name = args[args.index("-s") + 1]
        cmd = self._base_cmd() + args
        logger.debug("Running streaming command: %s", " ".join(cmd))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        lines: list[str] = []

        async def _consume() -> None:
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if self.on_phase is not None:
                    for phase in _PHASE_REPORT.findall(line):
                        self.on_phase(session_name, phase)
                text = _redact(line)
                lines.append(text)
                if text:
                    logger.info("[remote] %s", text)
                if _is_auth_prompt(text):
                    raise AuthRequiredError(_NOT_SIGNED_IN)
            await proc.wait()

        try:
            if timeout is not None and timeout > 0:
                await asyncio.wait_for(_consume(), timeout=timeout)
            else:
                await _consume()
        except asyncio.TimeoutError:
            await _kill_and_reap(proc)
            raise ColabDriverError(f"Command timed out after {timeout}s: {' '.join(cmd)}")
        except BaseException:
            await _kill_and_reap(proc)
            raise

        return proc.returncode or 0, "\n".join(lines)

    async def check_auth(self) -> AuthInfo:
        try:
            code, stdout, stderr = await self._run_colab(["whoami"], timeout=15.0)
        except AuthRequiredError as exc:
            return AuthInfo(authenticated=False, raw_output=str(exc))

        combined = f"{stdout}\n{stderr}".strip()
        if code != 0:
            return AuthInfo(authenticated=False, raw_output=combined)

        email_match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", combined)
        return AuthInfo(
            authenticated=True,
            email=email_match.group(0) if email_match else None,
            raw_output=combined,
        )

    async def get_usage(self) -> UsageSnapshot:
        try:
            code, stdout, stderr = await self._run_colab(["usage"], timeout=20.0)
        except ColabDriverError as exc:
            logger.warning("Failed to fetch colab usage: %s", exc)
            return UsageSnapshot(raw_output=str(exc))
        combined = f"{stdout}\n{stderr}".strip()
        if code != 0:
            return UsageSnapshot(raw_output=combined)
        return parse_usage_output(combined)

    async def check_bridge(self) -> None:
        """Raise unless the installed `colab` command has what the bridge needs."""
        await self._call_api("check the `colab` command", self._api_command("check"))

    async def list_runtimes(self) -> list[dict[str, Any]]:
        """Return `name` and `cpu` of every VM of the account, whoever started it."""
        result = await self._call_api("list the Colab runtimes", self._api_command("list"))
        return result["runtimes"]

    async def list_sessions(self) -> list[OrphanedSession]:
        runtimes = await self.list_runtimes()
        names = [runtime["name"] for runtime in runtimes]
        ours = await self._records.existing(names)
        for name in (runtime["name"] for runtime in runtimes if not runtime["cpu"]):
            if name not in ours and name not in self._reported_runtimes:
                self._reported_runtimes.add(name)
                logger.info(
                    "Colab runtime %s was not started by colab-serve on this computer, so "
                    "colab-serve leaves it alone. If you do not need it, close it at %s.",
                    name,
                    _COLAB_URL,
                )
        claimed = await self._records.claim(names)
        # No awaits from here on: these sessions are ours now and must reach the caller.
        return [self._read_record(name, content) for name, content in claimed.items()]

    def _read_record(self, session_name: str, content: bytes) -> OrphanedSession:
        try:
            record = json.loads(content)
            tier = self._settings.gpu_tiers[record["tier"]]
            started_at = float(record["started_at"])
            if record["digest"] != self._bootstrap_digest(tier) or not math.isfinite(started_at):
                raise ValueError("started with other settings")
            bootstrap = TypeAdapter(BootstrapResult).validate_python(record["bootstrap"])
        except (ValueError, TypeError, LookupError, OverflowError, RecursionError) as exc:
            logger.info("Colab session %s cannot be reused: %r", session_name, exc)
            return OrphanedSession(session_name)
        return OrphanedSession(session_name, tier, bootstrap, started_at)

    async def create_session(self, session_name: str, gpu: str, high_mem: bool) -> None:
        # L4 has only one shape.
        shape = "SHAPE_HIGHMEM" if high_mem and gpu != "L4" else "SHAPE_STANDARD"
        cmd = self._api_command("create", session_name, gpu, shape)
        if len(session_name) > 63 or not _RUNTIME_NAME.fullmatch(session_name):
            raise ColabDriverError(
                f"Colab does not accept the session name {session_name!r}. It may have up to 63 "
                "lowercase letters, digits and hyphens, and must start with a letter and end with "
                "a letter or digit. Change COLAB_SERVE_SESSION_PREFIX."
            )
        try:
            await self._records.create(session_name)
            await self._call_api(
                f"start GPU {gpu} (high_mem={high_mem})",
                cmd,
                timeout=self._settings.allocation_timeout_seconds,
                ignore_stop_signals=True,
                creating=True,
            )
            return
        except _UnclearOutcomeError as exc:
            unclear: ColabDriverError = QuotaUnavailableError(str(exc)) if exc.timed_out else exc
        except (ColabDriverError, OSError):
            await self._records.discard(session_name)  # there is no VM
            raise
        except BaseException:
            await self._records.release(session_name)
            raise
        # The VM may exist, or appear only after this DELETE. Its record stays, so that a later
        # search finds it.
        try:
            await self._delete_runtime(session_name)
        except ColabDriverError as exc:
            logger.warning("%s", exc)
        finally:
            await self._records.release(session_name)
        raise unclear

    async def _delete_runtime(self, session_name: str) -> None:
        """Delete a VM; it is no error if there is none."""
        await self._call_api(
            f"stop Colab session {session_name}",
            self._api_command("delete", session_name),
            timeout=30.0,
            ignore_stop_signals=True,
        )

    def _bootstrap_env(self, tier: GPUTierConfig) -> list[str]:
        """Settings of the VM script for a tier. The Hugging Face token is not among them."""
        engram_tensor = (
            self._settings.model_profile.engram_offload_tensor or ""
            if self._settings.enable_engram_offload
            else ""
        )
        env_vars = [
            f"HF_REPO={self._settings.hf_repo}",
            f"QUANT={self._settings.effective_quant(tier)}",
            f"MODEL_ALIAS={self._settings.upstream_model_alias}",
            f"REMOTE_PORT={self._settings.remote_port}",
            f"PARALLEL_SLOTS={tier.parallel_slots}",
            f"TOTAL_CTX={tier.total_ctx}",
            f"ENABLE_ENGRAM_OFFLOAD={'1' if engram_tensor else '0'}",
            f"ENGRAM_OFFLOAD_TENSOR={engram_tensor}",
            f"OFFLOAD_ENGRAM_CPU={'1' if tier.offload_engram_cpu else '0'}",
            f"KV_CACHE_TYPE={tier.kv_cache_type}",
        ]
        if self._settings.enable_reasoning_controls:
            env_vars.append(f"DEFAULT_REASONING_EFFORT={self._settings.default_reasoning_effort}")
        if self._settings.llama_cpp_version:
            env_vars.append(f"LLAMA_CPP_VERSION={self._settings.llama_cpp_version}")
        return env_vars

    def _bootstrap_digest(self, tier: GPUTierConfig) -> str:
        """Identify the VM of this tier and what would run on it with the current settings."""
        parts = [
            tier.colab_gpu,
            tier.high_mem,
            render_bootstrap_script(),
            *self._bootstrap_env(tier),
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    async def bootstrap_server(
        self,
        session_name: str,
        tier: GPUTierConfig,
    ) -> BootstrapResult:
        script_text = render_bootstrap_script()
        digest = self._bootstrap_digest(tier)
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix="colab_serve_bootstrap_",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(script_text)
            tmp_path = Path(tmp.name)

        quant = self._settings.effective_quant(tier)
        env_vars = self._bootstrap_env(tier)
        if self._settings.hf_token:
            env_vars.append(f"HF_TOKEN={self._settings.hf_token}")

        remote_script = "/content/colab_serve_bootstrap.py"
        try:
            up_code, up_out, up_err = await self._run_colab(
                ["upload", "-s", session_name, str(tmp_path), remote_script],
                timeout=60.0,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        if up_code != 0:
            detail = (up_err or up_out).strip()[-1500:]
            raise ColabDriverError(f"Failed to upload bootstrap script (code={up_code}): {detail}")

        ssh_args = ["ssh", "-s", session_name]
        key_path = self._settings.expanded_ssh_identity
        if key_path.exists():
            ssh_args.extend(["-i", str(key_path)])
        ssh_args.extend(["--", "env", *env_vars, "python3", "-u", remote_script])

        code, output = await self._run_colab_streaming(ssh_args, timeout=None)

        if code != 0:
            detail = output.strip()[-2500:]
            raise ColabDriverError(f"Remote bootstrap failed (code={code}):\n{detail}")

        for line in reversed(output.splitlines()):
            if line.startswith("BOOTSTRAP_OK:"):
                payload = json.loads(line[len("BOOTSTRAP_OK:") :])
                result = BootstrapResult(
                    gpu_name=str(payload.get("gpu_name", tier.colab_gpu)),
                    vram_mib=int(payload.get("vram_mib", 0)),
                    ram_mib=int(payload.get("ram_mib", 0)),
                    cuda_major=payload.get("cuda_major"),
                    quant=str(payload.get("quant", quant)),
                    parallel_slots=int(payload.get("parallel_slots", tier.parallel_slots)),
                    total_ctx=int(payload.get("total_ctx", tier.total_ctx)),
                    offload_engram_cpu=bool(
                        payload.get("offload_engram_cpu", tier.offload_engram_cpu)
                    ),
                    download_sec=float(payload.get("download_sec", 0.0)),
                    load_sec=float(payload.get("load_sec", 0.0)),
                    pid=payload.get("pid"),
                    llama_cpp_version=payload.get("llama_cpp_version"),
                )
                record = {
                    "tier": tier.name,
                    "digest": digest,
                    "started_at": time.time(),
                    "bootstrap": asdict(result),
                }
                await self._records.complete(session_name, json.dumps(record).encode())
                return result

        raise ColabDriverError(
            f"Remote bootstrap exited 0 but did not emit BOOTSTRAP_OK marker.\nOutput:\n{output[-2000:]}"
        )

    async def open_tunnel(
        self,
        session_name: str,
        local_port: int,
        remote_port: int,
        force: bool = False,
    ) -> TunnelHandle:
        # `colab ssh` would start a CPU VM for a session that is missing from its session file. This
        # writes the session to that file, with a token that lasts long enough to connect.
        await self._call_api(
            f"connect to Colab session {session_name}", self._api_command("refresh", session_name)
        )
        requested_port, local_port = local_port, await _usable_local_port(local_port)
        if local_port != requested_port:
            logger.warning(
                "Local port %d is in use; the tunnel uses %d instead.", requested_port, local_port
            )
        key_path = self._settings.expanded_ssh_identity
        proxy_parts = self._base_cmd() + ["ssh", "--proxy-mode", "-s", session_name]
        if key_path.exists():
            proxy_parts.extend(["-i", str(key_path)])
        if force:
            proxy_parts.append("--force")

        proxy_cmd = " ".join(shlex.quote(p) for p in proxy_parts)

        ssh_cmd = [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        ]
        if key_path.exists():
            ssh_cmd.extend(["-i", str(key_path), "-o", "IdentitiesOnly=yes"])
        ssh_cmd.append("root@colab-runtime")

        logger.info(
            "Opening SSH tunnel 127.0.0.1:%d -> %s:127.0.0.1:%d",
            local_port,
            session_name,
            remote_port,
        )
        proc = await asyncio.create_subprocess_exec(
            *_shielded_cmd(ssh_cmd),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        base_url = f"http://127.0.0.1:{local_port}"
        handle = TunnelHandle(
            local_port=local_port,
            remote_port=remote_port,
            base_url=base_url,
            process=proc,
        )

        timeout = TUNNEL_READY_TIMEOUT_SECONDS
        deadline = time.monotonic() + timeout
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                while proc.returncode is None and time.monotonic() < deadline:
                    try:
                        resp = await client.get(f"{base_url}/health")
                        if resp.status_code == 200:
                            return handle
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.5)
            if proc.returncode is not None:
                problem = f"SSH tunnel exited prematurely (code={proc.returncode})"
            else:
                problem = (
                    f"SSH tunnel did not become ready on {base_url}/health within {timeout:g}s"
                )
                await handle.close()
            raise ColabDriverError(f"{problem}: {await _error_output(proc)}")
        except BaseException:
            await _kill_and_reap(proc)
            raise

    async def stop_session(
        self,
        session_name: str,
        tunnel: TunnelHandle | None = None,
    ) -> None:
        gone = False
        try:
            if tunnel is not None:
                try:
                    await tunnel.close()
                except Exception as exc:
                    logger.warning("Failed to close the SSH tunnel of %s: %s", session_name, exc)
            await self._delete_runtime(session_name)
            gone = True
        except ColabDriverError as exc:
            logger.warning("%s", exc)
        finally:
            if gone:
                await self._records.discard(session_name)
            else:
                await self._records.release(session_name)  # still running, as far as we know

    async def stop_recorded_sessions(self) -> bool:
        """Stop all sessions of this computer, even those of other colab-serve processes.

        Returns False if some of them may still be running.
        """
        names = [runtime["name"] for runtime in await self.list_runtimes()]
        complete = True
        for name in sorted(await self._records.existing(names)):
            try:
                await self._delete_runtime(name)
            except ColabDriverError as exc:
                logger.warning("%s", exc)
                complete = False
            else:
                await self._records.discard(name)
        return complete
