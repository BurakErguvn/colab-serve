"""Async wrapper around google-colab-cli and OpenSSH local port-forwarding."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import re
import shlex
import shutil
import signal
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx

from colab_serve.config import GPUTierConfig, Settings
from colab_serve.remote_bootstrap import render_bootstrap_script

logger = logging.getLogger(__name__)

# Service managers and Ctrl+C also signal our child processes. Ignored signals survive exec, so
# the child outlives them and keeps its PID. `preexec_fn` has no such effect under uvloop.
_IGNORE_STOP_SIGNALS = ("/bin/sh", "-c", 'trap "" TERM INT; exec "$@"', "sh")


def _shielded_cmd(cmd: list[str]) -> list[str]:
    """Wrap `cmd` so that SIGTERM and SIGINT do not interrupt it."""
    if shutil.which(cmd[0]) is None:
        # Without the wrapper the spawn itself fails like this; keep it that way.
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), cmd[0])
    return [*_IGNORE_STOP_SIGNALS, *cmd]


def _kill(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    _kill(proc)
    await proc.wait()


class ColabDriverError(RuntimeError):
    """Base error for Colab CLI / tunnel operations."""


class AuthRequiredError(ColabDriverError):
    """Raised when colab-cli is not authenticated yet."""


class QuotaUnavailableError(ColabDriverError):
    """Raised when the requested GPU tier cannot be allocated due to quota/entitlement."""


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
                _kill(self.process)
                raise


@runtime_checkable
class RuntimeBackend(Protocol):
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
    async def list_sessions(self) -> list[str]: ...


def _is_auth_prompt(text: str) -> bool:
    low = text.lower()
    return (
        "to authorize colab-cli" in low
        or "enter the authorization code" in low
        or "visit this url in any browser" in low
    )


def _is_quota_or_unavailable(text: str) -> bool:
    low = text.lower()
    markers = (
        "400",
        "503",
        "quota",
        "entitlement",
        "unavailable",
        "cannot assign",
        "no backend",
        "capacity",
        "limit",
        "not eligible",
        "too many active sessions",
        "busy",
    )
    return any(m in low for m in markers)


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


class ColabCLIBackend:
    """Concrete RuntimeBackend powered by google-colab-cli and OpenSSH."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _base_cmd(self) -> list[str]:
        cmd = [self._settings.colab_binary, "--auth", self._settings.colab_auth]
        if self._settings.colab_config_path:
            cmd.extend(["--config", self._settings.colab_config_path])
        return cmd

    async def _run_colab(
        self,
        args: list[str],
        *,
        timeout: float | None = 60.0,
        ignore_stop_signals: bool = False,
    ) -> tuple[int, str, str]:
        cmd = self._base_cmd() + args
        logger.debug("Running command: %s", " ".join(cmd))
        proc = await asyncio.create_subprocess_exec(
            *(_shielded_cmd(cmd) if ignore_stop_signals else cmd),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            if timeout is not None and timeout > 0:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            else:
                stdout_b, stderr_b = await proc.communicate()
        except asyncio.TimeoutError:
            await _kill_and_reap(proc)
            raise ColabDriverError(f"Command timed out after {timeout}s: {' '.join(cmd)}")
        except BaseException:
            await _kill_and_reap(proc)
            raise

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        combined = f"{stdout}\n{stderr}"
        if _is_auth_prompt(combined):
            raise AuthRequiredError(
                "colab-cli is not authenticated. Run `colab whoami` once interactively in your terminal."
            )
        return proc.returncode or 0, stdout, stderr

    async def _run_colab_streaming(
        self,
        args: list[str],
        *,
        timeout: float | None = None,
    ) -> tuple[int, str]:
        """Run a colab CLI command while streaming stdout/stderr lines live to logger."""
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
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                lines.append(text)
                if text:
                    logger.info("[remote] %s", text)
                if _is_auth_prompt(text):
                    raise AuthRequiredError(
                        "colab-cli is not authenticated. Run `colab whoami` once interactively in your terminal."
                    )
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

    async def list_sessions(self) -> list[str]:
        code, stdout, stderr = await self._run_colab(["sessions"], timeout=20.0)
        if code != 0:
            raise ColabDriverError(f"colab sessions failed: {(stderr or stdout).strip()}")
        names: list[str] = []
        for line in stdout.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("─", "╭", "╰", "│", "Session", "No active")):
                continue
            token = stripped.split()[0]
            if token and not token.startswith("["):
                names.append(token)
        return names

    async def create_session(self, session_name: str, gpu: str, high_mem: bool) -> None:
        args = ["new", "-s", session_name, "--gpu", gpu]
        if high_mem:
            args.append("--high-mem")
        try:
            code, stdout, stderr = await self._run_colab(
                args,
                timeout=self._settings.allocation_timeout_seconds,
                ignore_stop_signals=True,
            )
        except ColabDriverError as exc:
            if "timed out" in str(exc).lower():
                # Best-effort cleanup in case the backend finished assigning right after our timeout
                await self.stop_session(session_name)
                raise QuotaUnavailableError(
                    f"Timed out allocating GPU {gpu} (high_mem={high_mem}): {exc}"
                ) from exc
            raise
        if code != 0:
            detail = (stderr or stdout).strip()
            if _is_quota_or_unavailable(detail):
                raise QuotaUnavailableError(
                    f"Colab could not allocate GPU {gpu} (high_mem={high_mem}): {detail}"
                )
            raise ColabDriverError(f"colab new failed for GPU {gpu}: {detail}")

    async def bootstrap_server(
        self,
        session_name: str,
        tier: GPUTierConfig,
    ) -> BootstrapResult:
        script_text = render_bootstrap_script()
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
        engram_tensor = (
            self._settings.model_profile.engram_offload_tensor or ""
            if self._settings.enable_engram_offload
            else ""
        )
        env_vars = [
            f"HF_REPO={self._settings.hf_repo}",
            f"QUANT={quant}",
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
                return BootstrapResult(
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
                )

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

        deadline = time.monotonic() + 30.0
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.monotonic() < deadline:
                    if proc.returncode is not None:
                        stderr_b = await proc.stderr.read() if proc.stderr else b""
                        raise ColabDriverError(
                            f"SSH tunnel exited prematurely (code={proc.returncode}): "
                            f"{stderr_b.decode('utf-8', errors='replace').strip()}"
                        )
                    try:
                        resp = await client.get(f"{base_url}/health")
                        if resp.status_code == 200:
                            return handle
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.5)
        except BaseException:
            await _kill_and_reap(proc)
            raise

        await handle.close()
        raise ColabDriverError(f"SSH tunnel did not become ready on {base_url}/health within 30s.")

    async def stop_session(
        self,
        session_name: str,
        tunnel: TunnelHandle | None = None,
    ) -> None:
        if tunnel is not None:
            try:
                await tunnel.close()
            except Exception as exc:
                logger.warning("Failed to close the SSH tunnel of %s: %s", session_name, exc)
        try:
            code, stdout, stderr = await self._run_colab(
                ["stop", "-s", session_name], timeout=30.0, ignore_stop_signals=True
            )
            if code != 0:
                logger.warning(
                    "colab stop -s %s returned %d: %s",
                    session_name,
                    code,
                    (stderr or stdout).strip(),
                )
        except ColabDriverError as exc:
            logger.warning("colab stop -s %s failed: %s", session_name, exc)
