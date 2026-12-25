"""Self-contained remote bootstrap script generator for Colab GPU VMs."""

from __future__ import annotations

import re
from typing import Any


def adapt_params_for_vram(
    vram_mib: int,
    requested_parallel: int,
    requested_ctx: int,
    requested_offload_engram: bool,
) -> tuple[int, int, bool]:
    """Adapt llama-server parallel slots, total context, and Engram offload to real VRAM.

    Colab's `--gpu A100 --high-mem` can allocate either a 40 GB or 80 GB card,
    and fallback tiers can have less VRAM than requested.
    """
    vram_gb = vram_mib / 1024.0

    if vram_gb >= 70.0:
        # 80GB A100 / H100 / 96GB G4: full model weights fit comfortably in VRAM
        return requested_parallel, requested_ctx, False

    if vram_gb >= 35.0:
        # 40GB A100: offload Engram table (if enabled) to host RAM, keep ample KV cache
        parallel = min(requested_parallel, 6)
        ctx = min(requested_ctx, 393216)
        return parallel, ctx, requested_offload_engram

    if vram_gb >= 18.0:
        # ~22-24GB L4: cap slots/ctx to prevent OOM
        parallel = min(requested_parallel, 4)
        ctx = min(requested_ctx, 262144)
        return parallel, ctx, requested_offload_engram

    # ~15-16GB T4: tight VRAM cap
    parallel = min(requested_parallel, 2)
    ctx = min(requested_ctx, 131072)
    return parallel, ctx, requested_offload_engram


def select_cuda_asset_url(assets: list[dict[str, Any]], cuda_major: int | None) -> tuple[str, str]:
    """Select the best Ubuntu x64 CUDA llama-server tarball from a GitHub release's assets list."""
    candidates: list[tuple[int, str, str]] = []
    for asset in assets:
        name = str(asset.get("name", ""))
        url = str(asset.get("browser_download_url", ""))
        if not name or not url:
            continue
        low = name.lower()
        if not low.startswith("llama-") or low.startswith("cudart-"):
            continue
        if "ubuntu" not in low or "cuda" not in low or "x64" not in low:
            continue
        if not (low.endswith(".tar.gz") or low.endswith(".tgz")):
            continue

        match = re.search(r"cuda[-_]?(\d+)", low)
        asset_major = int(match.group(1)) if match else 0
        score = 1000 if (cuda_major is not None and asset_major == cuda_major) else asset_major
        candidates.append((score, name, url))

    if not candidates:
        raise RuntimeError(
            "No matching Ubuntu x64 CUDA tarball found in ggml-org/llama.cpp release assets."
        )
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, best_name, best_url = candidates[0]
    return best_name, best_url


def select_matching_cudart_asset_url(
    assets: list[dict[str, Any]],
    main_asset_name: str,
) -> tuple[str, str] | None:
    """Find the paired `cudart-llama-...` tarball matching `main_asset_name`, if present."""
    expected = f"cudart-{main_asset_name}".lower()
    for asset in assets:
        name = str(asset.get("name", ""))
        url = str(asset.get("browser_download_url", ""))
        if name.lower() == expected and url:
            return name, url
    return None


def select_gguf_files(repo_files: list[str], quant: str) -> list[str]:
    """Select all GGUF files/shards of the model that match the quant tag (e.g. UD-IQ4_XS)."""
    quant_upper = quant.upper()
    matched: list[str] = []
    for path in repo_files:
        if not path.lower().endswith(".gguf"):
            continue
        parts = path.upper().split("/")
        filename = parts[-1]
        # Draft models and image encoders, which some repos offer with the same quant tag
        if filename.startswith(("DFLASH-", "MTP-", "MMPROJ-")):
            continue
        in_quant_dir = any(p == quant_upper for p in parts[:-1])
        token_match = bool(
            re.search(rf"(?:^|[-_.]){re.escape(quant_upper)}(?:$|[-_.])", filename)
        )
        if in_quant_dir or token_match:
            matched.append(path)
    return sorted(matched)


def pick_entrypoint_gguf(local_files: list[str]) -> str:
    """Pick the primary GGUF file (shard 00001 for split GGUFs, or the single file)."""
    ggufs = sorted(f for f in local_files if f.lower().endswith(".gguf"))
    if not ggufs:
        raise RuntimeError("No .gguf files found after download.")
    for path in ggufs:
        if re.search(r"-00001-of-\d+\.gguf$", path, re.IGNORECASE):
            return path
    return ggufs[0]


def build_llama_server_cmd(
    binary_path: str,
    model_path: str,
    help_text: str,
    *,
    alias: str,
    port: int,
    ctx_size: int,
    parallel: int,
    kv_cache_type: str,
    offload_engram_cpu: bool,
    default_reasoning_effort: str | None,
    engram_offload_tensor: str | None = "per_layer_token_embd=CPU",
) -> list[str]:
    """Build a llama-server argv list guarded by actual flags present in `--help`."""
    cmd = [
        binary_path,
        "--model",
        model_path,
        "--alias",
        alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        str(parallel),
        "-ngl",
        "99",
    ]

    if "--jinja" in help_text:
        cmd.append("--jinja")

    if "--flash-attn" in help_text:
        if (
            "--flash-attn [on|off|auto]" in help_text
            or "--flash-attn <" in help_text
            or "-fa, --flash-attn [" in help_text
        ):
            cmd.extend(["--flash-attn", "on"])
        else:
            cmd.append("--flash-attn")
    elif "-fa" in help_text:
        cmd.extend(["-fa", "on"])

    if "--cache-type-k" in help_text:
        cmd.extend(["--cache-type-k", kv_cache_type])
    if "--cache-type-v" in help_text:
        cmd.extend(["--cache-type-v", kv_cache_type])

    if "--cache-reuse" in help_text:
        cmd.extend(["--cache-reuse", "256"])

    if "--load-mode" in help_text:
        cmd.extend(["--load-mode", "mmap"])
    if "--lazy-mode" in help_text:
        cmd.extend(["--lazy-mode", "on"])

    if (
        offload_engram_cpu
        and engram_offload_tensor
        and ("-ot," in help_text or "--override-tensor" in help_text or " -ot " in help_text)
    ):
        cmd.extend(["-ot", engram_offload_tensor])

    if default_reasoning_effort and "--reasoning-effort" in help_text:
        cmd.extend(["--reasoning-effort", default_reasoning_effort])

    return cmd


_REMOTE_BOOTSTRAP_TEMPLATE = r'''#!/usr/bin/env python3
"""Remote Colab VM bootstrapper for colab-serve via llama-server."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HF_REPO = os.environ.get("HF_REPO", "unsloth/Qwen4-35B-A3B-GGUF")
QUANT = os.environ.get("QUANT", "UD-IQ4_XS")
ALIAS = os.environ.get("MODEL_ALIAS", "Qwen4-35B-A3B")
REMOTE_PORT = int(os.environ.get("REMOTE_PORT", "18080"))
REQ_PARALLEL = int(os.environ.get("PARALLEL_SLOTS", "2"))
REQ_CTX = int(os.environ.get("TOTAL_CTX", "131072"))
ENABLE_ENGRAM_OFFLOAD = os.environ.get("ENABLE_ENGRAM_OFFLOAD", "1") == "1"
ENGRAM_OFFLOAD_TENSOR = os.environ.get("ENGRAM_OFFLOAD_TENSOR") or ""
REQ_OFFLOAD_ENGRAM = (
    (os.environ.get("OFFLOAD_ENGRAM_CPU", "1") == "1")
    and ENABLE_ENGRAM_OFFLOAD
    and bool(ENGRAM_OFFLOAD_TENSOR)
)
KV_CACHE_TYPE = os.environ.get("KV_CACHE_TYPE", "q8_0")
DEFAULT_EFFORT = os.environ.get("DEFAULT_REASONING_EFFORT") or None
HF_TOKEN = os.environ.get("HF_TOKEN") or None
LLAMA_CPP_VERSION = os.environ.get("LLAMA_CPP_VERSION") or None  # None: the newest release
OTHER_VERSION = "Set COLAB_SERVE_LLAMA_CPP_VERSION to use another llama.cpp release."
installed_version = None  # set by ensure_llama_server

LLAMA_DIR = Path("/content/llama-bin")
MODEL_DIR = Path("/content/models") / QUANT
LOG_PATH = Path("/content/llama-server.log")


def log(msg: str) -> None:
    print(f"[colab-serve] {msg}", flush=True)


def detect_hardware() -> dict:
    gpu_name = "unknown"
    vram_mib = 0
    cuda_major = None

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        gpu_name = parts[0]
        vram_mib = int(float(parts[1]))
    except Exception as exc:
        log(f"nvidia-smi query failed: {exc}")

    try:
        smi_full = subprocess.check_output(["nvidia-smi"], text=True, timeout=15)
        m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi_full)
        if m:
            cuda_major = int(m.group(1))
    except Exception:
        pass

    ram_mib = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_mib = int(line.split()[1]) // 1024
                break
    except Exception:
        pass

    return {
        "gpu_name": gpu_name,
        "vram_mib": vram_mib,
        "ram_mib": ram_mib,
        "cuda_major": cuda_major,
    }


def adapt_params_for_vram(vram_mib: int, requested_parallel: int, requested_ctx: int, requested_offload_engram: bool):
    vram_gb = vram_mib / 1024.0
    if vram_gb >= 70.0:
        return requested_parallel, requested_ctx, False
    if vram_gb >= 35.0:
        return min(requested_parallel, 6), min(requested_ctx, 393216), requested_offload_engram
    if vram_gb >= 18.0:
        return min(requested_parallel, 4), min(requested_ctx, 262144), requested_offload_engram
    return min(requested_parallel, 2), min(requested_ctx, 131072), requested_offload_engram


def select_cuda_asset_url(assets: list, cuda_major):
    candidates = []
    for asset in assets:
        name = str(asset.get("name", ""))
        url = str(asset.get("browser_download_url", ""))
        if not name or not url:
            continue
        low = name.lower()
        if not low.startswith("llama-") or low.startswith("cudart-"):
            continue
        if "ubuntu" not in low or "cuda" not in low or "x64" not in low:
            continue
        if not (low.endswith(".tar.gz") or low.endswith(".tgz")):
            continue
        m = re.search(r"cuda[-_]?(\d+)", low)
        asset_major = int(m.group(1)) if m else 0
        score = 1000 if (cuda_major is not None and asset_major == cuda_major) else asset_major
        candidates.append((score, name, url))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][1], candidates[0][2]


def select_matching_cudart_asset_url(assets: list, main_asset_name: str):
    expected = f"cudart-{main_asset_name}".lower()
    for asset in assets:
        name = str(asset.get("name", ""))
        url = str(asset.get("browser_download_url", ""))
        if name.lower() == expected and url:
            return name, url
    return None


def find_llama_server(root: Path):
    for p in root.rglob("llama-server"):
        if p.is_file():
            p.chmod(0o755)
            return p
    return None


def fetch_releases() -> list:
    """Return the newest releases, or only the one that the user has chosen."""
    query = f"/tags/{LLAMA_CPP_VERSION}" if LLAMA_CPP_VERSION else "?per_page=10"
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases" + query,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "colab-serve"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            found = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        if LLAMA_CPP_VERSION and getattr(exc, "code", None) == 404:
            raise RuntimeError(
                f"llama.cpp {LLAMA_CPP_VERSION} does not exist: {exc}. {OTHER_VERSION}"
            ) from exc
        # Another version would not help: the names of its files come from the same API.
        raise RuntimeError(
            "Could not get the llama.cpp releases from api.github.com: "
            f"{str(exc) or repr(exc)}. Try again later."
        ) from exc
    return [found] if LLAMA_CPP_VERSION else found


def select_files(release: dict, cuda_major):
    """Return the two files to install as (name, url, digest), and what is missing, if anything."""
    # GitHub lists a file before its upload has finished.
    assets = [a for a in release.get("assets", []) if a.get("state", "uploaded") == "uploaded"]
    main_file = select_cuda_asset_url(assets, cuda_major)
    if main_file is None:
        return [], f"it has no llama-{release['tag_name']}-bin-ubuntu-cuda-*-x64.tar.gz"
    # Without the CUDA libraries, the model could silently run on the CPU.
    cudart = select_matching_cudart_asset_url(assets, main_file[0])
    if cudart is None:
        return [], f"it has no cudart-{main_file[0]}"
    digests = {a.get("name"): a.get("digest") for a in assets}
    return [(name, url, digests[name]) for name, url in (main_file, cudart)], None


def download_file(name: str, url: str, digest) -> None:
    """Download a file into LLAMA_DIR and compare it with its digest from the GitHub API."""
    log(f"Downloading {name} ...")
    sha256 = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as resp, open(LLAMA_DIR / name, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)
            out.write(chunk)
    if not (digest or "").startswith("sha256:"):
        log(f"GitHub gives no SHA-256 for {name}, so the download is not checked.")
    elif digest != "sha256:" + sha256.hexdigest():
        raise RuntimeError("the download is damaged, its SHA-256 is not the one that GitHub gives")


def extract_file(name: str) -> None:
    log(f"Extracting {name} ...")
    with tarfile.open(LLAMA_DIR / name, "r:gz") as tf:
        tf.extractall(LLAMA_DIR)
    (LLAMA_DIR / name).unlink()


def ensure_llama_server(cuda_major) -> Path:
    global installed_version
    if LLAMA_DIR.exists():  # the version of what is in there is unknown
        shutil.rmtree(LLAMA_DIR)
    LLAMA_DIR.mkdir(parents=True)

    skipped = []
    for release in fetch_releases():
        version = release["tag_name"]
        files, missing = select_files(release, cuda_major)
        if missing is None:
            break
        skipped.append(f"llama.cpp {version} cannot be installed: {missing}")
        log(skipped[-1])
    else:
        raise RuntimeError(f"{'; '.join(skipped) or 'GitHub lists no llama.cpp release'}. {OTHER_VERSION}")

    log(f"Installing llama.cpp {version}")
    try:
        for name, url, digest in files:
            download_file(name, url, digest)
        for name, _, _ in files:
            extract_file(name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not install llama.cpp {version}: {name}: {str(exc) or repr(exc)}. {OTHER_VERSION}"
        ) from exc

    server_bin = find_llama_server(LLAMA_DIR)
    if server_bin is None:
        raise RuntimeError(
            f"Could not install llama.cpp {version}: {files[0][0]} contains no llama-server. "
            + OTHER_VERSION
        )
    installed_version = version
    return server_bin


def ensure_hf_packages() -> None:
    try:
        import huggingface_hub  # noqa: F401
        return
    except ImportError:
        pass

    log("Installing huggingface_hub...")
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--system", "-q", "huggingface_hub"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"]
    subprocess.run(cmd, check=True)


def select_gguf_files(repo_files: list, quant: str) -> list:
    quant_upper = quant.upper()
    matched = []
    for path in repo_files:
        if not path.lower().endswith(".gguf"):
            continue
        parts = path.upper().split("/")
        filename = parts[-1]
        # Draft models and image encoders, which some repos offer with the same quant tag
        if filename.startswith(("DFLASH-", "MTP-", "MMPROJ-")):
            continue
        in_quant_dir = any(p == quant_upper for p in parts[:-1])
        token_match = bool(re.search(rf"(?:^|[-_.]){re.escape(quant_upper)}(?:$|[-_.])", filename))
        if in_quant_dir or token_match:
            matched.append(path)
    return sorted(matched)


def pick_entrypoint_gguf(local_files: list) -> str:
    ggufs = sorted(f for f in local_files if f.lower().endswith(".gguf"))
    if not ggufs:
        raise RuntimeError("No .gguf files found after download.")
    for path in ggufs:
        if re.search(r"-00001-of-\d+\.gguf$", path, re.IGNORECASE):
            return path
    return ggufs[0]


def download_model() -> tuple[str, float]:
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    ensure_hf_packages()
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.time()
    api = HfApi(token=HF_TOKEN)
    repo_files = api.list_repo_files(HF_REPO)
    selected = select_gguf_files(repo_files, QUANT)
    if not selected:
        raise RuntimeError(f"No GGUF files matching quant '{QUANT}' found in {HF_REPO}")

    log(f"Downloading {len(selected)} GGUF file(s) for {QUANT} from {HF_REPO}...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=HF_REPO,
        allow_patterns=selected,
        local_dir=str(MODEL_DIR),
        token=HF_TOKEN,
    )
    local_files = [str(MODEL_DIR / rel) for rel in selected]
    entry = pick_entrypoint_gguf(local_files)
    elapsed = round(time.time() - t0, 2)
    log(f"Model download complete in {elapsed}s: {entry}")
    return entry, elapsed


def build_llama_server_cmd(
    binary_path: str,
    model_path: str,
    help_text: str,
    *,
    alias: str,
    port: int,
    ctx_size: int,
    parallel: int,
    kv_cache_type: str,
    offload_engram_cpu: bool,
    default_reasoning_effort,
) -> list:
    cmd = [
        binary_path,
        "--model",
        model_path,
        "--alias",
        alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        str(parallel),
        "-ngl",
        "99",
    ]
    if "--jinja" in help_text:
        cmd.append("--jinja")
    if "--flash-attn" in help_text:
        if "--flash-attn [on|off|auto]" in help_text or "--flash-attn <" in help_text or "-fa, --flash-attn [" in help_text:
            cmd.extend(["--flash-attn", "on"])
        else:
            cmd.append("--flash-attn")
    elif "-fa" in help_text:
        cmd.extend(["-fa", "on"])
    if "--cache-type-k" in help_text:
        cmd.extend(["--cache-type-k", kv_cache_type])
    if "--cache-type-v" in help_text:
        cmd.extend(["--cache-type-v", kv_cache_type])
    if "--cache-reuse" in help_text:
        cmd.extend(["--cache-reuse", "256"])
    if "--load-mode" in help_text:
        cmd.extend(["--load-mode", "mmap"])
    if "--lazy-mode" in help_text:
        cmd.extend(["--lazy-mode", "on"])
    if offload_engram_cpu and ENGRAM_OFFLOAD_TENSOR and ("-ot," in help_text or "--override-tensor" in help_text or " -ot " in help_text):
        cmd.extend(["-ot", ENGRAM_OFFLOAD_TENSOR])
    if default_reasoning_effort and "--reasoning-effort" in help_text:
        cmd.extend(["--reasoning-effort", default_reasoning_effort])
    return cmd


def stop_existing_server() -> None:
    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    time.sleep(0.5)


def wait_for_health(proc: subprocess.Popen, port: int, timeout_s: int | None = None) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    deadline = (t0 + timeout_s) if (timeout_s is not None and timeout_s > 0) else None
    while deadline is None or time.time() < deadline:
        if proc.poll() is not None:
            tail = LOG_PATH.read_text(errors="replace")[-3000:] if LOG_PATH.exists() else ""
            raise RuntimeError(f"llama-server exited early (code={proc.returncode}). Log tail:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(1.5)
    tail = LOG_PATH.read_text(errors="replace")[-3000:] if LOG_PATH.exists() else ""
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s. Log tail:\n{tail}")


def main() -> None:
    os.environ["PATH"] = (
        "/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:"
        + os.environ.get("PATH", "")
    )
    # The driver recognizes these three "Phase:" lines.
    log("Phase: installing_llama_cpp")
    hw = detect_hardware()
    log(f"Detected hardware: {hw}")
    parallel, ctx_size, offload_engram = adapt_params_for_vram(
        hw["vram_mib"], REQ_PARALLEL, REQ_CTX, REQ_OFFLOAD_ENGRAM
    )
    server_bin = ensure_llama_server(hw["cuda_major"])
    log("Phase: downloading_model")
    model_path, download_sec = download_model()
    log("Phase: loading_model")

    env = os.environ.copy()
    lib_dirs = {str(server_bin.parent)}
    for so_file in LLAMA_DIR.rglob("*.so*"):
        if so_file.is_file() or so_file.is_symlink():
            lib_dirs.add(str(so_file.parent))
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs)) + ":" + env.get("LD_LIBRARY_PATH", "")

    help_proc = subprocess.run(
        [str(server_bin), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")

    cmd = build_llama_server_cmd(
        str(server_bin),
        model_path,
        help_text,
        alias=ALIAS,
        port=REMOTE_PORT,
        ctx_size=ctx_size,
        parallel=parallel,
        kv_cache_type=KV_CACHE_TYPE,
        offload_engram_cpu=offload_engram,
        default_reasoning_effort=DEFAULT_EFFORT,
    )
    log("Launching llama-server: " + " ".join(cmd))
    stop_existing_server()

    log_file = open(LOG_PATH, "wb")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    )
    try:
        load_sec = wait_for_health(proc, REMOTE_PORT, timeout_s=None)
    except Exception as exc:
        # At the end, because colab-serve passes on only the last part of the output.
        raise RuntimeError(f"{exc}\nThis was llama.cpp {installed_version}. {OTHER_VERSION}") from None

    summary = {
        "gpu_name": hw["gpu_name"],
        "vram_mib": hw["vram_mib"],
        "ram_mib": hw["ram_mib"],
        "cuda_major": hw["cuda_major"],
        "quant": QUANT,
        "parallel_slots": parallel,
        "total_ctx": ctx_size,
        "offload_engram_cpu": offload_engram,
        "download_sec": download_sec,
        "load_sec": load_sec,
        "pid": proc.pid,
        "llama_cpp_version": installed_version,
    }
    print("BOOTSTRAP_OK:" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
'''


def render_bootstrap_script() -> str:
    """Return the self-contained Python 3 bootstrap script for Colab VMs."""
    return _REMOTE_BOOTSTRAP_TEMPLATE
