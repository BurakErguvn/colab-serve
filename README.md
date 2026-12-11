# colab-serve

[![CI](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

> **[Türkçe Dokümantasyon için tıklayın (README_TR.md)](README_TR.md)**

**Scale-to-zero OpenAI-compatible LLM server on Google Colab GPUs** — with automatic `L4 / A100 / G4` scaling, native OpenSSH tunneling (no VPS/FRP/Caddy), and first-class reasoning controls for **OpenCode**, **Pi**, and multi-agent orchestrators.

Works with **any Hugging Face GGUF model** via `llama.cpp`, with **`Qwen4-35B-A3B`** configured out of the box as the flagship preset.

---

## Architecture

```mermaid
flowchart LR
    H["OpenCode / Pi / Agents"] -->|"OpenAI API\n(model + reasoning_effort)"| P["colab-serve\nLocal Proxy (127.0.0.1:8000)"]
    P --> S["Internal Auto-Scaler\n(Coalesce · Tiering · Promote · 10m Idle Reaper)"]
    S -->|"colab new / exec / stop\nssh --proxy-mode tunnel"| VM["Google Colab GPU VM\n(L4 · A100 · G4)"]
    HF["Hugging Face Hub\n(GGUF via hf_transfer)"] -->|"~1-2 min fresh pull\nto local NVMe"| VM
    VM -->|"127.0.0.1:8080\nllama-server"| P
```

Your coding harness never needs to know whether `L4`, `A100`, or `G4` is running underneath. It talks to a single standard OpenAI endpoint (`http://127.0.0.1:8000/v1`), chooses its **reasoning effort** and **context size**, and `colab-serve` transparently handles GPU allocation, scaling, tunneling, and idle teardown.

---

## Key Features

- **Scale-to-Zero with Idle Reaper:** Provisions a Colab GPU VM on the first request and automatically calls `colab stop` after **10 minutes** (`600s`, configurable) of zero active requests. Logs real compute-unit (`colab usage`) consumption per session.
- **Internal Dynamic GPU Auto-Scaler:**
  - **Cold-start burst coalescing (`2.5s`):** Collects simultaneous requests from a multi-agent orchestrator before provisioning so an 8-agent burst goes straight to `G4`/`A100` instead of wasting time on `L4`.
  - **Automatic tier selection:**
    | Concurrent Agents | Context Need | Target Colab GPU | Default Qwen4 Quant | Slots / Total Context |
    | :---: | :---: | :---: | :---: | :---: |
    | `1 – 2` | `<= 64K` | **L4 (24 GB)** | `UD-IQ4_XS` | `2 slots / 128K` (Engram in host RAM) |
    | `3 – 5` | `64K – 128K` | **A100 (40/80 GB)** | `UD-Q4_K_M` | `6 slots / 384K` (auto-adapts to 40GB vs 80GB) |
    | `6+` | `> 128K` | **G4 (96 GB RTX PRO 6000)** | `UD-Q4_K_M` | `8 slots / 512K` (Engram in VRAM) |
  - **Automatic quota fallback:** `G4 → A100 → L4` with cooldown when a GPU tier is unavailable on your subscription.
  - **Warm-session auto-promotion (Drain & Promote):** If an `L4` session is warm and a burst or oversized prompt arrives, `colab-serve` queues the burst, drains in-flight requests, stops `L4`, and promotes to `A100`/`G4`.
- **Zero VPS / FRP / Caddy:** Uses official `google-colab-cli`'s `colab ssh --proxy-mode` as an OpenSSH `ProxyCommand` to forward remote `127.0.0.1:8080` directly to local `127.0.0.1:18080`.
- **Fast Cold Start via Hugging Face + Prebuilt CUDA `llama-server`:** Pulls the matching Ubuntu CUDA release tarball from `ggml-org/llama.cpp` and downloads GGUF shards straight to Colab's local NVMe SSD using `hf_transfer` (~1.5–3 min total cold start, avoiding slow Google Drive FUSE random I/O).
- **First-Class Reasoning Controls (`Qwen4-35B-A3B`):** Supports `reasoning_effort` (`off`/`none`, `low`, `high`, `xhigh`), `preserve_thinking`, convenience model aliases (`qwen4-35b-a3b:low`, `:high`, `:xhigh`, `:off`), and automatic Qwen4 sampling defaults when not overridden by the client.
- **Any Hugging Face GGUF Model:** Swap to Llama, DeepSeek, Gemma, Mistral, or Qwen3/4 via CLI flags or `.env`.

---

## Prerequisites

- **Linux or macOS** with `ssh` and an SSH key (e.g. `~/.ssh/id_ed25519` — generate one with `ssh-keygen -t ed25519` if missing).
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).
- Official **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** installed (`uv tool install google-colab-cli`) and a Google Colab plan with GPU compute units (e.g. Colab Pro / Google AI Pro / Ultra).

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/BurakErguvn/colab-serve.git
cd colab-serve
uv sync
```

### 2. One-Time Colab CLI Login

Authenticate `colab` once interactively in your terminal (token is cached securely in your OS keyring):

```bash
colab whoami
```

### 3. Verify Your Environment

```bash
uv run colab-serve check
```

### 4. Start the Local OpenAI Proxy

**Default flagship preset (`Qwen4-35B-A3B`):**

```bash
uv run colab-serve serve
```

**Run any other Hugging Face GGUF model:**

```bash
uv run colab-serve serve \
  --hf-repo bartowski/Llama-3.3-70B-Instruct-GGUF \
  --model-id llama-3.3-70b \
  --quant Q4_K_M \
  --no-reasoning \
  --no-engram-offload
```

The OpenAI-compatible API is now listening on `http://127.0.0.1:8000/v1`.

---

## Harness Configuration

- **OpenCode:** Copy [`examples/opencode.json`](examples/opencode.json) into your OpenCode config.
- **Pi:** Copy [`examples/pi-models.json`](examples/pi-models.json) into your Pi models config.
- **Any OpenAI SDK / curl:**

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Write a Python quicksort."}]
  }'
```

---

## Monitoring & Management

```bash
# Show active GPU tier, detected VRAM, idle countdown, and CU usage history
uv run colab-serve status

# Immediately stop the active Colab GPU runtime
uv run colab-serve stop

# Emergency cleanup of all active Colab sessions
uv run colab-serve stop --force-colab
```

### Admin HTTP Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Lightweight proxy & runtime state |
| `/admin/status` | `GET` | Active GPU, VRAM, slots, cold-start timings, and CU delta history |
| `/admin/prewarm` | `POST` | Optional pre-warm hint (`{"agents": 8, "context": 65536}`) |
| `/admin/shutdown` | `POST` | Immediately tear down the active Colab VM |

---

## Configuration

Copy `.env.example` to `.env` or set `COLAB_SERVE_*` environment variables. See [`.env.example`](.env.example) for all options.

---

## Development & Tests

All tests run locally with fake/mock backends (zero Colab credits consumed):

```bash
uv sync --extra dev
uv run pytest -v
```

---

## Notes & Disclaimer

- Google Colab compute-unit burn rates are dynamic and subject to change without notice; `colab-serve` records `colab usage` before and after each session so you can track actual consumption.
- Always use this tool in accordance with [Google Colab's Terms of Service](https://research.google.com/colaboratory/tos_v6.html). Colab is best suited for interactive development, experimentation, and burst agent workloads rather than 24/7 production API hosting.

## License

Licensed under the [Apache License 2.0](LICENSE).
