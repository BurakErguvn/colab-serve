# colab-serve

[![CI](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/BurakErguvn/colab-serve/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.15+](https://img.shields.io/badge/python-3.15+-blue.svg)](https://www.python.org/downloads/)

> **[Türkçe Dokümantasyon için tıklayın (README_TR.md)](README_TR.md)**

**Scale-to-zero OpenAI-compatible LLM server on Google Colab GPUs** — with automatic `T4 / L4 / A100 / G4` scaling, native OpenSSH tunneling (no VPS/FRP/Caddy), and first-class reasoning controls for **OpenCode**, **Pi**, and multi-agent orchestrators.

Works with **any Hugging Face GGUF model** via `llama.cpp`, with **`Qwen4-35B-A3B`** configured out of the box as the flagship preset.

---

## Architecture

```mermaid
flowchart LR
    H["OpenCode / Pi / Agents"] -->|"OpenAI API\n(model + reasoning_effort)"| P["colab-serve\nLocal Proxy (127.0.0.1:8000)"]
    P --> S["Internal Auto-Scaler\n(Coalesce · Tiering · Fallback · 10m Idle Reaper)"]
    S -->|"Colab API: create / delete\ncolab ssh: setup and tunnel"| VM["Google Colab GPU VM\n(T4 · L4 · A100 · G4)"]
    HF["Hugging Face Hub\n(GGUF via huggingface_hub)"] -->|"~1-2 min fresh pull\nto local NVMe"| VM
    VM -->|"127.0.0.1:18080\nllama-server"| P
```

Your coding harness never needs to know whether `T4`, `L4`, `A100`, or `G4` is running underneath. It talks to a single standard OpenAI endpoint (`http://127.0.0.1:8000/v1`), chooses its **reasoning effort**, sees the **context window**, and `colab-serve` transparently handles GPU selection, tunneling, and idle teardown.

More detailed diagrams: [docs/model](docs/model/README.md).

---

## Key Features

- **Scale-to-Zero with Idle Reaper:** Provisions a Colab GPU VM on the first request and automatically deletes it after **10 minutes** (`600s`, configurable) of zero active requests. Logs real compute-unit (`colab usage`) consumption per session.
- **Internal Dynamic GPU Auto-Scaler:**
  - **L4 first:** every model that runs on an L4 starts there, however many requests arrive. L4 is the GPU that Colab actually gave us in our tests; an A100 or G4 was never available. If there is no L4, the other GPUs that can run the model are tried. For the default model (`colab-serve plan` shows it for any model):
    | Order | Colab GPU | Quant | Slots / Context per Request |
    | :---: | :---: | :---: | :---: |
    | 1 | **L4 (24 GB)** | `UD-IQ4_XS` | `2 slots / 64K` |
    | 2 | **A100 (40/80 GB)** | `UD-Q4_K_M` | `6 slots / 64K` |
    | 3 | **G4 (96 GB RTX PRO 6000)** | `UD-Q4_K_M` | `8 slots / 64K` |
  - **More requests than slots wait their turn.** The running GPU answers them in order of arrival, and streaming clients get a keepalive comment while they wait. For more agents at the same time, `nemotron-cascade-3-30b` has 4 slots on L4.
  - **A running GPU is never stopped to look for a larger one.** Colab refused a second GPU in our tests, so the working one would have to stop before anyone knows whether the larger one is available. To move to a larger GPU, run `colab-serve stop` and then ask for it with [`/admin/prewarm`](#admin-http-endpoints).
  - **Context limit:** a request can use 64K tokens, prompt and answer together, with every preset. A longer prompt gets a `400` error with the type `exceed_context_size_error`, and the GPU keeps running.
  - **Cold-start burst coalescing (`2.5s`):** Requests that arrive together share one start, and the longest prompt among them decides how much context the GPU needs.
  - **Automatic fallback:** When Colab refuses a GPU, the next cheaper eligible tiers are tried, then the more expensive ones. Tiers with too little context for the longest waiting prompt come last. The refused tier is then skipped for a while.
- **Zero VPS / FRP / Caddy:** Uses official `google-colab-cli`'s `colab ssh --proxy-mode` as an OpenSSH `ProxyCommand` to forward remote `127.0.0.1:18080` directly to local `127.0.0.1:18080`.
- **Fast Cold Start via Hugging Face + Prebuilt CUDA `llama-server`:** Pulls the matching Ubuntu CUDA release tarball from `ggml-org/llama.cpp` and downloads GGUF shards straight to Colab's local NVMe SSD using `huggingface_hub` (about 2–4.5 min total cold start measured on L4, avoiding slow Google Drive FUSE random I/O). Every new GPU gets the newest llama.cpp release. If one causes trouble, choose an older one with `COLAB_SERVE_LLAMA_CPP_VERSION`.
- **First-Class Reasoning Controls (`Qwen4-35B-A3B`):** Supports `reasoning_effort` (`off`/`none`, `low`, `high`, `xhigh`), `preserve_thinking`, convenience model aliases (`qwen4-35b-a3b:low`, `:high`, `:xhigh`, `:off`), and automatic Qwen4 sampling defaults when not overridden by the client.
- **Benchmarks:** Speed, coding score and compute-unit cost of the models we have run live are in [docs/benchmarks.md](docs/benchmarks.md).
- **Any Hugging Face GGUF Model:** Swap to Llama, DeepSeek, Gemma, Mistral, or Qwen3/4 via CLI flags or `.env`.

---

## Prerequisites

- **Linux or macOS** with `ssh` and an SSH key (e.g. `~/.ssh/id_ed25519` — generate one with `ssh-keygen -t ed25519` if missing).
- [`uv`](https://docs.astral.sh/uv/) and **Python 3.15+** (`uv` downloads it automatically if it is missing).
- Official **[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)** installed (`uv tool install google-colab-cli==0.8.1`, the version colab-serve is tested with) and a Google Colab plan with GPU compute units (e.g. Colab Pro / Google AI Pro / Ultra).
- A **Google Cloud project** with the Colab API enabled. It is free and needs no billing account; step 3 of the Quick Start sets it up.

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

### 3. One-Time Google Cloud Project

colab-serve requests GPUs through the official [Colab API](https://developers.google.com/colab/api/reference/rest), which needs a Google Cloud project. Without it, colab-serve does not request a GPU.

1. [Create a project](https://console.cloud.google.com/projectcreate) with the Google account that you use for Colab. No billing account is needed.
2. With that project selected, open the [Colab API page](https://console.cloud.google.com/apis/library/colaboratory.googleapis.com) and click **Enable**.
3. Write the project **ID** (not its display name) into `.env` in the `colab-serve` folder:

```bash
COLAB_SERVE_GOOGLE_CLOUD_PROJECT=your-project-id
```

### 4. Verify Your Environment

```bash
uv run colab-serve check
```

This also asks the Colab API for your sessions. It does not start a GPU.

If the background service (step 6) is already installed, run `uv run colab-serve service restart` first: a running service does not notice changes in `.env`.

### 5. Start the Local OpenAI Proxy

**Default flagship preset (`Qwen4-35B-A3B`):**

```bash
uv run colab-serve serve
```

**Switch to any of the 9 built-in open-source presets:**

```bash
# Inspect all 9 curated presets and their eligible Colab GPUs
uv run colab-serve presets

# Preview exact automatic GPU routing before spending any Compute Units
uv run colab-serve plan --preset nemotron-cascade-3-30b
uv run colab-serve plan --preset gemma-4-26b-a4b

# Serve any preset with automatic model-aware GPU scaling
uv run colab-serve serve --preset glm-4.7-flash
uv run colab-serve serve --preset nemotron-cascade-3-30b
uv run colab-serve serve --preset muse-glimmer-1.5-30b
```

**Or run any custom Hugging Face GGUF model (auto-infers GPU tiering from model size & quant):**

```bash
uv run colab-serve serve \
  --hf-repo bartowski/Llama-3.3-70B-Instruct-GGUF \
  --model-id llama-3.3-70b \
  --quant Q4_K_M \
  --no-reasoning
```

The OpenAI-compatible API is now listening on `http://127.0.0.1:8000/v1`.

### 6. Run Automatically on Boot (Background Service)

Keep the local proxy running in the background across reboots (Linux `systemd --user` & macOS `launchd`) — **zero Colab credits are burned while idle**:

```bash
# Install & start as a background user service (accepts --preset, --idle-timeout, etc.)
uv run colab-serve service install

# Check service & /health status
uv run colab-serve service status

# Follow logs live
uv run colab-serve service logs -f

# Restart or remove the background service
uv run colab-serve service restart
uv run colab-serve service uninstall
```

`service install` also gives the service the model settings from the current environment, for example `COLAB_SERVE_PRESET`. It does not copy `COLAB_SERVE_HF_TOKEN`; put that in `.env`. If the service was already running, run `service restart` after installing it again.

When the service stops, running responses get up to 30 seconds to finish, requests still waiting for a GPU get a `503`, and the Colab session is stopped. This takes at most about 40 seconds. If Colab does not answer in that time, the log names the session; `colab-serve stop --force-colab` stops it.

If colab-serve crashes or the computer loses power, the Colab session may keep running. After the restart, colab-serve reconnects to it without requesting a second GPU, or stops it if it does not match the current settings. It only touches sessions that it recorded itself; notebooks and sessions you opened by hand are left alone. `colab-serve service restart` is a normal stop: the GPU is stopped too.

---

## Built-in Model Presets & Automatic GPU Scaling

`colab-serve` computes eligible Colab GPU tiers (`T4 16GB`, `L4 24GB`, `A100 40/80GB`, `G4 96GB`) from each model's **4-bit weight size**, **active MoE/dense parameters (memory bandwidth)**, and **KV-cache bytes/token**:

| Preset | Architecture | 4-bit Size | Eligible Colab GPUs | Reasoning | Hugging Face Repo |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen4-35b-a3b` *(default)* | 35B MoE + 20B Engram (3.8B active) | ~18 GB (+12 GB) | `L4 → A100 → G4` | `off/low/high/xhigh` | `unsloth/Qwen4-35B-A3B-GGUF` |
| `nemotron-cascade-3-30b` | 31.6B MoE (3B active) | ~22.8 GB (16.7 GB on L4) | `L4 → A100 → G4` | `off/high` | `mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF` |
| `muse-glimmer-1.5-30b` | 27.9B Dense | ~14.6 GB | `L4 → A100 → G4` | `low/medium/high/xhigh` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` |
| `qwen3.6-35b-a3b` | 35B MoE (3B active) | ~19 GB | `A100 → G4` | `off/low/high` | `unsloth/Qwen3.6-35B-A3B-GGUF` |
| `qwen3-coder-30b` | 30.5B MoE (3.3B active) | ~17.5 GB | `A100 → G4` | off | `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` |
| `glm-4.7-flash` | 30B MoE (3B active) | ~17.5 GB | `A100 → G4` | `off/low/high` | `unsloth/GLM-4.7-Flash-GGUF` |
| `gemma-4-26b-a4b` | 26B MoE (4B active) | ~16 GB | `A100 → G4` | `off/low/high` | `unsloth/gemma-4-26B-A4B-it-GGUF` |
| `gemma-4-31b` | 31B Dense | ~18.5 GB | `A100 → G4` | `off/low/high` | `unsloth/gemma-4-31B-it-GGUF` |
| `gemma-4-12b` | 12B Dense | ~7.5 GB | `T4 → L4 → A100 → G4` | `off/low/high` | `unsloth/gemma-4-12b-it-GGUF` |

`gemma-4-12b` also runs on a T4. It asks for an L4 first and uses the T4 only if no L4 is available.

Thinking of `nemotron-cascade-3-30b` can only be turned on or off: every level except `off` counts as `high`. Thinking of `muse-glimmer-1.5-30b` cannot be turned off: `off` counts as `low`.

### Thinking Limit

Thinking stops after **16,384 tokens** by default, so an endless loop ends after a few minutes instead of filling the whole context. The model then gets a short closing sentence and writes its answer. `max_tokens` is not changed and still limits thinking and answer together, so it has to be larger than the thinking limit. The files in `examples/` leave 4,096 tokens for the answer.

- **For one request:** send `reasoning_budget` with a number of tokens. `-1` removes the limit, `0` skips thinking. The names `max_thinking_tokens`, `thinking_budget_tokens`, `reasoning_budget_tokens` and `thinking.budget_tokens` work as well.
- **For all requests:** set `COLAB_SERVE_DEFAULT_REASONING_BUDGET`; `-1` means no limit.
- **Your own closing sentence:** `reasoning_budget_message`.

The default is not added to requests with a `grammar`, because llama.cpp cannot combine the two. The limit counts for each block of thinking, so a model that starts to think again gets a new one. llama.cpp releases from before July 2026 ignore the limit.

---

## Harness Configuration

- **OpenCode:** Copy [`examples/opencode.json`](examples/opencode.json) into your OpenCode config.
- **Pi:** Copy [`examples/pi-models.json`](examples/pi-models.json) into your Pi models config.
- **Claude Code:** Start it as shown in [`examples/claude-code.md`](examples/claude-code.md). It uses `/v1/messages`.
- **Codex CLI:** Copy [`examples/codex.toml`](examples/codex.toml) into your Codex config. It uses `/v1/responses`.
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

# Emergency cleanup: stop every session that colab-serve recorded, then run `colab stop --all`,
# which also stops sessions you opened by hand with `colab`
uv run colab-serve stop --force-colab
```

### Admin HTTP Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Lightweight proxy & runtime state, and [how far a start has come](#following-a-start). Needs no API key |
| `/admin/status` | `GET` | Active GPU, VRAM, slots, llama.cpp release, cold-start timings, CU delta history, and [speed and cache hits](#speed-and-prompt-cache) |
| `/admin/prewarm` | `POST` | Starts a GPU before the first request, e.g. `{"agents": 8, "context": 65536}`. With more `agents` than an L4 has slots, a larger GPU is requested first. A GPU that is already running is kept |
| `/admin/shutdown` | `POST` | Immediately tear down the active Colab VM |

### Following a Start

While a GPU starts, `/health`, `/admin/status` and `colab-serve status` contain `startup_phase`. At all other times it is `null`.

```json
"startup_phase": {
  "phase": "downloading_model",
  "phase_seconds": 41.2,
  "total_seconds": 95.0,
  "tier": "A100",
  "unavailable_tiers": ["L4"]
}
```

`unavailable_tiers` lists the GPUs that Colab refused during this start. If `phase_seconds` is much higher than usual, the start is probably stuck:

| `phase` | What happens | Usual time |
| :--- | :--- | :--- |
| `checking_sessions` | Looks for sessions left behind by an earlier run | short |
| `allocating_vm` | Asks Colab for a GPU | about 40 s with the next phase; up to 3 minutes per GPU |
| `connecting_vm` | Uploads the setup script and starts it | see above |
| `installing_llama_cpp` | Installs llama.cpp | 10 s |
| `downloading_model` | Downloads the model | 45–95 s |
| `loading_model` | Loads the model into GPU memory | 10–35 s |
| `opening_tunnel` | Opens the SSH tunnel, with retries | 5–20 s; up to 2 minutes with retries |
| `cleaning_up` | Stops a VM that will not be used | short |

The times are from a few starts with models of 15 to 20 GB. Larger models take longer.

### Speed and Prompt Cache

While a GPU runs, `colab-serve status` and `/admin/status` show in `active_session` what the slots are doing and how fast the last answers were:

```json
"slots": [
  {"id": 0, "busy": true, "context_tokens": 32929, "cached_tokens": 11032, "processed_tokens": 222,
   "generated_tokens": 21675, "tokens_per_second": 41.0}
],
"recent_requests": {"count": 2, "tokens_per_second": 33.3, "prompt_tokens_per_second": 305.5, "cache_hit_percent": 90.0}
```

- **`slots`** is the state at this moment. `tokens_per_second` is the average since the previous query, so run the command twice to see it. A slot that has generated far more tokens than you expect may be stuck in a loop. `slots` is `null` if the GPU does not answer within 2 seconds.
- **`recent_requests`** summarizes the last 20 answers of this GPU. The speed is what a single request gets, not the total of all slots. `cache_hit_percent` is the part of the prompts that did not have to be read again. A low value makes long conversations slow.

The log has one line for each answer. `first_token` includes waiting for a GPU:

```text
Request finished: generated=101 speed=50.0 tok/s prompt=11254 cached=98% first_token=3.2s
```

Asking for the status does not keep an idle GPU running.

### Streaming While a GPU Starts

Starting a GPU takes minutes. With `"stream": true`, the client gets an SSE comment (`: keepalive`) after every 10 seconds of silence, so the connection does not time out. SSE clients ignore it.

The first comment starts the response with status 200. If no GPU can be allocated after that, the error arrives inside the stream as `data: {"error": {"message": "503 ...", "code": 503, ...}}`. The OpenAI libraries raise `APIError` for it while you read the stream and do not retry, so scripts should catch it there. Set `COLAB_SERVE_SSE_KEEPALIVE_SECONDS=0` to turn the comments off; errors that occur before the answer starts then always have a normal HTTP status.

If the connection to the GPU is lost in the middle of an answer, the stream ends with the same kind of error event, with code `502`. The part that you have received is incomplete. colab-serve does not send the request again, but some clients do this by themselves.

`/v1/messages` and `/v1/responses` do the same in the form that their clients understand:

| | `/v1/messages` | `/v1/responses` |
| :--- | :--- | :--- |
| Every 10 seconds of silence | `event: ping` | `event: keepalive` |
| Error inside the stream | `event: error` | `event: response.failed` |

Both are answered by `llama-server` itself, which needs a llama.cpp release from 2026-10-31 or later. If you have set `COLAB_SERVE_API_KEY`, every endpoint accepts it as `Authorization: Bearer` or `x-api-key`. Counting tokens (`/v1/messages/count_tokens`) is not offered, because it would start a GPU.

### When a Client Disconnects

A request whose client disconnects, with or without `"stream": true`, stops counting at once: it leaves the queue, or its connection to the model is closed. If nobody else is waiting, no GPU is requested. A GPU that Colab has already been asked for still starts, so that a retry finds it ready, and stops after the idle timeout if nobody uses it. A disconnected `/admin/prewarm` call keeps going.

---

## Configuration

Copy `.env.example` to `.env` or set `COLAB_SERVE_*` environment variables. See [`.env.example`](.env.example) for all options.

For `serve` and `plan`, a flag wins over an environment variable, which wins over `.env`, which wins over the preset. `--preset` on the command line also replaces a model repo or name that is set in the environment or in `.env`.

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
