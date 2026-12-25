# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`colab-serve status` shows the speed and prompt cache hits** ([#6](https://github.com/BurakErguvn/colab-serve/issues/6)): what each slot is doing in `slots`, and the last 20 answers in `recent_requests`. The log has one line with the same figures for each answer.
- **`/health` and `/admin/status` show how far a start has come** ([#8](https://github.com/BurakErguvn/colab-serve/issues/8)), in `startup_phase`: the phase, how long it has been running, and the GPUs that Colab refused.
- **Claude Code and Codex CLI can use colab-serve directly** ([#3](https://github.com/BurakErguvn/colab-serve/issues/3)), through `/v1/messages` (Anthropic Messages) and `/v1/responses` (OpenAI Responses). Waiting for a GPU, thinking levels, the thinking limit, keepalive and errors work as in `/v1/chat/completions`, in the form that each client understands. Setups are in `examples/claude-code.md` and `examples/codex.toml`. The API key is now also accepted as `x-api-key`.
- **Thinking has a limit** ([#7](https://github.com/BurakErguvn/colab-serve/issues/7)). It stops after 16,384 tokens by default, and the model then writes its answer. Set another limit for one request with `reasoning_budget` (or `max_thinking_tokens`, `thinking_budget_tokens`, `reasoning_budget_tokens`, `thinking.budget_tokens`), or for all requests with `COLAB_SERVE_DEFAULT_REASONING_BUDGET`; `-1` means no limit. A value that is not a whole number gets a `400`. `max_tokens` counts thinking and answer together and has to be larger than the limit; the files in `examples/` now use 20,480 instead of 16,384, so update your copy.
- **Presets `nemotron-cascade-3-30b` and `muse-glimmer-1.5-30b`** ([#37](https://github.com/BurakErguvn/colab-serve/issues/37)). Both start on L4 with 4 slots of 64K context. Their measured speeds are in `docs/benchmarks.md`.
- `COLAB_SERVE_LLAMA_CPP_VERSION`, to install a chosen llama.cpp release instead of the newest one ([#14](https://github.com/BurakErguvn/colab-serve/issues/14)). The release in use is shown in the log and, as `llama_cpp_version`, in `/admin/status`.
- `COLAB_SERVE_GOOGLE_CLOUD_PROJECT`, the Google Cloud project used for the Colab API. `colab-serve check` tests it without starting a GPU, and `colab-serve service install` passes it on to the service.
- **Streaming clients get a keepalive comment (`: keepalive`) after every 10 seconds of silence** ([#1](https://github.com/BurakErguvn/colab-serve/issues/1)), while a GPU starts, while the model reads a long prompt, and between tokens. SSE clients ignore it. Change the interval with `COLAB_SERVE_SSE_KEEPALIVE_SECONDS`; `0` turns it off.
- `docs/benchmarks.md`, with the measured speed, coding score and cost of the models that have been run live.
- `COLAB_SERVE_ORPHAN_CHECK_SECONDS` (default 300) and `COLAB_SERVE_STATE_DIR` (default `~/.local/state/colab-serve`), used to find Colab sessions left behind by a crash.

### Changed
- **The repetition penalty is off by default** ([#24](https://github.com/BurakErguvn/colab-serve/issues/24)). With thinking on, colab-serve used to add DRY and a presence penalty of 0.2 to every request, against endless thinking. In our test this damaged code and made the model slower: without it, `qwen4-35b-a3b` solved 91% instead of 77% of the HumanEval+ tasks with thinking `high`. `COLAB_SERVE_ENABLE_ANTI_LOOP=true` turns it on again. Against endless thinking there is now a limit on thinking tokens ([#7](https://github.com/BurakErguvn/colab-serve/issues/7)).
- **The default model starts on L4** ([#28](https://github.com/BurakErguvn/colab-serve/issues/28)), with 2 slots of 64K context and the `UD-IQ4_XS` quant; A100 and G4 are the fallbacks. It used to ask for an A100 first, which Colab never had available in our tests. With any other quant that is not smaller than `IQ4_XS`, for example `--quant UD-Q4_K_M`, or with `--no-engram-offload`, it starts on A100 as before.
- **Every model that runs on an L4 now asks for it first**, and the number of waiting requests no longer matters. `gemma-4-12b` and small custom models used to start on a T4 for a single request; T4 is now used only if no L4 is available. An L4 uses more compute units per hour than a T4.
- **A running GPU is no longer stopped to look for a larger one** ([#13](https://github.com/BurakErguvn/colab-serve/issues/13)). Requests beyond its slots wait on the GPU and are answered in order of arrival. `/admin/prewarm` also keeps a running GPU, resets its idle time and returns at once.
- **A prompt that is too long gets a `400` error** with the type `exceed_context_size_error`. If it is certainly too long for every GPU that can run the model, no GPU is started for it. `/admin/prewarm` answers `400` if `context` is larger than any slot.
- **The context per request is reported correctly** ([#25](https://github.com/BurakErguvn/colab-serve/issues/25)). `/v1/models` and `colab-serve plan` showed up to 262,144 tokens, but `llama-server` divides the total context between the slots, which leaves 65,536 for every preset. The files in `examples/` now contain 65,536, too: update your copy, or your agent will not shorten its conversation in time.
- **Breaking: a Google Cloud project is now required** ([#22](https://github.com/BurakErguvn/colab-serve/issues/22)). colab-serve creates, lists and deletes GPU sessions through the official Colab API instead of `colab new`, because the older endpoint behind `colab new` refused GPUs that the official API handed out, and Google is going to turn it down. Set up the project once as described in the README; without it, requests get a `503` that explains what is missing. Sign-in and SSH still use the installed `colab` CLI. To upgrade, run `colab-serve stop`, update the code, set the project, and run `colab-serve service restart` if you use the background service.
- When Colab refuses a GPU, the error now contains the reason given by the API, for example `NO_RUNTIMES`.
- `colab-serve stop --force-colab` first stops the sessions that colab-serve recorded, then runs `colab stop --all` as before.
- **Errors that occur after the first keepalive comment arrive inside the stream**, as `data: {"error": {"message": "503 ...", "code": 503, ...}}`, because the response has already started with status 200. This is the usual case when Colab has no GPU. The OpenAI libraries raise `APIError` for it while the stream is read and do not retry by themselves. Errors in the first 10 seconds and requests without `stream` still get a normal HTTP status.
- **Python 3.15 is now the minimum version.** Development, CI and the local service use Python 3.15. The bootstrap script that runs on the Colab VM still uses the Python provided by Colab.
- **Stopping the service lets running responses finish** for up to 30 seconds (`COLAB_SERVE_GRACEFUL_SHUTDOWN_SECONDS`). Requests still waiting for a GPU get a `503` right away. The whole shutdown takes at most about 40 seconds (`COLAB_SERVE_SHUTDOWN_TIMEOUT_SECONDS`).
- **`max_tokens` and `max_completion_tokens` no longer affect which GPU is chosen**; they are still passed to the model unchanged. A client that sends a short prompt and really wants a very long answer no longer gets a bigger GPU for that reason alone: when the context fills up, the answer ends with `finish_reason: "length"`.
- The request log line shows `min_slot_ctx=` (the smallest context per request that fits) instead of `est_ctx=`.
- `colab-serve stop` waits up to 50 seconds for the server to answer (was 30).
- The README shows the GPUs that colab-serve really selects ([#15](https://github.com/BurakErguvn/colab-serve/issues/15)); the table used to list an L4 for models that never start on one.
- macOS: the `launchd` service now sets `ExitTimeOut` to 45 seconds. Run `colab-serve service install` again to apply it.

### Removed
- **The presets `devstral-small`, `devstral-2-123b`, `gpt-oss-20b`, `gpt-oss-120b` and `llama-4-scout`** ([#37](https://github.com/BurakErguvn/colab-serve/issues/37)). If one of them is in your `.env` or in the installed service, choose another preset and run `colab-serve service install` again; otherwise the service does not start. The models still run as custom models, for example with `--hf-repo unsloth/gpt-oss-20b-GGUF --model-id gpt-oss-20b`. Remove the old preset name from `.env` first. Differences: `gpt-oss-20b` gets 2 slots on L4 instead of 4, and `/v1/models` does not list the thinking levels, but `reasoning_effort` is still passed on.
- The settings `COLAB_SERVE_PROMOTE_QUEUE_THRESHOLD` and `COLAB_SERVE_DRAIN_TIMEOUT_SECONDS`, and the state `promoting` in `/health` and `/admin/status`. If the settings are still in your `.env`, they have no effect.

### Fixed
- **A streamed answer that is cut off no longer looks complete** ([#46](https://github.com/BurakErguvn/colab-serve/issues/46)). If the connection to the GPU was lost in the middle of an answer, the stream just ended. The client now gets an error event with code `502` inside the stream. colab-serve does not send the request again, but some clients do this by themselves.
- **`qwen3-coder-30b`, `glm-4.7-flash`, `gemma-4-31b` and `gemma-4-12b` asked for a file that does not exist** ([#37](https://github.com/BurakErguvn/colab-serve/issues/37)): `UD-Q4_K_M` instead of `Q4_K_M`. A GPU was started, and then the download failed.
- Only the model itself is downloaded if a repo also contains draft models or image encoders whose names match the quant.
- **Installing llama.cpp on the GPU machine is more robust** ([#14](https://github.com/BurakErguvn/colab-serve/issues/14)). A release whose files are still being uploaded is skipped, the SHA-256 of the downloaded files is checked, and a download that stalls for 60 seconds no longer keeps the GPU running. If the installation fails, the error names the release and the file.
- **A new GPU is no longer given up after one failed connection attempt** ([#39](https://github.com/BurakErguvn/colab-serve/issues/39)). colab-serve now tries to connect for about 60 seconds before it stops the GPU. The log shows what `ssh` reported for each failed attempt, without tokens and Colab host names.
- **A request sent just after the SSH tunnel has died no longer gets a `502`** ([#40](https://github.com/BurakErguvn/colab-serve/issues/40)). If no connection could be made, colab-serve reopens the tunnel and sends the request once more. A request that may already have reached the model is not sent again.
- **Model settings from the environment and `.env` are no longer ignored** ([#29](https://github.com/BurakErguvn/colab-serve/issues/29)). `serve` and `plan` replaced several of them with the values of the preset, for example `COLAB_SERVE_ENABLE_ENGRAM_OFFLOAD`, `COLAB_SERVE_DEFAULT_REASONING_EFFORT` and `COLAB_SERVE_GPU_TIERS`. A flag still wins, and `--preset` also replaces a model repo or name from the environment. A setting that had no effect until now may start to work, so check your `.env`.
- `colab-serve service install` passes the model settings from the current environment on to the service. On macOS it also reads them from `--env-file`.
- A model setting that is wrong, for example an unknown preset, no longer stops commands that do not use the model, such as `stop` and `status`. `serve`, `plan` and `service install` report it in one line and exit with code 1.
- **A lost connection to the GPU no longer blocks the server** ([#26](https://github.com/BurakErguvn/colab-serve/issues/26)). If the SSH tunnel could not be reopened, colab-serve stayed `ready` without a GPU and requests failed until a restart. It now tries again for about 60 seconds, so a short network outage does not cost a working GPU. After that it stops the old session, and waiting requests start a new GPU instead of getting an error.
- **Requests whose client has disconnected no longer use a GPU** ([#2](https://github.com/BurakErguvn/colab-serve/issues/2)). They leave the queue at once, so they no longer cause a cold start, and their connection to `llama-server` is closed. This now also covers requests without `stream`, which used to run to the end. A GPU that has already been requested still starts and stops after the idle timeout if nobody uses it.
- A client that disconnects before its stream starts, or while another request reopens the SSH tunnel, no longer keeps the GPU from stopping when idle.
- **A Colab session that survives a crash is no longer forgotten** ([#5](https://github.com/BurakErguvn/colab-serve/issues/5)). After a restart, colab-serve reconnects to it, or stops it if it does not match the current settings. Sessions it did not create are never touched. A failed `colab stop` is retried every five minutes while no GPU is active.
- The SSH tunnel uses another local port if the configured one is in use.
- **A large fixed `max_tokens` no longer makes the server stop a working GPU to look for a bigger one** ([#4](https://github.com/BurakErguvn/colab-serve/issues/4)).
- **Colab sessions are no longer left running when the server stops during startup or idle teardown** ([#12](https://github.com/BurakErguvn/colab-serve/issues/12)). If Colab has not answered an allocation request when the shutdown time runs out, the server logs an error that names the session; run `colab-serve stop --force-colab` in that case.
- Stopping the `systemd` service no longer cuts the SSH tunnel under a running response.
- Cancelling a `/admin/prewarm` request no longer leaves the server stuck in the `starting` state.
- A failing `colab stop` or `colab usage` call no longer leaves the server stuck in the `stopping` state.

## [0.2.1] - 2026-12-11

### Added
- **Auto-Start Background Service (`colab-serve service`):** One-command installation and management of `colab-serve` as a user background service on **Linux (`systemd --user`)** and **macOS (`launchd`)** (`install`, `status`, `logs`, `restart`, `uninstall`). Uses zero Colab credits while idle and cleanly tears down active GPU runtimes on `SIGTERM` / reboot.

## [0.2.0] - 2026-12-11

### Added
- **Model-Aware Automatic GPU Tier Selection (`T4 / L4 / A100 / G4`):** Computes physically eligible Colab GPUs, safe fallback chains, VRAM-budgeted context windows, and bandwidth-aware concurrency slots from each model's parameter count, active MoE parameters, and KV cache footprint.
- **12 Curated 2026 Open-Source GGUF Presets (`catalog.py`):** `qwen4-35b-a3b`, `qwen3.6-35b-a3b`, `qwen3-coder-30b`, `glm-4.7-flash`, `gemma-4-26b-a4b`, `gemma-4-31b`, `gemma-4-12b`, `devstral-small`, `devstral-2-123b`, `gpt-oss-20b`, `gpt-oss-120b`, and `llama-4-scout`.
- **Automatic Inference for Any Custom HF GGUF Repo:** Automatically estimates weight footprint, active MoE parameters, and eligible Colab GPUs for arbitrary `--hf-repo` GGUF models.
- **New CLI Commands & Flags:** `colab-serve presets`, `colab-serve plan [--preset | --hf-repo]`, and `colab-serve serve --preset <name>`.
- **Zero-Delay Coalescing Short-Circuit:** Single-tier large models (e.g. `gpt-oss-120b`, `devstral-2-123b` on `G4`) skip the cold-start burst wait and provision immediately.

## [0.1.0] - 2026-12-11

### Added
- OpenAI-compatible FastAPI proxy (`GET /v1/models`, `POST /v1/chat/completions` with SSE streaming & non-streaming, `POST /v1/completions`).
- General-purpose Hugging Face GGUF serving on Google Colab GPUs via prebuilt `ggml-org/llama.cpp` CUDA binaries and `hf_transfer`, with **Qwen4-35B-A3B** as the flagship default preset.
- Native reasoning effort controls (`off`/`none`, `low`, `high`, `xhigh`), `preserve_thinking`, convenience model aliases (`<model_id>:<effort>`), and automatic Qwen4 sampling profile defaults.
- Internal dynamic GPU auto-scaler with cold-start burst coalescing, automatic L4 / A100 / G4 tier selection, quota fallback chain (`G4 -> A100 -> L4`), and warm-session drain & promote.
- Native OpenSSH local port-forwarding over `colab ssh --proxy-mode` (no VPS, FRP, or Caddy required).
- Scale-to-zero idle reaper (default 10 minutes) with `colab usage` compute-unit delta logging.
- CLI (`colab-serve serve | check | status | stop`) and harness config examples for OpenCode and Pi.
