# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-11

### Added
- OpenAI-compatible FastAPI proxy (`GET /v1/models`, `POST /v1/chat/completions` with SSE streaming & non-streaming, `POST /v1/completions`).
- General-purpose Hugging Face GGUF serving on Google Colab GPUs via prebuilt `ggml-org/llama.cpp` CUDA binaries and `hf_transfer`, with **Qwen4-35B-A3B** as the flagship default preset.
- Native reasoning effort controls (`off`/`none`, `low`, `high`, `xhigh`), `preserve_thinking`, convenience model aliases (`<model_id>:<effort>`), and automatic Qwen4 sampling profile defaults.
- Internal dynamic GPU auto-scaler with cold-start burst coalescing, automatic L4 / A100 / G4 tier selection, quota fallback chain (`G4 -> A100 -> L4`), and warm-session drain & promote.
- Native OpenSSH local port-forwarding over `colab ssh --proxy-mode` (no VPS, FRP, or Caddy required).
- Scale-to-zero idle reaper (default 10 minutes) with `colab usage` compute-unit delta logging.
- CLI (`colab-serve serve | check | status | stop`) and harness config examples for OpenCode and Pi.
