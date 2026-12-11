"""Tests for remote bootstrap script syntax, VRAM adaptation, asset selection, and flag guarding."""

import ast

from colab_serve.remote_bootstrap import (
    adapt_params_for_vram,
    build_llama_server_cmd,
    pick_entrypoint_gguf,
    render_bootstrap_script,
    select_cuda_asset_url,
    select_gguf_files,
    select_matching_cudart_asset_url,
)


def test_rendered_bootstrap_script_parses_and_compiles():
    script = render_bootstrap_script()
    ast.parse(script)
    compile(script, "<remote_bootstrap>", "exec")
    assert "BOOTSTRAP_OK:" in script
    assert "ENABLE_ENGRAM_OFFLOAD" in script


def test_adapt_params_for_vram():
    # T4 (~15GB)
    assert adapt_params_for_vram(15360, 8, 524288, False) == (2, 131072, False)
    # L4 (~23GB)
    assert adapt_params_for_vram(23034, 8, 524288, True) == (4, 262144, True)
    assert adapt_params_for_vram(23034, 8, 524288, False) == (4, 262144, False)
    # A100 40GB
    assert adapt_params_for_vram(40960, 8, 524288, True) == (6, 393216, True)
    # A100 80GB / G4 96GB
    assert adapt_params_for_vram(81920, 8, 524288, True) == (8, 524288, False)
    assert adapt_params_for_vram(98304, 8, 524288, False) == (8, 524288, False)


def test_select_cuda_asset_url_matches_cuda_major():
    assets = [
        {"name": "cudart-llama-b9000-bin-ubuntu-cuda-13.5-x64.tar.gz", "browser_download_url": "https://ex/cudart13.tar.gz"},
        {"name": "llama-b9000-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://ex/cpu.tar.gz"},
        {"name": "llama-b9000-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/c12.tar.gz"},
        {"name": "llama-b9000-bin-ubuntu-cuda-13.5-x64.tar.gz", "browser_download_url": "https://ex/c13.tar.gz"},
    ]
    name12, url12 = select_cuda_asset_url(assets, cuda_major=12)
    assert name12 == "llama-b9000-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert url12 == "https://ex/c12.tar.gz"

    name13, url13 = select_cuda_asset_url(assets, cuda_major=13)
    assert name13 == "llama-b9000-bin-ubuntu-cuda-13.5-x64.tar.gz"
    assert url13 == "https://ex/c13.tar.gz"

    cudart = select_matching_cudart_asset_url(assets, name13)
    assert cudart == ("cudart-llama-b9000-bin-ubuntu-cuda-13.5-x64.tar.gz", "https://ex/cudart13.tar.gz")


def test_select_gguf_files_and_entrypoint():
    repo_files = [
        "README.md",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "Qwen4-35B-A3B-Q8_0.gguf",
    ]
    selected = select_gguf_files(repo_files, "UD-IQ4_XS")
    assert len(selected) == 2
    assert pick_entrypoint_gguf(selected).endswith("-00001-of-00002.gguf")


def test_build_llama_server_cmd_guards_optional_flags():
    full_help = """
    --jinja
    -fa, --flash-attn [on|off|auto]
    --cache-type-k <type>
    --cache-type-v <type>
    --cache-reuse <N>
    --load-mode <mmap|direct>
    --lazy-mode <on|off>
    -ot, --override-tensor <pattern>
    --reasoning-effort <level>
    """
    cmd = build_llama_server_cmd(
        "/content/llama-bin/llama-server",
        "/content/models/model.gguf",
        full_help,
        alias="Qwen4-35B-A3B",
        port=8080,
        ctx_size=131072,
        parallel=2,
        kv_cache_type="q8_0",
        offload_engram_cpu=True,
        default_reasoning_effort="high",
    )
    assert "--jinja" in cmd
    assert "--flash-attn" in cmd and "on" in cmd
    assert "-ot" in cmd and "per_layer_token_embd=CPU" in cmd
    assert "--load-mode" in cmd and "--lazy-mode" in cmd
    assert "--reasoning-effort" in cmd

    minimal_help = "--model --port --ctx-size --parallel"
    cmd_min = build_llama_server_cmd(
        "/content/llama-bin/llama-server",
        "/content/models/model.gguf",
        minimal_help,
        alias="Qwen4-35B-A3B",
        port=8080,
        ctx_size=131072,
        parallel=2,
        kv_cache_type="q8_0",
        offload_engram_cpu=True,
        default_reasoning_effort=None,
    )
    assert "--load-mode" not in cmd_min
    assert "-ot" not in cmd_min
    assert "--reasoning-effort" not in cmd_min
