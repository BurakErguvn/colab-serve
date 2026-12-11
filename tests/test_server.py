"""End-to-end FastAPI proxy tests against a local mock OpenAI upstream server."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from colab_serve.config import Settings
from colab_serve.server import create_app
from tests.test_scheduler import FakeRuntimeBackend


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_mock_upstream() -> tuple[str, list[dict[str, Any]], uvicorn.Server, threading.Thread]:
    received: list[dict[str, Any]] = []
    upstream = FastAPI()

    @upstream.get("/health")
    async def health():
        return {"status": "ok"}

    @upstream.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        received.append(body)

        if body.get("stream"):
            async def gen():
                chunks = [
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"reasoning_content": "thinking..."},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "Hello from Qwen4!"},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                ]
                for chunk in chunks:
                    yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                    await asyncio.sleep(0.02)
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "step 1",
                            "content": "Done",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a.py"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            }
        )

    port = _free_port()
    config = uvicorn.Config(upstream, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=0.5).status_code == 200:
                break
        except Exception:
            time.sleep(0.05)

    return url, received, server, thread


async def test_proxy_models_non_streaming_streaming_and_admin():
    upstream_url, received, mock_server, mock_thread = _start_mock_upstream()
    try:
        settings = Settings(
            burst_coalesce_seconds=0.02,
            idle_timeout_seconds=60.0,
            api_key="test-secret",
        )
        backend = FakeRuntimeBackend(base_url=upstream_url)
        app = create_app(settings=settings, backend=backend)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            headers = {"Authorization": "Bearer test-secret"}
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                unauth = await client.get("/v1/models")
                assert unauth.status_code == 401

                models_resp = await client.get("/v1/models", headers=headers)
                assert models_resp.status_code == 200
                model_ids = [m["id"] for m in models_resp.json()["data"]]
                assert "qwen4-35b-a3b" in model_ids
                assert "qwen4-35b-a3b:xhigh" in model_ids

                chat_resp = await client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen4-35b-a3b",
                        "reasoning_effort": "low",
                        "messages": [{"role": "user", "content": "Inspect a.py"}],
                    },
                )
                assert chat_resp.status_code == 200
                data = chat_resp.json()
                msg = data["choices"][0]["message"]
                assert msg["reasoning_content"] == "step 1"
                assert msg["tool_calls"][0]["function"]["name"] == "read_file"
                assert received[-1]["model"] == "Qwen4-35B-A3B"
                assert received[-1]["reasoning_effort"] == "low"
                assert received[-1]["temperature"] == 1.0

                chunks: list[str] = []
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "qwen4-35b-a3b:off",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Say hi"}],
                    },
                ) as stream_resp:
                    assert stream_resp.status_code == 200
                    async for line in stream_resp.aiter_lines():
                        if line:
                            chunks.append(line)

                joined = "\n".join(chunks)
                assert "Hello from Qwen4!" in joined
                assert "[DONE]" in joined
                assert received[-1]["chat_template_kwargs"]["enable_thinking"] is False
                assert received[-1]["presence_penalty"] == 1.5

                status_resp = await client.get("/admin/status", headers=headers)
                assert status_resp.status_code == 200
                assert status_resp.json()["state"] == "ready"
                assert status_resp.json()["model_id"] == "qwen4-35b-a3b"
                assert status_resp.json()["in_flight"] == 0

                shutdown_resp = await client.post("/admin/shutdown", headers=headers)
                assert shutdown_resp.status_code == 200
                assert shutdown_resp.json()["status"]["state"] == "stopped"
                assert len(backend.stopped) == 1
    finally:
        mock_server.should_exit = True
        mock_thread.join(timeout=3.0)
