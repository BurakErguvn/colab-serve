"""Fake llama-server and helpers for the tests about speed and prompt cache reporting.

`Model` answers `GET /slots` and the generation endpoints with scripted steps, so a
test decides which bytes arrive, when they arrive and what the slots look like.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

import httpx

from tests.spec.cancelled_support import BODIES, CHAT, Call, serving

MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"
_USER = {"role": "user", "content": "hi"}
REQUESTS = {**BODIES, MESSAGES: {"messages": [_USER]}, RESPONSES: {"input": [_USER]}}

# The `timings` object that llama-server adds to an answer.
T1 = dict(cache_n=11032, prompt_n=222, prompt_ms=1000.0, prompt_per_second=222.0,
          predicted_n=101, predicted_ms=2000.0, predicted_per_second=50.0)
T2 = dict(cache_n=0, prompt_n=1000, prompt_ms=3000.0, prompt_per_second=1000 / 3,
          predicted_n=301, predicted_ms=10000.0, predicted_per_second=30.0)


def event(**data) -> bytes:
    return b"data: " + json.dumps(data).encode() + b"\n\n"


TEXT = event(choices=[{"delta": {"content": "hi"}}])
DONE = b"data: [DONE]\n\n"


def reply(data, status: str = "200 OK") -> list[bytes]:
    """The steps of a plain JSON answer."""
    body = json.dumps(data).encode()
    return [b"HTTP/1.1 %b\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
            b"Connection: close\r\n\r\n" % (status.encode(), len(body)) + body]


def slot(id=0, task=7, busy=True, generated=100, **more) -> dict:
    """One entry of llama-server's `/slots`, including text that must never be passed on."""
    return {"id": id, "id_task": task, "n_ctx": 65536, "is_processing": busy,
            "n_prompt_tokens": 12000, "n_prompt_tokens_cache": 11032,
            "n_prompt_tokens_processed": 222,
            "params": {"generation_prompt": "SECRET-TEXT"}, "prompt": "SECRET-TEXT",
            "next_token": [{"has_next_token": True, "n_decoded": generated}], **more}


WAIT = object()  # `Model` holds this step back until `go` is set


class Model:
    """Fake llama-server. A step is bytes to write, a float (seconds to wait) or `WAIT`."""

    def __init__(self, *answer):
        self.answer, self.slots, self.asked = list(answer), reply([slot()]), 0
        self.go, self.free, self.waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.free.set()  # free.clear(): the answer to /slots is held back

    async def handle(self, reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).lower()
            if head.startswith(b"get /slots"):
                self.asked += 1
                self.waiting.set()
                await self.free.wait()
                steps = self.slots
            else:
                await reader.readexactly(int(head.split(b"content-length:")[1].split()[0]))
                steps = self.answer
            for step in steps:
                if step is WAIT:
                    await self.go.wait()
                elif isinstance(step, float):
                    await asyncio.sleep(step)
                else:
                    writer.write(step)
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()


@contextlib.asynccontextmanager
async def running(up: Model, **overrides):
    """`serving` in front of `up`; a held `/slots` answer is released at the end."""
    async with serving(up, **overrides) as (app, m, b):
        try:
            yield app, m, b
        finally:
            up.free.set()


async def get(app, path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await asyncio.wait_for(client.get(path), 5)


async def gpu(app):
    """`active_session` as `GET /admin/status` reports it."""
    response = await get(app, "/admin/status")
    assert response.status_code == 200, response.text
    return response.json()["active_session"]


def recent(m):
    """`recent_requests` of the active session, as `get_status()` reports it."""
    return m.get_status()["active_session"]["recent_requests"]


async def ask(app, stream: bool, path: str = CHAT) -> Call:
    """One generation request, run to its end."""
    call = Call(app, path, {**REQUESTS[path], "stream": stream})
    await asyncio.wait_for(call.task, 5)
    return call


def finished_lines(caplog) -> list[str]:
    """The log lines about finished requests; they are INFO records of the server."""
    records = [r for r in caplog.records if r.getMessage().startswith("Request finished")]
    for r in records:
        assert (r.name, r.levelno) == ("colab_serve.server", logging.INFO)
    return [r.getMessage() for r in records]
