"""Shared tables and helpers for the GPU policy tests."""

from __future__ import annotations

import asyncio
import json

from colab_serve.config import GPUTierConfig

K = 1024
RANK = {"T4": 0, "L4": 1, "A100": 2, "G4": 3}
SLOT = 64 * K

# preset -> tier -> (parallel slots, context per slot); the total context is their product.
_TWO_LARGE = {"A100": (6, SLOT), "G4": (8, SLOT)}
CATALOG = {
    "qwen4-35b-a3b": {"L4": (2, SLOT), **_TWO_LARGE},
    "qwen3.6-35b-a3b": _TWO_LARGE,
    "qwen3-coder-30b": _TWO_LARGE,
    "glm-4.7-flash": _TWO_LARGE,
    "gemma-4-26b-a4b": _TWO_LARGE,
    "gemma-4-31b": _TWO_LARGE,
    "gemma-4-12b": {"T4": (2, SLOT), "L4": (4, SLOT), **_TWO_LARGE},
    "gpt-oss-20b": {"T4": (1, 57344), "L4": (4, SLOT), **_TWO_LARGE},
    "devstral-small": {"L4": (2, SLOT), **_TWO_LARGE},
    "devstral-2-123b": {"G4": (3, 73728)},
    "gpt-oss-120b": {"G4": (8, SLOT)},
    "llama-4-scout": {"G4": (8, SLOT)},
}


def table(parallel=None, **slots):
    """Explicit tier table with the given per-slot contexts, independent of the catalog.

    `parallel` sets the number of slots per tier; tiers it does not name have 4.
    """
    names, out = sorted(slots, key=RANK.get), {}
    for i, n in enumerate(names):
        count = (parallel or {}).get(n, 4)
        out[n] = GPUTierConfig(name=n, colab_gpu=n, quant="Q4_K_M", parallel_slots=count,
                               total_ctx=count * slots[n], rank=RANK[n],
                               fallback_tiers=names[:i][::-1] + names[i + 1:])
    return out


def completion(p, **kw):
    """A completion body whose prompt estimate is exactly `p` tokens (p > 256)."""
    return {"prompt": "x" * int(3.5 * (p - 256)), **kw}


def chat(p, **kw):
    """A chat body whose prompt estimate is exactly `p` tokens (p > 261)."""
    n = int(3.5 * (p - 256)) - len("roleusercontent")
    return {"messages": [{"role": "user", "content": "x" * n}], **kw}


# llama-server's answer to a prompt that does not fit its slot.
TOO_LONG = {"error": {
    "code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 70000, "n_ctx": 65536,
    "message": "request (70000 tokens) exceeds the available context size (65536 tokens), "
               "try increasing it"}}
BODY = json.dumps(TOO_LONG).encode()
REFUSAL = (b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nConnection: close\r\n"
           b"Content-Length: %d\r\n\r\n" % len(BODY)) + BODY


def requested(b) -> list[str]:
    """The tiers asked for, in order (session names are `cserve-<tier>-<6 digits>`)."""
    return [name.split("-")[1] for op, name in b.calls if op == "create"]


async def lease(m, ctx: int | None = None):
    """Acquire a lease within one second."""
    request = m.acquire() if ctx is None else m.acquire(estimated_ctx=ctx)
    return await asyncio.wait_for(request, 1)


async def release(*leases) -> None:
    for item in leases:
        await asyncio.wait_for(item.release(), 1)


async def use(m, ctx: int) -> str:
    """Lease a GPU for a request, release it at once and return the tier that served it."""
    item = await lease(m, ctx)
    name = item.tier_name
    await release(item)
    return name


async def together(env, m, count: int) -> list:
    """`count` requests that arrive at the same time; returns their leases."""
    tasks = [env.spawn(m.acquire()) for _ in range(count)]
    return await asyncio.wait_for(asyncio.gather(*tasks), 1)


async def finished(call) -> None:
    """Wait up to one second for a `Call` to be answered."""
    await asyncio.wait_for(asyncio.shield(call.task), 1)
