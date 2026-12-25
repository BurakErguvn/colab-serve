"""FastAPI OpenAI-compatible proxy server backed by ColabRuntimeManager."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from colab_serve import __version__
from colab_serve.colab_driver import (
    ColabCLIBackend,
    ColabDriverError,
    RuntimeBackend,
)
from colab_serve.config import Settings
from colab_serve.models import (
    build_public_models,
    normalize_chat_payload,
    normalize_completion_payload,
    too_long_error,
)
from colab_serve.scheduler import ActiveLease, ColabRuntimeManager
from colab_serve.tier_selector import largest_slot_ctx

logger = logging.getLogger(__name__)

_KEEPALIVE = b": keepalive\n\n"
_EVENT_END = re.compile(rb"\n\n|\r\n\r\n")
_MAX_EVENT_BYTES = 1 << 20  # a longer event is neither [DONE] nor an error


class PrewarmRequest(BaseModel):
    agents: int = Field(default=1, ge=1, le=32)
    context: int = Field(default=65536, ge=1024)


async def _next_item(output: asyncio.Queue[Any], deadline: float | None) -> Any:
    """Wait for the next item of a relay task. Every wait of a forwarded request happens here.

    Raises TimeoutError at the deadline (event loop time), which loses no item and leaves the
    task undisturbed, and asyncio.QueueShutDown once the task is done and all items are taken.
    """
    async with asyncio.timeout_at(deadline):
        return await output.get()


def _is_event_stream(response: httpx.Response) -> bool:
    content_type = response.headers.get("content-type", "text/event-stream")
    return content_type.split(";")[0].strip().lower() == "text/event-stream"


def _ends_answer(event: bytes | bytearray) -> bool:
    """Whether an event is `[DONE]` or an error. The text of an answer may contain either."""
    if b"[DONE]" not in event and b'"error"' not in event:
        return False  # nearly every event, so do not parse it
    lines = [line[5:] for line in event.splitlines() if line.startswith(b"data:")]
    data = b"\n".join(line.removeprefix(b" ") for line in lines)
    if data == b"[DONE]":
        return True
    try:
        return bool(json.loads(data)["error"])
    except (ValueError, KeyError, TypeError, RecursionError):
        return False


class _EventTracker:
    """Follows the events of a stream whose chunks may begin and end anywhere."""

    def __init__(self) -> None:
        self.between_events = True
        self.answer_ended = False  # by [DONE] or by an error event of the upstream
        self._tail = b""
        self._partial = bytearray()  # the event that is not complete yet

    def feed(self, chunk: bytes) -> None:
        self._tail = (self._tail + chunk[-4:])[-4:]
        self.between_events = self._tail.endswith((b"\n\n", b"\r\n\r\n"))
        if self.answer_ended:
            return

        partial = self._partial
        begin, position = 0, max(len(partial) - 3, 0)  # an event end may be split
        partial += chunk
        while end := _EVENT_END.search(partial, position):
            if _ends_answer(partial[begin : end.start()]):
                self.answer_ended = True
                partial.clear()
                return
            begin = position = end.end()
        del partial[:begin]
        if len(partial) > _MAX_EVENT_BYTES:
            partial[:-3] = b"data: x"  # whatever follows, this is neither [DONE] nor JSON


def _error_event(relay: asyncio.Task[Response | None]) -> bytes:
    """Describe why a relay task failed, for a client that already has a status of 200.

    Some clients decide by the numeric `code` whether to retry, others by the status code at
    the start of `message`.
    """
    exc = relay.exception()
    error: dict[str, Any] = {}
    if exc is None:
        response = relay.result()
        assert response is not None
        status, message = response.status_code, "Upstream error"
        try:
            upstream_error = json.loads(bytes(response.body))["error"]
            if isinstance(upstream_error["message"], str):
                error, message = dict(upstream_error), upstream_error["message"]
        except (ValueError, KeyError, TypeError):
            pass
    elif isinstance(exc, HTTPException):
        status, message = exc.status_code, str(exc.detail)
    else:
        status, message = 500, "Internal Server Error"

    error["message"] = f"{status} {message}"
    error.setdefault("type", "unavailable_error" if exc and status == 503 else "server_error")
    error["code"] = status
    logger.warning("Request failed after its stream had started: %r", error["message"])
    return b"data: " + json.dumps({"error": error}).encode("utf-8") + b"\n\n"


class _RelayResponse(StreamingResponse):
    """Streams what a relay task puts out, with keepalive comments while there is nothing.

    `answer` is the upstream response, or None if the client must not wait for it any longer.
    """

    def __init__(
        self,
        relay: asyncio.Task[Response | None],
        cancel_relay: Callable[[], None],
        output: asyncio.Queue[Any],
        keepalive_seconds: float,
        answer: httpx.Response | None,
    ) -> None:
        self._relay = relay
        self._cancel_relay = cancel_relay
        self._output = output
        self._keepalive_seconds = keepalive_seconds
        self._answer = answer
        super().__init__(
            self._body(),
            status_code=answer.status_code if answer is not None else 200,
            media_type=(
                answer.headers.get("content-type", "text/event-stream")
                if answer is not None
                else "text/event-stream"
            ),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Not in _body(): it never runs if the client is gone before the first chunk.
            self._cancel_relay()

    def _deadline(self) -> float | None:
        if self._keepalive_seconds <= 0:
            return None
        return asyncio.get_running_loop().time() + self._keepalive_seconds

    async def _body(self) -> AsyncIterator[bytes]:
        if self._answer is None:
            yield _KEEPALIVE
        deadline = self._deadline()
        events = _EventTracker()
        while True:
            try:
                item = await _next_item(self._output, deadline)
            except TimeoutError:
                if events.between_events:
                    yield _KEEPALIVE
            except asyncio.QueueShutDown:
                break
            else:
                if isinstance(item, httpx.Response):
                    self._answer = item
                    continue  # nothing was sent, so the deadline stays
                yield item
                events.feed(item)
            deadline = self._deadline()

        if self._answer is not None:
            exc = self._relay.exception()
            if exc is None:
                return
            if not _is_event_stream(self._answer):
                if isinstance(exc, HTTPException):
                    return  # the connection was lost, but an event would not fit in here
                raise exc
            if events.answer_ended:
                return
        # Without the blank line, the client would read the error as a part of a cut event.
        yield (b"" if events.between_events else b"\n\n") + _error_event(self._relay)


def create_app(
    settings: Settings | None = None,
    backend: RuntimeBackend | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    driver = backend or ColabCLIBackend(cfg)
    manager = ColabRuntimeManager(cfg, driver)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=None, write=None, pool=None)
        )
        app.state.settings = cfg
        app.state.manager = manager
        app.state.http_client = http_client
        manager.start_background_tasks()
        try:
            yield
        finally:
            try:
                await manager.shutdown(reason="server_exit", final=True)
            finally:
                await http_client.aclose()

    app = FastAPI(
        title="colab-serve",
        version=__version__,
        description="Scale-to-zero OpenAI-compatible LLM server on Google Colab GPUs with automatic GPU selection.",
        lifespan=lifespan,
    )

    async def verify_api_key(authorization: str | None = Header(default=None)) -> None:
        if not cfg.api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key")
        token = authorization[len("Bearer ") :].strip()
        if token != cfg.api_key:
            raise HTTPException(status_code=401, detail="Invalid Bearer API key")

    async def _acquire(estimated_ctx: int, previous: ActiveLease | None = None) -> ActiveLease:
        try:
            if previous is not None:
                # Otherwise the new lease would bring back a GPU that the user has just stopped.
                previous.raise_if_shut_down()
            return await manager.acquire(estimated_ctx=estimated_ctx)
        except ColabDriverError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    releases: set[asyncio.Task[None]] = set()

    def _begin_release(lease: ActiveLease) -> None:
        """Release a lease in a task of its own.

        Releasing waits for the manager lock. A cancelled request must not interrupt that wait,
        because a lease that is never released keeps the GPU running.
        """
        task = asyncio.create_task(lease.release(), name="colab-serve-release")
        releases.add(task)
        task.add_done_callback(releases.discard)

    async def _with_lease(
        estimated_ctx: int, forward: Callable[[ActiveLease], Awaitable[Response | None]]
    ) -> Response | None:
        """Relay task of a request: wait for a GPU and forward the request to it.

        This task owns the lease and the connection: a client can wait for it with a timeout,
        and cancelling it frees both.

        A tunnel that has just died refuses connections before the scheduler can know. Such a
        request is forwarded once more, through a new tunnel. Any other failure is final, because
        llama-server may have received the request.
        """
        previous: ActiveLease | None = None
        while True:
            lease = await _acquire(estimated_ctx, previous)
            try:
                return await forward(lease)
            except HTTPException as exc:
                may_resend = previous is None and isinstance(
                    exc.__cause__, (httpx.ConnectError, httpx.ConnectTimeout)
                )
                if not (may_resend and await lease.tunnel_has_ended()):
                    raise
            finally:
                _begin_release(lease)
            previous = lease

    async def _relay_upstream(
        lease: ActiveLease,
        http_client: httpx.AsyncClient,
        endpoint_path: str,
        upstream_payload: dict[str, Any],
        output: asyncio.Queue[Any],
    ) -> Response | None:
        """Put the upstream response and all its chunks into `output`.

        An upstream error is returned instead. Raises HTTPException if the connection is lost.
        """
        try:
            upstream_request = http_client.build_request(
                "POST",
                f"{lease.base_url}{endpoint_path}",
                json=upstream_payload,
                headers={"Accept-Encoding": "identity"},
            )
            upstream_resp = await http_client.send(upstream_request, stream=True)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Upstream stream error: {exc}") from exc

        try:
            if upstream_resp.status_code >= 400:
                return Response(
                    content=await upstream_resp.aread(),
                    status_code=upstream_resp.status_code,
                    media_type=upstream_resp.headers.get("content-type", "application/json"),
                )
            await output.put(upstream_resp)
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    if chunk:
                        await output.put(chunk)
            except httpx.HTTPError as exc:
                logger.warning("Upstream stream closed prematurely: %r", exc)
                # Without a cause, because _with_lease() decides by it whether to resend, and
                # llama-server has this request already.
                raise HTTPException(
                    status_code=502,
                    detail="Upstream stream error: the connection to the model was lost "
                    "before the answer was complete",
                ) from None
            return None
        finally:
            await upstream_resp.aclose()

    async def _post_upstream(
        lease: ActiveLease,
        http_client: httpx.AsyncClient,
        endpoint_path: str,
        upstream_payload: dict[str, Any],
    ) -> Response:
        """Forward a request without streaming: return the complete answer."""
        try:
            resp = await http_client.post(
                f"{lease.base_url}{endpoint_path}", json=upstream_payload
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

    async def _forward_upstream(
        request: Request,
        endpoint_path: str,
        upstream_payload: dict[str, Any],
        estimated_ctx: int,
    ) -> Response:
        if (error := too_long_error(upstream_payload, estimated_ctx, cfg)) is not None:
            return JSONResponse(error, status_code=400)

        http_client: httpx.AsyncClient = request.app.state.http_client
        output: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
        args = (http_client, endpoint_path, upstream_payload)
        interval = 0.0
        forward: Callable[[ActiveLease], Awaitable[Response | None]]
        if upstream_payload.get("stream", False):
            interval = cfg.sse_keepalive_seconds
            forward = lambda lease: _relay_upstream(lease, *args, output)
        else:
            forward = lambda lease: _post_upstream(lease, *args)
        relay = asyncio.create_task(_with_lease(estimated_ctx, forward), name="colab-serve-relay")

        def _finished(_: asyncio.Task[Response | None]) -> None:
            output.shutdown()
            # Logged here because the client may be gone, and then nobody asks for the result.
            exc = None if relay.cancelled() else relay.exception()
            if exc is not None and not isinstance(exc, HTTPException):
                logger.error("Unexpected error while forwarding a request", exc_info=exc)

        relay.add_done_callback(_finished)

        relay_cancelled = False

        def _cancel_relay() -> None:
            # Only once: a second cancel would interrupt the cleanup, and the connection to
            # llama-server would stay open. relay.cancelling() also counts cancels inside anyio.
            nonlocal relay_cancelled
            if not relay_cancelled:
                relay_cancelled = True
                relay.cancel()

        async def _cancel_if_client_leaves() -> None:
            while (await request.receive())["type"] != "http.disconnect":
                pass
            _cancel_relay()

        # Until the response starts. From then on, _RelayResponse listens.
        watch = asyncio.create_task(_cancel_if_client_leaves(), name="colab-serve-watch")
        deadline = asyncio.get_running_loop().time() + interval if interval > 0 else None
        answer: httpx.Response | None = None
        try:
            answer = await _next_item(output, deadline)
        except TimeoutError:
            pass  # start the stream without an answer
        except asyncio.QueueShutDown:
            if relay.cancelled():
                return Response(status_code=499)  # the client has left and will not see this
            response = relay.result()  # raises if there was no answer at all
            assert response is not None
            return response
        except BaseException:
            _cancel_relay()
            raise
        finally:
            watch.cancel()
        return _RelayResponse(relay, _cancel_relay, output, interval, answer)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        status = manager.get_status()
        active = status["active_session"]
        return {
            "status": "ok",
            "version": __version__,
            "model_id": cfg.model_id,
            "runtime_state": status["state"],
            "active_tier": active["tier"] if active else None,
            "in_flight": status["in_flight"],
            "queued": status["queued"],
            "idle_remaining_seconds": status["idle_remaining_seconds"],
        }

    @app.get("/v1/models", dependencies=[Depends(verify_api_key)])
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": build_public_models(cfg)}

    @app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
    async def chat_completions(request: Request) -> Response:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        if not isinstance(payload, dict) or "messages" not in payload:
            raise HTTPException(status_code=400, detail="Request body must contain 'messages'")

        upstream_payload, estimated_ctx, resolved_effort = normalize_chat_payload(payload, cfg)
        logger.info(
            "chat.completions request: model=%s effort=%s min_slot_ctx=%d stream=%s",
            payload.get("model"),
            resolved_effort,
            estimated_ctx,
            bool(payload.get("stream", False)),
        )
        return await _forward_upstream(
            request,
            "/v1/chat/completions",
            upstream_payload,
            estimated_ctx,
        )

    @app.post("/v1/completions", dependencies=[Depends(verify_api_key)])
    async def completions(request: Request) -> Response:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        if not isinstance(payload, dict) or "prompt" not in payload:
            raise HTTPException(status_code=400, detail="Request body must contain 'prompt'")

        upstream_payload, estimated_ctx = normalize_completion_payload(payload, cfg)
        return await _forward_upstream(
            request,
            "/v1/completions",
            upstream_payload,
            estimated_ctx,
        )

    @app.get("/admin/status", dependencies=[Depends(verify_api_key)])
    async def admin_status() -> dict[str, Any]:
        return manager.get_status()

    @app.post("/admin/prewarm", dependencies=[Depends(verify_api_key)])
    async def admin_prewarm(body: PrewarmRequest) -> JSONResponse:
        slot_ctx = largest_slot_ctx(cfg.gpu_tiers)
        context = body.context
        if "context" not in body.model_fields_set:
            context = min(context, slot_ctx)
        if context > slot_ctx:
            raise HTTPException(
                status_code=400,
                detail=f"No GPU that can run this model has room for {context} tokens per request; "
                f"the largest context is {slot_ctx}",
            )
        try:
            status = await manager.prewarm(agents=body.agents, context=context)
            return JSONResponse(status)
        except ColabDriverError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/admin/shutdown", dependencies=[Depends(verify_api_key)])
    async def admin_shutdown() -> dict[str, Any]:
        await manager.shutdown(reason="manual_admin_shutdown")
        manager.start_background_tasks()
        return {"ok": True, "status": manager.get_status()}

    return app
