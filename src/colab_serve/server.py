"""FastAPI proxy server for OpenAI and Anthropic clients, backed by ColabRuntimeManager."""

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
    normalize_messages_payload,
    normalize_responses_payload,
    too_long_error,
)
from colab_serve.scheduler import ActiveLease, ActiveSession, ColabRuntimeManager
from colab_serve.tier_selector import largest_slot_ctx

logger = logging.getLogger(__name__)

_EVENT_END = re.compile(rb"\n\n|\r\n\r\n")
_MAX_EVENT_BYTES = 1 << 20  # of a longer event, only the first line counts

SLOTS_TIMEOUT_SECONDS = 2.0  # for the whole /slots request
SLOTS_CACHE_SECONDS = 1.0  # how long its result is used again

_TIMINGS = (
    "cache_n",
    "prompt_n",
    "prompt_ms",
    "prompt_per_second",
    "predicted_n",
    "predicted_ms",
    "predicted_per_second",
)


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


def _event_field(event: bytes | bytearray, name: bytes) -> list[bytes | bytearray]:
    """Return the values of all lines `name: value` of an event."""
    prefix = name + b":"
    lines = [line for line in event.splitlines() if line.startswith(prefix)]
    return [line.removeprefix(prefix).removeprefix(b" ") for line in lines]


def _event_error(data: bytes) -> Any:
    """Return the error in the data of an event, or None."""
    try:
        return json.loads(data)["error"] or None
    except (ValueError, KeyError, TypeError, RecursionError):
        return None


def _named_event(data: dict[str, Any]) -> bytes:
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


class _EventTracker:
    """Follows the events of a stream whose chunks may begin and end anywhere.

    It also holds all that differs between the protocols. This class is for the chat and legacy
    completions; the subclasses are for the other endpoints.
    """

    keepalive = b": keepalive\n\n"

    def __init__(self) -> None:
        self.between_events = True
        self.answer_ended = False  # nothing may follow
        # An error in the stream that clients do not understand, so it must be sent once more
        self.unread_error: dict[str, Any] | None = None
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
            if self._ends_answer(partial[begin : end.start()]):
                self.answer_ended = True
                partial.clear()
                return
            begin = position = end.end()
        del partial[:begin]
        if len(partial) > _MAX_EVENT_BYTES:
            # The first line may name the event. Whatever follows, this is not [DONE] or JSON.
            partial[:-3] = partial[:100].split(b"\n")[0] + b"\ndata: x"

    def _ends_answer(self, event: bytes | bytearray) -> bool:
        """Whether an event is `[DONE]` or an error. The text of an answer may contain either."""
        if b"[DONE]" not in event and b'"error"' not in event:
            return False  # nearly every event, so do not parse it
        data = b"\n".join(_event_field(event, b"data"))
        return data == b"[DONE]" or _event_error(data) is not None

    def error_event(self, error: dict[str, Any]) -> bytes:
        return b"data: " + json.dumps({"error": error}).encode("utf-8") + b"\n\n"


class _MessagesTracker(_EventTracker):
    """For /v1/messages. Its clients send a request again after most types of error."""

    keepalive = _named_event({"type": "ping"})

    def _ends_answer(self, event: bytes | bytearray) -> bool:
        return _event_field(event, b"event")[-1:] in ([b"message_stop"], [b"error"])

    def error_event(self, error: dict[str, Any]) -> bytes:
        kind = "api_error" if error.get("code") == 502 else "invalid_request_error"
        return _named_event(
            {"type": "error", "error": {"type": kind, "message": error["message"]}}
        )


class _ResponsesTracker(_EventTracker):
    """For /v1/responses. Codex needs real events: a comment does not reset its idle timeout.

    It sends a request again after every error code that it does not know, and it cannot read the
    error event of llama-server, which has no name.
    """

    keepalive = _named_event({"type": "keepalive"})

    def _ends_answer(self, event: bytes | bytearray) -> bool:
        name = b"".join(_event_field(event, b"event")[-1:])
        if not name and b'"error"' in event:
            error = _event_error(b"\n".join(_event_field(event, b"data")))
            if error is not None:
                fields = error if isinstance(error, dict) else {}
                code, message = fields.get("code"), fields.get("message")
                status = code if type(code) is int else 500  # a bool is an int
                text = message if isinstance(message, str) else "Upstream error"
                self.unread_error = {"message": f"{status} {text}"}
        return name in (b"response.completed", b"response.incomplete", b"response.failed")

    def error_event(self, error: dict[str, Any]) -> bytes:
        code = "server_error" if error.get("code") == 502 else "invalid_prompt"
        response = {
            "id": "resp_error",
            "object": "response",
            "status": "failed",
            "error": {"code": code, "message": error["message"]},
        }
        return _named_event({"type": "response.failed", "response": response})


def _number(value: Any) -> Any:
    """Return a measured value, or None if it is not a number or cannot be right.

    The upper limit is far beyond any real value; it keeps infinity out of the calculations.
    """
    return value if type(value) in (int, float) and 0 <= value < 1e15 else None


class _TimingsReader(_EventTracker):
    """Finds the last `timings` that llama-server adds to an answer, whatever the endpoint."""

    timings: dict[str, float] | None = None

    def read(self, data: bytes) -> None:
        """Read the timings of a complete answer, or of the data of one event."""
        if b'"timings"' not in data:
            return  # nearly every event, so do not parse it
        try:
            found = json.loads(data)["timings"]
            timings = {name: _number(found[name]) for name in _TIMINGS}
        except (ValueError, KeyError, TypeError, RecursionError):
            return
        if None not in timings.values():
            self.timings = timings

    def _ends_answer(self, event: bytes | bytearray) -> bool:
        self.read(b"\n".join(_event_field(event, b"data")))
        return False  # look at every event, because the last timings count


def _log_timings(timings: dict[str, float], total_seconds: float) -> None:
    prompt = timings["cache_n"] + timings["prompt_n"]
    logger.info(
        "Request finished: generated=%d speed=%.1f tok/s prompt=%d cached=%.0f%% first_token=%.1fs",
        timings["predicted_n"],
        timings["predicted_per_second"],
        prompt,
        100 * timings["cache_n"] / prompt if prompt else 0,
        max(0.0, total_seconds - timings["predicted_ms"] / 1000),
    )


class _SlotsReader:
    """Asks the llama-server of one session what its slots do.

    It takes no lease, so that asking again and again does not keep the GPU running.
    """

    def __init__(self, session: ActiveSession, http_client: httpx.AsyncClient) -> None:
        self.session = session
        self._http_client = http_client
        self._request: asyncio.Task[list[dict[str, Any]] | None] | None = None
        self._finished_at = 0.0
        # Of the last successful request: its time, and the task and token count by busy slot
        self._previous: tuple[float, dict[Any, tuple[Any, Any]]] = (0.0, {})

    async def read(self) -> list[dict[str, Any]] | None:
        """Return the slots, or None if they are unknown. Calls at the same time share a request."""
        if not self.session.tunnel.is_alive:
            return None
        now = asyncio.get_running_loop().time()
        if self._request is None or (
            self._request.done() and now - self._finished_at >= SLOTS_CACHE_SECONDS
        ):
            self._request = asyncio.create_task(self._ask(), name="colab-serve-slots")
        return await asyncio.shield(self._request)

    async def _ask(self) -> list[dict[str, Any]] | None:
        try:
            async with asyncio.timeout(SLOTS_TIMEOUT_SECONDS):
                response = await self._http_client.get(
                    f"{self.session.tunnel.base_url}/slots",
                    # A forwarded request must not get this connection while it is being closed.
                    headers={"Connection": "close"},
                )
            return self._describe(response.json()) if response.status_code == 200 else None
        except Exception as exc:  # the rest of the status is still of use
            logger.debug("Could not read the slots of llama-server: %r", exc)
            return None
        finally:
            self._finished_at = asyncio.get_running_loop().time()

    def _describe(self, slots: Any) -> list[dict[str, Any]] | None:
        """Pick what the status shows. The rest may contain the text of prompts and answers."""
        if not isinstance(slots, list) or not all(isinstance(slot, dict) for slot in slots):
            return None
        now = asyncio.get_running_loop().time()
        before, previous = self._previous
        current: dict[Any, tuple[Any, Any]] = {}
        result = []
        for slot in slots:
            slot_id, task = _number(slot.get("id")), _number(slot.get("id_task"))
            busy = slot.get("is_processing") is True
            token = slot.get("next_token")  # an object, or a list with one
            if isinstance(token, list):
                token = token[0] if token else None
            generated = _number(token.get("n_decoded")) if isinstance(token, dict) else None

            speed = None
            if busy and generated is not None and slot_id is not None and task is not None:
                current[slot_id] = (task, generated)
                old_task, old_generated = previous.get(slot_id, (None, 0))
                # From 0, the time would include the processing of the prompt.
                if task == old_task and 0 < old_generated <= generated and now > before:
                    speed = round((generated - old_generated) / (now - before), 1)
            result.append(
                {
                    "id": slot_id,
                    "busy": busy,
                    "context_tokens": _number(slot.get("n_prompt_tokens")) if busy else None,
                    "cached_tokens": _number(slot.get("n_prompt_tokens_cache")) if busy else None,
                    "processed_tokens": (
                        _number(slot.get("n_prompt_tokens_processed")) if busy else None
                    ),
                    "generated_tokens": generated if busy else None,
                    "tokens_per_second": speed,
                }
            )
        self._previous = (now, current)
        return result


def _describe_failure(relay: asyncio.Task[Response | None]) -> dict[str, Any]:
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
    return error


class _RelayResponse(StreamingResponse):
    """Streams what a relay task puts out, with keepalives while there is nothing.

    `answer` is the upstream response, or None if the client must not wait for it any longer.
    """

    def __init__(
        self,
        relay: asyncio.Task[Response | None],
        cancel_relay: Callable[[], None],
        output: asyncio.Queue[Any],
        keepalive_seconds: float,
        answer: httpx.Response | None,
        events: _EventTracker,
    ) -> None:
        self._relay = relay
        self._cancel_relay = cancel_relay
        self._output = output
        self._keepalive_seconds = keepalive_seconds
        self._answer = answer
        self._events = events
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
        events = self._events
        if self._answer is None:
            yield events.keepalive
        deadline = self._deadline()
        while True:
            try:
                item = await _next_item(self._output, deadline)
            except TimeoutError:
                if events.between_events:
                    yield events.keepalive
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
            if exc is None and events.unread_error is None:
                return
            if not _is_event_stream(self._answer):
                if exc is None or isinstance(exc, HTTPException):
                    return  # the connection was lost, but an event would not fit in here
                raise exc
            if events.answer_ended:
                return
        error = events.unread_error or _describe_failure(self._relay)
        logger.warning("Request failed after its stream had started: %r", error["message"])
        # Without the blank line, the client would read the error as a part of a cut event.
        yield (b"" if events.between_events else b"\n\n") + events.error_event(error)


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

    async def verify_api_key(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> None:
        if not cfg.api_key or x_api_key == cfg.api_key:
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
        timings: _TimingsReader,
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
                        timings.feed(chunk)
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
        timings: _TimingsReader,
    ) -> Response:
        """Forward a request without streaming: return the complete answer."""
        try:
            resp = await http_client.post(
                f"{lease.base_url}{endpoint_path}", json=upstream_payload
            )
            if resp.status_code < 400:
                timings.read(resp.content)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

    async def _read_body(request: Request, required: str) -> dict[str, Any]:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        if not isinstance(payload, dict) or required not in payload:
            raise HTTPException(status_code=400, detail=f"Request body must contain '{required}'")
        return payload

    def _log_request(
        endpoint: str, payload: dict[str, Any], effort: str | None, estimated_ctx: int
    ) -> None:
        logger.info(
            "%s request: model=%s effort=%s min_slot_ctx=%d stream=%s",
            endpoint,
            payload.get("model"),
            effort,
            estimated_ctx,
            bool(payload.get("stream", False)),
        )

    async def _forward_upstream(
        request: Request,
        endpoint_path: str,
        upstream_payload: dict[str, Any],
        estimated_ctx: int,
        events: _EventTracker,
    ) -> Response:
        if (error := too_long_error(upstream_payload, estimated_ctx, cfg)) is not None:
            return JSONResponse(error, status_code=400)

        loop = asyncio.get_running_loop()
        arrived_at = loop.time()
        http_client: httpx.AsyncClient = request.app.state.http_client
        output: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
        reader = _TimingsReader()
        args = (http_client, endpoint_path, upstream_payload, reader)
        stream = upstream_payload.get("stream", False)
        interval = cfg.sse_keepalive_seconds if stream else 0.0

        async def forward(lease: ActiveLease) -> Response | None:
            try:
                if stream:
                    return await _relay_upstream(lease, *args, output)
                return await _post_upstream(lease, *args)
            finally:  # the client may have left after the last event
                if reader.timings is not None:
                    lease.record_timings(reader.timings)
                    _log_timings(reader.timings, loop.time() - arrived_at)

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
        deadline = loop.time() + interval if interval > 0 else None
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
        return _RelayResponse(relay, _cancel_relay, output, interval, answer, events)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        status = manager.get_status()
        active = status["active_session"]
        return {
            "status": "ok",
            "version": __version__,
            "model_id": cfg.model_id,
            "runtime_state": status["state"],
            "startup_phase": status["startup_phase"],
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
        payload = await _read_body(request, "messages")
        upstream_payload, estimated_ctx, resolved_effort = normalize_chat_payload(payload, cfg)
        _log_request("chat.completions", payload, resolved_effort, estimated_ctx)
        return await _forward_upstream(
            request,
            "/v1/chat/completions",
            upstream_payload,
            estimated_ctx,
            _EventTracker(),
        )

    @app.post("/v1/completions", dependencies=[Depends(verify_api_key)])
    async def completions(request: Request) -> Response:
        payload = await _read_body(request, "prompt")
        upstream_payload, estimated_ctx = normalize_completion_payload(payload, cfg)
        return await _forward_upstream(
            request,
            "/v1/completions",
            upstream_payload,
            estimated_ctx,
            _EventTracker(),
        )

    @app.post("/v1/messages", dependencies=[Depends(verify_api_key)])
    async def messages(request: Request) -> Response:
        payload = await _read_body(request, "messages")
        upstream_payload, estimated_ctx, resolved_effort = normalize_messages_payload(payload, cfg)
        _log_request("messages", payload, resolved_effort, estimated_ctx)
        try:
            return await _forward_upstream(
                request,
                "/v1/messages",
                upstream_payload,
                estimated_ctx,
                _MessagesTracker(),
            )
        except HTTPException as exc:
            if exc.status_code == 503:
                # Claude Code would look for a GPU again and again.
                exc.headers = {"x-should-retry": "false"}
            raise

    @app.post("/v1/responses", dependencies=[Depends(verify_api_key)])
    async def responses(request: Request) -> Response:
        payload = await _read_body(request, "input")
        if payload.get("previous_response_id") is not None:
            raise HTTPException(
                status_code=400,
                detail="previous_response_id is not supported: send the whole conversation as input",
            )

        upstream_payload, estimated_ctx, resolved_effort = normalize_responses_payload(payload, cfg)
        _log_request("responses", payload, resolved_effort, estimated_ctx)
        return await _forward_upstream(
            request,
            "/v1/responses",
            upstream_payload,
            estimated_ctx,
            _ResponsesTracker(),
        )

    slots_reader: _SlotsReader | None = None

    @app.get("/admin/status", dependencies=[Depends(verify_api_key)])
    async def admin_status(request: Request) -> dict[str, Any]:
        nonlocal slots_reader
        session, slots = manager.active_session, None
        if session is not None:
            if slots_reader is None or slots_reader.session is not session:
                slots_reader = _SlotsReader(session, request.app.state.http_client)
            slots = await slots_reader.read()
        status = manager.get_status()
        if status["active_session"] is not None:
            # Another session may have started in the meantime.
            status["active_session"]["slots"] = slots if manager.active_session is session else None
        return status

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
