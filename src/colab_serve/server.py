"""FastAPI OpenAI-compatible proxy server backed by ColabRuntimeManager."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from colab_serve import __version__
from colab_serve.colab_driver import (
    AuthRequiredError,
    ColabCLIBackend,
    ColabDriverError,
    RuntimeBackend,
)
from colab_serve.config import Settings
from colab_serve.models import (
    build_public_models,
    normalize_chat_payload,
    normalize_completion_payload,
)
from colab_serve.scheduler import ActiveLease, ColabRuntimeManager

logger = logging.getLogger(__name__)


class PrewarmRequest(BaseModel):
    agents: int = Field(default=1, ge=1, le=32)
    context: int = Field(default=65536, ge=1024, le=1048576)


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
        description="Scale-to-zero OpenAI-compatible LLM server on Google Colab GPUs with automatic L4/A100/G4 scaling.",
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

    async def _forward_upstream(
        request: Request,
        endpoint_path: str,
        upstream_payload: dict[str, Any],
        estimated_ctx: int,
    ) -> Response:
        http_client: httpx.AsyncClient = request.app.state.http_client
        is_stream = bool(upstream_payload.get("stream", False))

        try:
            lease: ActiveLease = await manager.acquire(estimated_ctx=estimated_ctx)
        except AuthRequiredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ColabDriverError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        url = f"{lease.base_url}{endpoint_path}"

        if not is_stream:
            try:
                resp = await http_client.post(url, json=upstream_payload)
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"),
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc
            finally:
                await lease.release()

        try:
            upstream_cm = http_client.stream("POST", url, json=upstream_payload)
            upstream_resp = await upstream_cm.__aenter__()
        except Exception as exc:
            await lease.release()
            raise HTTPException(status_code=502, detail=f"Upstream stream error: {exc}") from exc

        if upstream_resp.status_code >= 400:
            try:
                body = await upstream_resp.aread()
                return Response(
                    content=body,
                    status_code=upstream_resp.status_code,
                    media_type=upstream_resp.headers.get("content-type", "application/json"),
                )
            finally:
                await upstream_cm.__aexit__(None, None, None)
                await lease.release()

        async def _sse_generator() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_raw():
                    if chunk:
                        yield chunk
            except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
                logger.warning("Upstream stream closed prematurely: %s", exc)
            finally:
                await upstream_cm.__aexit__(None, None, None)
                await lease.release()

        return StreamingResponse(
            _sse_generator(),
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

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
        try:
            status = await manager.prewarm(agents=body.agents, context=body.context)
            return JSONResponse(status)
        except ColabDriverError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/admin/shutdown", dependencies=[Depends(verify_api_key)])
    async def admin_shutdown() -> dict[str, Any]:
        await manager.shutdown(reason="manual_admin_shutdown")
        manager.start_background_tasks()
        return {"ok": True, "status": manager.get_status()}

    return app
