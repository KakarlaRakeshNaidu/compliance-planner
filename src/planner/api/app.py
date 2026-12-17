"""The web app: settings and wiring at startup, a request id on every request.

Run it with the `serve` command. It always starts one worker, because spend
and rate limits are kept in this process.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
import uvicorn
from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, Request, Response

from planner.api.errors import ApiError, error_response, install
from planner.api.routes import router
from planner.api.service import Service, WithoutModels, build_service
from planner.core import logs
from planner.core.config import NoUsableModel
from planner.core.settings import Settings

log = logging.getLogger(__name__)

# A scenario is at most 3,000 characters, so any honest body is far smaller.
# Bigger bodies are refused before they are read.
MAX_BODY_BYTES = 64 * 1024

# A caller's own request id is kept only if it is short and plain.
_CALLER_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def create_app(service: Service | None = None) -> FastAPI:
    """Tests pass a ready service; `serve` lets startup build one from the environment."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            yield
            return
        load_dotenv(find_dotenv(usecwd=True))
        env = dict(os.environ)
        settings = Settings.from_env(env)
        logs.configure(settings.log_level)
        async with httpx.AsyncClient() as client:
            try:
                app.state.service = build_service(settings, env, client)
            except NoUsableModel as error:
                log.error(str(error))
                app.state.service = WithoutModels(str(error))
            log.info("ready", extra={"fields": app.state.service.health()})
            yield

    logs.stamp_request_ids()
    app = FastAPI(title="Compliance Planner", version="0.1.0", lifespan=lifespan)
    if service is not None:
        app.state.service = service
    install(app)
    app.middleware("http")(_request_context)
    app.include_router(router)
    return app


async def _request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    caller_id = request.headers.get("x-request-id", "")
    rid = caller_id if _CALLER_ID.fullmatch(caller_id) else uuid.uuid4().hex
    token = logs.request_id.set(rid)
    started = time.monotonic()
    try:
        if _too_large(request):
            response: Response = error_response(
                ApiError(
                    422,
                    "validation_error",
                    f"request body is larger than {MAX_BODY_BYTES} bytes",
                )
            )
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        log.info(
            "request",
            extra={
                "fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                }
            },
        )
        return response
    finally:
        logs.request_id.reset(token)


def _too_large(request: Request) -> bool:
    length = request.headers.get("content-length", "")
    return length.isdigit() and int(length) > MAX_BODY_BYTES


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True))
    settings = Settings.from_env(dict(os.environ))
    logs.configure(settings.log_level)
    uvicorn.run(
        "planner.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=1,
        log_config=None,
    )
