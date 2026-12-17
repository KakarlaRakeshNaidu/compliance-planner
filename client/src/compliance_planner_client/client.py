"""Sync and async clients for the Compliance Planner API.

Retries: at most `max_retries` (default 2) more attempts, and only when trying
again cannot spend money twice or change the answer's meaning:
  - 429 rate_limited, 503 (except total_budget_exhausted) and 504 timeout;
  - a connection that could not be opened, so the request was never sent.
Retry-After is honoured; without it the wait doubles from 0.5 s. A 402 or 422
is never retried: the same request would fail again, and a retried POST that
did run would be paid for twice. For the same reason the client does not retry
when it stops waiting for a reply it already sent.

Every attempt of one call sends the same X-Request-ID, so the server's logs
show the retries together.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pydantic

from compliance_planner_client.errors import (
    BudgetExceeded,
    PlannerError,
    RateLimited,
    ServerError,
    Timeout,
    ValidationError,
)
from compliance_planner_client.models import ErrorBody, PlanRequest, PlanResponse

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
# The service gives a request 180 s by default; a little more lets its own 504 arrive.
DEFAULT_TIMEOUT_S = 210.0
DEFAULT_MAX_RETRIES = 2
BASE_DELAY_S = 0.5
# A longer Retry-After means the quota is gone for a while: raise, don't wait.
MAX_RETRY_AFTER_S = 60.0

_RETRY_STATUSES = frozenset({429, 503, 504})
# Waiting cannot refill the service's total budget.
_FINAL_TYPES = frozenset({"total_budget_exhausted"})


class _Policy:
    def __init__(
        self, max_retries: int, base_delay_s: float, max_retry_after_s: float
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.max_retry_after_s = max_retry_after_s

    def delay(self, attempt: int, error: PlannerError) -> float | None:
        """Seconds to wait before trying again, or None to raise the error."""
        if attempt >= self.max_retries or not _retryable(error):
            return None
        if isinstance(error, RateLimited) and error.retry_after_s is not None:
            if error.retry_after_s > self.max_retry_after_s:
                return None
            return error.retry_after_s
        return self.base_delay_s * 2**attempt


def _retryable(error: PlannerError) -> bool:
    if error.type == "connection_error":
        return True
    return error.status in _RETRY_STATUSES and error.type not in _FINAL_TYPES


def error_from(response: httpx.Response) -> PlannerError:
    """The typed exception for an error response."""
    request_id = response.headers.get("x-request-id")
    try:
        detail = ErrorBody.model_validate(response.json()).error
        kind, message = detail.type, detail.message
    except (ValueError, pydantic.ValidationError):
        kind, message = "unknown", response.text[:200] or response.reason_phrase
    status = response.status_code
    fields: dict[str, Any] = {"status": status, "type": kind, "request_id": request_id}
    if status == 422:
        return ValidationError(message, **fields)
    if status == 402 or kind == "total_budget_exhausted":
        return BudgetExceeded(message, **fields)
    if status == 429:
        return RateLimited(message, retry_after_s=_retry_after(response), **fields)
    if status == 504:
        return Timeout(message, **fields)
    return ServerError(message, **fields)


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    try:
        return max(float(raw), 0.0) if raw is not None else None
    except ValueError:
        return None


def _transport_error(error: httpx.TransportError, request_id: str) -> PlannerError:
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
        # Never sent, so trying again is safe.
        return ServerError(
            f"could not connect: {error}",
            type="connection_error",
            request_id=request_id,
        )
    if isinstance(error, httpx.TimeoutException):
        return Timeout(
            f"no reply in time: {error}", type="client_timeout", request_id=request_id
        )
    # Sent, then the connection broke: the request may have run.
    return ServerError(
        f"connection broke: {error}", type="connection_broken", request_id=request_id
    )


def _request(scenario: str, max_cost_usd: float | None) -> dict[str, Any]:
    try:
        body = PlanRequest(scenario=scenario, max_cost_usd=max_cost_usd)
    except pydantic.ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ValidationError(
            f"{where}: {first['msg']}", type="validation_error"
        ) from error
    return body.model_dump(exclude_none=True)


def _headers(request_id: str | None) -> dict[str, str]:
    return {"X-Request-ID": request_id or uuid.uuid4().hex}


class PlannerClient:
    """Blocking client. Use as a context manager, or call close()."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url, timeout=timeout_s, transport=transport
        )
        self._policy = _Policy(max_retries, BASE_DELAY_S, MAX_RETRY_AFTER_S)
        self._sleep = sleep

    def plan(
        self,
        scenario: str,
        max_cost_usd: float | None = None,
        *,
        request_id: str | None = None,
    ) -> PlanResponse:
        body = _request(scenario, max_cost_usd)
        headers = _headers(request_id)
        attempt = 0
        while True:
            try:
                response = self._http.post("/v1/plan", json=body, headers=headers)
            except httpx.TransportError as exc:
                error = _transport_error(exc, headers["X-Request-ID"])
            else:
                if response.status_code == 200:
                    return PlanResponse.model_validate(response.json())
                error = error_from(response)
            wait = self._policy.delay(attempt, error)
            if wait is None:
                raise error
            self._sleep(wait)
            attempt += 1

    def health(self) -> dict[str, Any]:
        response = self._http.get("/healthz")
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> PlannerClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncPlannerClient:
    """Asyncio client with the same calls and the same retry rules."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url, timeout=timeout_s, transport=transport
        )
        self._policy = _Policy(max_retries, BASE_DELAY_S, MAX_RETRY_AFTER_S)
        self._sleep = sleep

    async def plan(
        self,
        scenario: str,
        max_cost_usd: float | None = None,
        *,
        request_id: str | None = None,
    ) -> PlanResponse:
        body = _request(scenario, max_cost_usd)
        headers = _headers(request_id)
        attempt = 0
        while True:
            try:
                response = await self._http.post("/v1/plan", json=body, headers=headers)
            except httpx.TransportError as exc:
                error = _transport_error(exc, headers["X-Request-ID"])
            else:
                if response.status_code == 200:
                    return PlanResponse.model_validate(response.json())
                error = error_from(response)
            wait = self._policy.delay(attempt, error)
            if wait is None:
                raise error
            await self._sleep(wait)
            attempt += 1

    async def health(self) -> dict[str, Any]:
        response = await self._http.get("/healthz")
        response.raise_for_status()
        return response.json()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncPlannerClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
