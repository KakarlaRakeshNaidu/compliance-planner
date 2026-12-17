"""What every provider adapter takes, returns and raises.

The router only ever sees these types, so it treats both API shapes the same.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

# How much of a provider's error text to keep. Enough to see why, never a dump.
MESSAGE_LIMIT = 200
# A step is never asked to answer in less; it could only be cut off.
MIN_OUTPUT_TOKENS = 1200
# Account ids some providers put in error text; reports and logs never need them.
_ACCOUNT_ID = re.compile(r"\b(org|user|proj|project)_[A-Za-z0-9]+")


@dataclass(frozen=True)
class CallRequest:
    system: str
    user: str
    max_output_tokens: int
    timeout_s: float


@dataclass(frozen=True)
class CallResult:
    text: str
    # The model name the provider says answered, which can differ from the alias asked for.
    model: str
    # None when the provider did not report usage; the ledger keeps its estimate then.
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class StepPrompt:
    """What a pipeline step asks, before a model is chosen."""

    system: str
    user: str
    max_output_tokens: int


@dataclass(frozen=True)
class StepResult:
    """A step's answer and what it took."""

    text: str
    # The configured model id that answered (after any fallback).
    model_id: str
    provider_model: str
    input_tokens: int
    output_tokens: int
    # Everything this step paid, failed attempts included.
    cost_usd: float
    latency_ms: int
    # Part of latency_ms spent waiting for the model's own per-minute window.
    # Evaluation leaves it out: it measures the free tier, not the model.
    queued_ms: int = 0
    cached: bool = False


class ProviderError(Exception):
    """A call that did not produce an answer.

    retryable says whether trying the same model again could help.
    may_have_run says whether the provider may have done (and billed) the work,
    so the ledger knows whether to charge the attempt.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        timed_out: bool = False,
        may_have_run: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.timed_out = timed_out
        self.may_have_run = may_have_run


class Unauthorized(ProviderError):
    """Bad or missing key: retrying cannot help, another model might."""


class Refused(ProviderError):
    """The provider did not accept the request itself (HTTP 400 or 422)."""


class RateLimited(ProviderError):
    def __init__(
        self, message: str, *, retry_after_s: float | None, daily: bool
    ) -> None:
        super().__init__(message, retryable=True)
        self.retry_after_s = retry_after_s
        # A daily quota will not come back in seconds, so the router stops retrying.
        self.daily = daily


class ServerBusy(ProviderError):
    def __init__(self, message: str, *, retry_after_s: float | None) -> None:
        # A 5xx can arrive after the model already ran, so count it as billed.
        super().__init__(message, retryable=True, may_have_run=True)
        self.retry_after_s = retry_after_s


class Truncated(ProviderError):
    """The reply stopped at the output cap, so whatever text came back is cut off.

    Reasoning models count their thinking against the cap too. The same call
    would stop at the same place, so only another model can help.
    """

    def __init__(self, max_output_tokens: int) -> None:
        super().__init__(
            f"reply stopped at the output cap of {max_output_tokens} tokens",
            may_have_run=True,
        )


class Provider(Protocol):
    async def complete(self, request: CallRequest) -> CallResult: ...


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
    secret: str,
) -> dict[str, Any]:
    """POST a JSON body and return the JSON reply, or raise a typed error."""
    try:
        response = await client.post(url, headers=headers, json=body, timeout=timeout_s)
    except httpx.TimeoutException as exc:
        raise ProviderError(
            "provider timed out", retryable=True, timed_out=True, may_have_run=True
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(
            f"could not reach provider: {type(exc).__name__}", retryable=True
        ) from exc

    if response.status_code >= 400:
        raise _status_error(response, secret)

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(
            "provider reply is not JSON", retryable=True, may_have_run=True
        ) from exc
    if not isinstance(data, dict):
        raise ProviderError(
            "provider reply is not a JSON object", retryable=True, may_have_run=True
        )
    return data


def _status_error(response: httpx.Response, secret: str) -> ProviderError:
    status = response.status_code
    detail = _ACCOUNT_ID.sub(r"\1_***", _error_text(response))
    if secret:
        detail = detail.replace(secret, "***")
    message = f"provider returned {status}: {detail}"
    retry_after = _retry_after(response)

    if status in (401, 403):
        return Unauthorized(message)
    if status == 429:
        return RateLimited(message, retry_after_s=retry_after, daily=_is_daily(detail))
    if status >= 500:
        return ServerBusy(message, retry_after_s=retry_after)
    if status in (400, 422):
        return Refused(message)
    return ProviderError(message)


def smaller_output_cap(error: Refused, asked: int) -> int | None:
    """The output limit a refusal names, e.g. "max_tokens: 8000 > 4096".

    A model entry need not say how much its model can write, so the provider's
    own message is what tells us.
    """
    if not re.search(r"max_(completion_|output_)?tokens", str(error)):
        return None
    text = re.sub(r"(?<=\d),(?=\d)", "", str(error).split(":", 1)[1])
    named = [int(n) for n in re.findall(r"\d+", text)]
    return max((n for n in named if MIN_OUTPUT_TOKENS <= n < asked), default=None)


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:MESSAGE_LIMIT]
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"][:MESSAGE_LIMIT]
    return str(data)[:MESSAGE_LIMIT]


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(float(raw), 0.0)
    except ValueError:
        # An HTTP-date form is rare enough here that exponential backoff covers it.
        return None


def _is_daily(detail: str) -> bool:
    text = detail.lower()
    return "per day" in text or "daily" in text or "(rpd)" in text or "(tpd)" in text


def usage_count(usage: object, key: str) -> int | None:
    """One token count from a usage block, or None when it is missing or odd."""
    if not isinstance(usage, dict):
        return None
    value = usage.get(key)
    return value if isinstance(value, int) and value >= 0 else None
