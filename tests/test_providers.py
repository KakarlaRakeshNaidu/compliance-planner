from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from planner.core.config import ModelEntry
from planner.llm.base import (
    CallRequest,
    ProviderError,
    RateLimited,
    Refused,
    ServerBusy,
    Truncated,
    Unauthorized,
)
from planner.llm.providers import provider_for

CHAT = {
    "id": "chat",
    "api": "openai",
    "base_url": "https://host.example/v1",
    "api_key_env": "KEY",
    "model": "vendor-small",
    "price_per_million_tokens": {"input": 1.0, "output": 2.0},
    "limits": {"requests_per_minute": 60, "tokens_per_minute": 1000},
}
MESSAGES = {**CHAT, "id": "msg", "api": "anthropic"}

Handler = Callable[[httpx.Request], httpx.Response]


def entry(**overrides: object) -> ModelEntry:
    return ModelEntry.model_validate({**CHAT, **overrides})


def request() -> CallRequest:
    return CallRequest(
        system="follow the documents",
        user="what applies here",
        max_output_tokens=256,
        timeout_s=5,
    )


def client_for(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def chat_reply(text: str = "ok", usage: dict | None = None) -> dict:
    body: dict = {
        "model": "vendor-small-0001",
        "choices": [{"message": {"content": text}}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


async def call(model: ModelEntry, handler: Handler, key: str = "k"):  # type: ignore[no-untyped-def]
    async with client_for(handler) as client:
        return await provider_for(model, key, client).complete(request())


@pytest.mark.anyio
async def test_chat_completions_call() -> None:
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["json"] = json.loads(req.content)
        usage = {"prompt_tokens": 120, "completion_tokens": 30}
        return httpx.Response(200, json=chat_reply("a plan", usage))

    result = await call(entry(), handler, key="secret-key")

    assert seen["url"] == "https://host.example/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-key"
    body = seen["json"]
    assert body["model"] == "vendor-small"
    assert set(body) == {"model", "messages", "max_tokens"}
    assert body["max_tokens"] == 256
    assert body["messages"] == [
        {"role": "system", "content": "follow the documents"},
        {"role": "user", "content": "what applies here"},
    ]
    assert "response_format" not in body
    assert result.text == "a plan"
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    assert result.model == "vendor-small-0001"


@pytest.mark.anyio
async def test_configured_params_are_sent_but_cannot_override_the_call() -> None:
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["json"] = json.loads(req.content)
        return httpx.Response(200, json=chat_reply())

    model = entry(params={"reasoning_effort": "low", "model": "sneaky"})
    await call(model, handler)

    assert seen["json"]["reasoning_effort"] == "low"
    assert seen["json"]["model"] == "vendor-small"


@pytest.mark.anyio
async def test_json_mode_only_when_configured() -> None:
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["json"] = json.loads(req.content)
        return httpx.Response(200, json=chat_reply())

    await call(entry(json_mode=True), handler)

    assert seen["json"]["response_format"] == {"type": "json_object"}


@pytest.mark.anyio
async def test_missing_usage_is_reported_as_unknown() -> None:
    result = await call(entry(), lambda req: httpx.Response(200, json=chat_reply()))

    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.text == "ok"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"choices": [{"message": {"content": None}}]},
        ["not", "a", "dict"],
    ],
)
async def test_empty_reply_is_a_provider_error(body: object) -> None:
    with pytest.raises(ProviderError):
        await call(entry(), lambda req: httpx.Response(200, json=body))


@pytest.mark.anyio
async def test_unreadable_body_is_a_provider_error() -> None:
    with pytest.raises(ProviderError):
        await call(
            entry(), lambda req: httpx.Response(200, text="<html>gateway</html>")
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "expected", "retryable"),
    [
        (401, Unauthorized, False),
        (403, Unauthorized, False),
        (429, RateLimited, True),
        (500, ServerBusy, True),
        (503, ServerBusy, True),
        (400, ProviderError, False),
    ],
)
async def test_status_codes_map_to_typed_errors(
    status: int, expected: type[ProviderError], retryable: bool
) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "nope"}})

    with pytest.raises(expected) as caught:
        await call(entry(), handler)

    assert caught.value.retryable is retryable


@pytest.mark.anyio
async def test_retry_after_is_passed_through() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "7"}, text="slow down")

    with pytest.raises(RateLimited) as caught:
        await call(entry(), handler)

    assert caught.value.retry_after_s == pytest.approx(7)
    assert caught.value.daily is False


@pytest.mark.anyio
async def test_daily_quota_message_is_marked() -> None:
    message = "Rate limit reached for model on tokens per day (TPD): Limit 200000"

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": message}})

    with pytest.raises(RateLimited) as caught:
        await call(entry(), handler)

    assert caught.value.daily is True


@pytest.mark.anyio
async def test_messages_api_call() -> None:
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["headers"] = req.headers
        seen["json"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "model": "vendor-big-2",
                "content": [
                    {"type": "thinking", "thinking": "hidden"},
                    {"type": "text", "text": "a plan"},
                ],
                "usage": {"input_tokens": 11, "output_tokens": 5},
            },
        )

    result = await call(ModelEntry.model_validate(MESSAGES), handler, key="k2")

    assert seen["url"] == "https://host.example/v1/messages"
    assert seen["headers"]["x-api-key"] == "k2"
    assert seen["headers"]["anthropic-version"]
    assert "authorization" not in seen["headers"]
    # The Messages API requires max_tokens and takes the system prompt on its own.
    body = seen["json"]
    assert body["max_tokens"] == 256
    assert body["system"] == "follow the documents"
    assert body["messages"] == [{"role": "user", "content": "what applies here"}]
    assert result.text == "a plan"
    assert (result.input_tokens, result.output_tokens) == (11, 5)
    assert result.model == "vendor-big-2"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "base_url",
    [
        "https://host.example",
        "https://host.example/",
        "https://host.example/v1",
        "https://host.example/v1/",
    ],
)
async def test_messages_url_with_or_without_v1(base_url: str) -> None:
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

    await call(ModelEntry.model_validate({**MESSAGES, "base_url": base_url}), handler)

    assert seen["url"] == "https://host.example/v1/messages"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://host.example/v1", "https://host.example/v1/chat/completions"),
        ("https://host.example/v1/", "https://host.example/v1/chat/completions"),
        (
            "https://other.example/v1beta/openai/",
            "https://other.example/v1beta/openai/chat/completions",
        ),
    ],
)
async def test_chat_url_keeps_the_configured_path(base_url: str, expected: str) -> None:
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        return httpx.Response(200, json=chat_reply())

    await call(entry(base_url=base_url), handler)

    assert seen["url"] == expected


@pytest.mark.anyio
async def test_connection_failure_is_retryable() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=req)

    with pytest.raises(ProviderError) as caught:
        await call(entry(), handler)

    assert caught.value.retryable is True
    assert caught.value.timed_out is False


@pytest.mark.anyio
async def test_timeout_is_reported_as_a_timeout() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=req)

    with pytest.raises(ProviderError) as caught:
        await call(entry(), handler)

    assert caught.value.timed_out is True
    assert caught.value.retryable is True


@pytest.mark.anyio
async def test_error_message_never_contains_the_key() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key secret-key"}})

    with pytest.raises(Unauthorized) as caught:
        await call(entry(), handler, key="secret-key")

    assert "secret-key" not in str(caught.value)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("handler", "may_have_run"),
    [
        (lambda req: httpx.Response(429, text="slow down"), False),
        (lambda req: httpx.Response(401, text="bad key"), False),
        (lambda req: httpx.Response(400, text="bad request"), False),
        (lambda req: httpx.Response(503, text="busy"), True),
        (lambda req: httpx.Response(200, text="not json"), True),
        (lambda req: httpx.Response(200, json={"choices": []}), True),
    ],
)
async def test_failures_say_whether_the_provider_may_have_billed(
    handler: Handler, may_have_run: bool
) -> None:
    with pytest.raises(ProviderError) as caught:
        await call(entry(), handler)

    assert caught.value.may_have_run is may_have_run


@pytest.mark.anyio
async def test_a_timeout_may_have_been_billed_but_a_refused_connection_was_not() -> (
    None
):
    def timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    def refused(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(ProviderError) as slow:
        await call(entry(), timeout)
    with pytest.raises(ProviderError) as down:
        await call(entry(), refused)

    assert slow.value.may_have_run is True
    assert down.value.may_have_run is False


@pytest.mark.anyio
async def test_error_message_hides_account_ids() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        text = "Rate limit reached in organization org_01abcXYZ on tokens per day"
        return httpx.Response(429, json={"error": {"message": text}})

    with pytest.raises(ProviderError) as caught:
        await call(entry(), handler)

    assert "org_01abcXYZ" not in str(caught.value)
    assert "organization org_***" in str(caught.value)


@pytest.mark.anyio
async def test_a_reply_cut_off_at_the_output_cap_is_truncated() -> None:
    # A reasoning model spent the cap thinking; the answer stops mid-JSON.
    body = chat_reply('{\n  "plan": [\n    {\n      "step": "')
    body["choices"][0]["finish_reason"] = "length"
    with pytest.raises(Truncated) as caught:
        await call(entry(), lambda req: httpx.Response(200, json=body))
    assert "output cap of 256 tokens" in str(caught.value)
    assert caught.value.may_have_run and not caught.value.retryable


@pytest.mark.anyio
async def test_a_messages_reply_stopped_at_max_tokens_is_truncated() -> None:
    body = {
        "content": [{"type": "text", "text": '{"plan": ['}],
        "stop_reason": "max_tokens",
    }
    with pytest.raises(Truncated):
        await call(
            ModelEntry.model_validate(MESSAGES),
            lambda req: httpx.Response(200, json=body),
        )


# --- models that refuse what others need ------------------------------------


def refusing(bodies: list[dict[str, object]], refuse):  # type: ignore[no-untyped-def]
    """A server that answers 400 with `refuse(body)`, or a good reply if None."""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        bodies.append(body)
        problem = refuse(body)
        if problem is not None:
            return httpx.Response(400, json={"error": {"message": problem}})
        if req.url.path.endswith("/messages"):
            text = [{"type": "text", "text": "a plan"}]
            return httpx.Response(200, json={"content": text, "model": "m"})
        return httpx.Response(200, json=chat_reply("a plan", {}))

    return handler


@pytest.mark.anyio
async def test_a_model_that_wants_max_completion_tokens_gets_it() -> None:
    bodies: list[dict[str, object]] = []

    def refuse(body: dict[str, object]) -> str | None:
        if "max_tokens" in body:
            return (
                "Unsupported parameter: 'max_tokens' is not supported with this "
                "model. Use 'max_completion_tokens' instead."
            )
        return None

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(refusing(bodies, refuse))
    ) as client:
        provider = provider_for(entry(), "test-key", client)
        assert (await provider.complete(request())).text == "a plan"
        assert (await provider.complete(request())).text == "a plan"

    # Learned once: the second call is right the first time.
    assert ["max_tokens" in body for body in bodies] == [True, False, False]
    assert bodies[-1]["max_completion_tokens"] == 256


@pytest.mark.anyio
@pytest.mark.parametrize("api", ["openai", "anthropic"])
async def test_a_smaller_output_limit_is_read_from_the_refusal(api: str) -> None:
    bodies: list[dict[str, object]] = []

    def refuse(body: dict[str, object]) -> str | None:
        if body["max_tokens"] > 4096:  # type: ignore[operator]
            return "max_tokens: 8000 > 4096, the maximum for this model"
        return None

    big = CallRequest("s", "u", max_output_tokens=8000, timeout_s=5)
    model = entry().model_copy(update={"api": api})
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(refusing(bodies, refuse))
    ) as client:
        provider = provider_for(model, "test-key", client)
        for _ in range(2):
            assert (await provider.complete(big)).text == "a plan"

    assert [body["max_tokens"] for body in bodies] == [8000, 4096, 4096]


@pytest.mark.anyio
async def test_any_other_refusal_is_reported_not_retried() -> None:
    bodies: list[dict[str, object]] = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(refusing(bodies, lambda _: "unknown model"))
    ) as client:
        with pytest.raises(Refused, match="unknown model"):
            await provider_for(entry(), "test-key", client).complete(request())
    assert len(bodies) == 1
