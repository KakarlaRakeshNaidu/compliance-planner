from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from compliance_planner_client import (
    AsyncPlannerClient,
    BudgetExceeded,
    PlannerClient,
    PlanResponse,
    RateLimited,
    ServerError,
    Timeout,
    ValidationError,
)

ANSWER = {
    "plan": [
        {
            "step": "Take the undertaking",
            "why": "12 requires it",
            "citations": [
                {
                    "document": "12.pdf",
                    "page": 2,
                    "quote": "shall take an undertaking from such clients",
                }
            ],
        }
    ],
    "not_allowed": [],
    "open_questions": [
        {"question": "Which Python version?", "why_unclear": "not covered"}
    ],
    "usage": {
        "cost_usd": 0.0012,
        "input_tokens": 3000,
        "output_tokens": 900,
        "latency_ms": 2400,
        "models": [{"step": "draft", "model": "small-fast"}],
    },
    # A field this client does not know yet.
    "trace": {"anything": True},
}

Reply = httpx.Response | Exception


def error(
    status: int, kind: str, message: str = "no", **headers: str
) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"type": kind, "message": message}},
        headers={"x-request-id": "rid-1", **headers},
    )


def ok() -> httpx.Response:
    return httpx.Response(200, json=ANSWER)


class Server:
    """Replies from a script, then repeats its last entry; records every request."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def sync_client(server: Server, slept: list[float], **options: object) -> PlannerClient:
    return PlannerClient(
        "http://planner",
        transport=httpx.MockTransport(server),
        sleep=slept.append,
        **options,
    )  # type: ignore[arg-type]


def test_a_plan_comes_back_typed_and_the_request_is_clean() -> None:
    server, slept = Server(ok()), []
    with sync_client(server, slept) as client:
        answer = client.plan("A broker wants static IP access.", max_cost_usd=0.02)

    assert isinstance(answer, PlanResponse)
    assert answer.plan[0].citations[0].page == 2
    assert answer.usage.models[0].model == "small-fast"
    sent = server.requests[0]
    assert sent.url.path == "/v1/plan"
    assert json.loads(sent.content) == {
        "scenario": "A broker wants static IP access.",
        "max_cost_usd": 0.02,
    }
    assert len(sent.headers["x-request-id"]) == 32

    with sync_client(Server(ok()), slept) as client:
        client.plan("x")
    assert slept == []


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        (error(422, "validation_error"), ValidationError),
        (error(402, "budget_exceeded"), BudgetExceeded),
        (error(503, "total_budget_exhausted"), BudgetExceeded),
        (error(500, "internal_error"), ServerError),
        (error(404, "not_found"), ServerError),
    ],
)
def test_errors_that_retrying_cannot_fix_raise_at_once(
    reply: httpx.Response, kind: type
) -> None:
    server, slept = Server(reply, ok()), []
    with sync_client(server, slept) as client, pytest.raises(kind) as caught:
        client.plan("x")

    assert len(server.requests) == 1 and slept == []
    assert caught.value.status == reply.status_code
    assert caught.value.request_id == "rid-1"
    assert caught.value.type == reply.json()["error"]["type"]


def test_rate_limited_waits_as_told_and_keeps_the_request_id() -> None:
    server, slept = Server(error(429, "rate_limited", **{"retry-after": "2"}), ok()), []
    with sync_client(server, slept) as client:
        client.plan("x", request_id="mine-7")

    assert slept == [2.0]
    assert [r.headers["x-request-id"] for r in server.requests] == ["mine-7", "mine-7"]


def test_busy_service_is_retried_twice_with_doubling_waits_then_raises() -> None:
    server, slept = Server(error(504, "timeout")), []
    with sync_client(server, slept) as client, pytest.raises(Timeout):
        client.plan("x")
    assert len(server.requests) == 3 and slept == [0.5, 1.0]

    server, slept = (
        Server(error(503, "all_providers_failed"), error(503, "no_documents"), ok()),
        [],
    )
    with sync_client(server, slept) as client:
        assert client.plan("x").plan
    assert slept == [0.5, 1.0]


def test_a_long_retry_after_raises_instead_of_waiting() -> None:
    server, slept = (
        Server(error(429, "rate_limited", **{"retry-after": "3600"}), ok()),
        [],
    )
    with sync_client(server, slept) as client, pytest.raises(RateLimited) as caught:
        client.plan("x")
    assert (
        caught.value.retry_after_s == 3600 and slept == [] and len(server.requests) == 1
    )


def test_a_request_never_sent_is_retried_but_one_left_waiting_is_not() -> None:
    refused = httpx.ConnectError("refused")
    server, slept = Server(refused, ok()), []
    with sync_client(server, slept) as client:
        assert client.plan("x").plan
    assert len(server.requests) == 2

    server, slept = Server(refused), []
    with sync_client(server, slept) as client, pytest.raises(ServerError) as caught:
        client.plan("x")
    assert caught.value.type == "connection_error" and len(server.requests) == 3

    # The request went out; the service may be working (and paying) on it.
    server, slept = Server(httpx.ReadTimeout("slow"), ok()), []
    with sync_client(server, slept) as client, pytest.raises(Timeout) as caught:
        client.plan("x")
    assert caught.value.type == "client_timeout" and len(server.requests) == 1


def test_bad_input_is_refused_before_any_request() -> None:
    server, slept = Server(ok()), []
    with sync_client(server, slept) as client:
        with pytest.raises(ValidationError):
            client.plan("")
        with pytest.raises(ValidationError):
            client.plan("x", max_cost_usd=0)
    assert server.requests == []


def test_an_error_without_a_json_body_is_still_typed() -> None:
    server, slept = Server(httpx.Response(502, text="bad gateway")), []
    with sync_client(server, slept) as client, pytest.raises(ServerError) as caught:
        client.plan("x")
    assert caught.value.type == "unknown" and "bad gateway" in caught.value.message


def test_retries_can_be_turned_off() -> None:
    server, slept = Server(error(503, "all_providers_failed"), ok()), []
    with (
        sync_client(server, slept, max_retries=0) as client,
        pytest.raises(ServerError),
    ):
        client.plan("x")
    assert len(server.requests) == 1


def async_client(
    server: Callable[[httpx.Request], httpx.Response], slept: list[float]
) -> AsyncPlannerClient:
    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    return AsyncPlannerClient(
        "http://planner", transport=httpx.MockTransport(server), sleep=sleep
    )


@pytest.mark.anyio
async def test_the_async_client_follows_the_same_rules() -> None:
    server, slept = Server(error(429, "rate_limited", **{"retry-after": "1"}), ok()), []
    async with async_client(server, slept) as client:
        answer = await client.plan("x")
    assert answer.open_questions[0].question == "Which Python version?"
    assert slept == [1.0] and len(server.requests) == 2

    server, slept = Server(error(422, "validation_error"), ok()), []
    async with async_client(server, slept) as client:
        with pytest.raises(ValidationError):
            await client.plan("x")
    assert len(server.requests) == 1

    server, slept = Server(httpx.ConnectError("refused"), ok()), []
    async with async_client(server, slept) as client:
        assert (await client.plan("x")).plan
    assert slept == [0.5]


def test_health_returns_the_service_status() -> None:
    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    with PlannerClient(
        "http://planner", transport=httpx.MockTransport(server)
    ) as client:
        assert client.health() == {"status": "ok"}
