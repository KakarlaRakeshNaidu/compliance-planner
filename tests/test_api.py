from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import yaml
from fakes import FakeClock, ScriptedProvider, model_entry, ok, routing, write_pdf

from planner.api.app import MAX_BODY_BYTES, create_app
from planner.api.schemas import MAX_SCENARIO_CHARS
from planner.api.service import WithoutModels, Service
from planner.core.logs import JsonFormatter
from planner.core.settings import Settings
from planner.core.steps import Prompts, analyze_prompt
from planner.docs.ingest import build_index
from planner.llm.base import (
    MIN_OUTPUT_TOKENS,
    CallRequest,
    CallResult,
    RateLimited,
    ServerBusy,
)
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import Router, estimate_tokens

PROMPTS = Path(__file__).parents[1] / "prompts"
DOC = "01_rules.pdf"
RULE = "The broker shall obtain an undertaking from every tech-savvy client"
SCENARIO = "A broker wants to give static IP access to a tech-savvy client."
ANALYSIS = json.dumps({"topics": []})
ANSWER = json.dumps(
    {
        "plan": [{"step": "Obtain an undertaking from every client", "rules": [1]}],
        "not_allowed": [],
        "open_questions": [],
    }
)


def build_corpus(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    write_pdf(
        raw / DOC, [f"1.\n{RULE}\n2.\nStatic IP access is given only afterwards."]
    )
    registry = tmp_path / "documents.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "documents": [
                    {
                        "file": DOC,
                        "issuer": "NSE",
                        "title": "rules",
                        "dated": "2026-01-01",
                        "status": "in_force",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    index = tmp_path / "corpus.sqlite"
    build_index(raw, registry, index, "", lambda name: None)
    return index


class Stack:
    """The real service, app and pipeline, with scripted providers per step."""

    def __init__(
        self,
        index: Path,
        *,
        analyze: list | None = None,  # type: ignore[type-arg]
        draft: list | None = None,  # type: ignore[type-arg]
        repair: list | None = None,  # type: ignore[type-arg]
        total_usd: float = 10.0,
        per_request_usd: float = 0.05,
        timeout_s: float = 60.0,
    ) -> None:
        self.clock = FakeClock()
        self.providers = {
            "a": ScriptedProvider(analyze or [ok(ANALYSIS)], clock=self.clock),
            "d": ScriptedProvider(draft or [ok(ANSWER)], clock=self.clock),
            "r": ScriptedProvider(repair or [ok("unused")], clock=self.clock),
        }
        entries = [model_entry(name, provider=f"p-{name}") for name in self.providers]
        chains = {"analyze": ["a"], "draft": ["d"], "repair": ["r"]}
        self.routing = routing(entries, chains)
        self.ledger = Ledger(total_budget_usd=total_usd)
        self.settings = Settings(
            index_path=index,
            per_request_max_usd=per_request_usd,
            total_budget_usd=total_usd,
            request_timeout_s=timeout_s,
            draft_context_tokens=2000,
        )
        router = Router(
            self.routing,
            self.providers,  # type: ignore[arg-type]
            self.ledger,
            Limiter(clock=self.clock, sleep=self.clock.sleep),
            clock=self.clock,
            sleep=self.clock.sleep,
            rng=lambda: 0.0,
            max_retries=0,
        )
        self.service = Service(
            self.settings,
            self.routing,
            router,
            self.ledger,
            Prompts.load(PROMPTS),
            None,
            clock=self.clock,
        )

    def calls(self, name: str) -> int:
        return len(self.providers[name].calls)


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return build_corpus(tmp_path)


async def client_for(stack: Stack) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(
        app=create_app(stack.service), raise_app_exceptions=False
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def post(stack: Stack, body: object, **kwargs: object) -> httpx.Response:
    async for client in client_for(stack):
        return await client.post("/v1/plan", json=body, **kwargs)  # type: ignore[arg-type]
    raise AssertionError("no client")


def error_of(response: httpx.Response) -> tuple[int, str]:
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"type", "message"}
    return response.status_code, body["error"]["type"]


@pytest.mark.anyio
async def test_a_plan_has_the_brief_shape_and_a_request_id(index: Path) -> None:
    stack = Stack(index)

    response = await post(stack, {"scenario": SCENARIO})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"plan", "not_allowed", "open_questions", "usage"}
    assert body["plan"][0]["citations"][0] == {
        "document": DOC,
        "page": 1,
        "quote": RULE,
    }
    usage = body["usage"]
    assert set(usage) == {
        "cost_usd",
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "models",
    }
    assert usage["models"] == [
        {"step": "analyze", "model": "a"},
        {"step": "draft", "model": "d"},
    ]
    assert usage["cost_usd"] == pytest.approx(stack.ledger.spent_usd)
    assert len(response.headers["x-request-id"]) == 32


@pytest.mark.anyio
async def test_a_plain_caller_request_id_is_kept(index: Path) -> None:
    stack = Stack(index)
    kept = await post(stack, {"scenario": SCENARIO}, headers={"X-Request-ID": "abc-1"})
    replaced = await post(
        stack, {"scenario": SCENARIO}, headers={"X-Request-ID": "bad id\n"}
    )
    assert kept.headers["x-request-id"] == "abc-1"
    assert replaced.headers["x-request-id"] != "bad id\n"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        {"scenario": ""},
        {"scenario": "x" * (MAX_SCENARIO_CHARS + 1)},
        {"scenario": SCENARIO, "max_cost_usd": 0},
        {"scenario": SCENARIO, "max_cost_usd": -1},
        {"scenario": SCENARIO, "extra": 1},
        {},
        ["not", "an", "object"],
    ],
)
async def test_bad_bodies_are_422_and_spend_nothing(index: Path, body: object) -> None:
    stack = Stack(index)
    response = await post(stack, body)
    assert error_of(response) == (422, "validation_error")
    assert "x" * 50 not in response.text
    assert stack.calls("a") == 0 and stack.ledger.spent_usd == 0


@pytest.mark.anyio
async def test_malformed_json_and_huge_bodies_are_422(index: Path) -> None:
    stack = Stack(index)
    async for client in client_for(stack):
        broken = await client.post(
            "/v1/plan",
            content=b'{"scenario": ',
            headers={"content-type": "application/json"},
        )
        huge = await client.post(
            "/v1/plan", json={"scenario": "x" * (MAX_BODY_BYTES + 1)}
        )
    assert error_of(broken) == (422, "validation_error")
    assert error_of(huge) == (422, "validation_error")
    assert "larger than" in huge.json()["error"]["message"]


@pytest.mark.anyio
async def test_no_index_is_503_no_documents_and_healthz_says_so(
    tmp_path: Path,
) -> None:
    stack = Stack(tmp_path / "missing.sqlite")
    async for client in client_for(stack):
        health = (await client.get("/healthz")).json()
        response = await client.post("/v1/plan", json={"scenario": SCENARIO})
    assert health["status"] == "no_documents"
    assert health["documents"]["indexed"] is False
    assert error_of(response) == (503, "no_documents")
    assert stack.calls("a") == 0


@pytest.mark.anyio
async def test_an_index_built_after_startup_is_picked_up(tmp_path: Path) -> None:
    stack = Stack(tmp_path / "corpus.sqlite")
    first = await post(stack, {"scenario": SCENARIO})
    build_corpus(tmp_path)
    second = await post(stack, {"scenario": SCENARIO})
    assert error_of(first) == (503, "no_documents")
    assert second.status_code == 200


@pytest.mark.anyio
async def test_healthz_reports_documents_models_and_spend(index: Path) -> None:
    stack = Stack(index)
    await post(stack, {"scenario": SCENARIO})
    async for client in client_for(stack):
        health = (await client.get("/healthz")).json()
    assert health["status"] == "ok"
    assert health["documents"]["indexed"] is True
    assert health["documents"]["pages"] == 1
    assert health["documents"]["search"] == "keyword"
    assert health["models"] == {"analyze": "a", "draft": "d", "repair": "r"}
    assert health["budget"]["spent_usd"] == pytest.approx(stack.ledger.spent_usd)


@pytest.mark.anyio
async def test_a_cap_too_small_for_any_call_is_402(index: Path) -> None:
    stack = Stack(index)
    response = await post(stack, {"scenario": SCENARIO, "max_cost_usd": 1e-9})
    assert error_of(response) == (402, "budget_exceeded")
    assert stack.calls("a") == 0 and stack.ledger.spent_usd == 0


@pytest.mark.anyio
async def test_a_budget_that_runs_out_mid_request_is_402_and_not_crossed(
    index: Path,
) -> None:
    stack = Stack(index)
    entry = stack.routing.entry("a")
    prompt = analyze_prompt(stack.service.prompts, SCENARIO, [])
    # Enough for the analyze call at its smallest size, too little for a draft
    # once analyze has been paid.
    cap = entry.cost_usd(estimate_tokens(prompt), MIN_OUTPUT_TOKENS) + 0.0001

    response = await post(stack, {"scenario": SCENARIO, "max_cost_usd": cap})

    assert error_of(response) == (402, "budget_exceeded")
    assert (stack.calls("a"), stack.calls("d")) == (1, 0)
    assert stack.ledger.spent_usd == pytest.approx(entry.cost_usd(100, 20))
    assert stack.ledger.reserved_nano == 0


@pytest.mark.anyio
async def test_a_body_cap_above_the_environment_cap_uses_the_lower(
    index: Path,
) -> None:
    stack = Stack(index, per_request_usd=1e-9)
    response = await post(stack, {"scenario": SCENARIO, "max_cost_usd": 10})
    assert error_of(response) == (402, "budget_exceeded")


@pytest.mark.anyio
async def test_a_spent_total_budget_is_503(index: Path) -> None:
    stack = Stack(index, total_usd=1e-9)
    response = await post(stack, {"scenario": SCENARIO})
    assert error_of(response) == (503, "total_budget_exhausted")


@pytest.mark.anyio
async def test_every_model_rate_limited_is_429_with_retry_after(index: Path) -> None:
    limited = RateLimited("slow down", retry_after_s=7.2, daily=False)
    stack = Stack(index, draft=[limited])
    response = await post(stack, {"scenario": SCENARIO})
    assert error_of(response) == (429, "rate_limited")
    assert response.headers["retry-after"] == "8"


@pytest.mark.anyio
async def test_every_model_failing_is_503_all_providers_failed(index: Path) -> None:
    stack = Stack(index, draft=[ServerBusy("down", retry_after_s=None)])
    response = await post(stack, {"scenario": SCENARIO})
    assert error_of(response) == (503, "all_providers_failed")


@pytest.mark.anyio
async def test_running_out_of_time_is_504(index: Path) -> None:
    stack = Stack(index, timeout_s=30)
    stack.providers["a"].takes_s = 31
    response = await post(stack, {"scenario": SCENARIO})
    assert error_of(response) == (504, "timeout")
    assert stack.calls("d") == 0


@pytest.mark.anyio
async def test_unreadable_model_output_is_500(index: Path) -> None:
    stack = Stack(index, draft=[ok("no json here")], repair=[ok("still none")])
    response = await post(stack, {"scenario": SCENARIO})
    assert error_of(response) == (500, "internal_error")


@pytest.mark.anyio
async def test_an_unexpected_error_is_500_without_details(index: Path) -> None:
    def explode(request: CallRequest) -> CallResult:
        raise RuntimeError("secret internals")

    stack = Stack(index, draft=[explode])
    response = await post(stack, {"scenario": SCENARIO})
    assert error_of(response) == (500, "internal_error")
    assert "secret internals" not in response.text


@pytest.mark.anyio
async def test_unknown_paths_use_the_same_error_body(index: Path) -> None:
    stack = Stack(index)
    async for client in client_for(stack):
        missing = await client.get("/v2/plan")
        wrong_method = await client.get("/v1/plan")
    assert error_of(missing) == (404, "not_found")
    assert error_of(wrong_method) == (405, "method_not_allowed")


@pytest.mark.anyio
async def test_logs_carry_the_request_id_and_no_scenario_or_document_text(
    index: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stack = Stack(index, draft=[ok(ANSWER), ServerBusy("down", retry_after_s=None)])
    formatter = JsonFormatter()
    with caplog.at_level(logging.INFO):
        good = await post(stack, {"scenario": SCENARIO})
        bad = await post(stack, {"scenario": SCENARIO})

    lines = [json.loads(formatter.format(record)) for record in caplog.records]
    text = json.dumps(lines)
    assert SCENARIO not in text and RULE not in text
    ids = {good.headers["x-request-id"], bad.headers["x-request-id"]}
    answered = [line for line in lines if line["message"] == "plan answered"]
    failed = [line for line in lines if line["message"] == "plan failed"]
    assert answered[0]["request_id"] in ids and answered[0]["plan"] == 1
    assert failed[0]["error_type"] == "all_providers_failed"
    assert {line["request_id"] for line in answered + failed} == ids


@pytest.mark.anyio
async def test_without_any_key_the_service_says_what_is_missing() -> None:
    app = create_app(WithoutModels("no usable model: KEY is unset"))  # type: ignore[arg-type]
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        health = (await client.get("/healthz")).json()
        reply = await client.post("/v1/plan", json={"scenario": SCENARIO})
    assert health["status"] == "no_models"
    assert reply.status_code == 503
    assert reply.json()["error"]["type"] == "no_models"
    assert "KEY is unset" in reply.json()["error"]["message"]
