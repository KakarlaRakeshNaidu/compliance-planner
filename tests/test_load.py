"""Many requests at once through the real app, with scripted providers.

The clock is virtual, so a minute of rate-limit waiting takes no real time.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path

import httpx
import pytest
from fakes import FakeClock, ScriptedProvider, model_entry, ok, routing
from test_api import ANALYSIS, ANSWER, PROMPTS, SCENARIO, build_corpus

from planner.api.app import create_app
from planner.api.service import Service
from planner.core.settings import Settings
from planner.core.steps import Prompts
from planner.llm.base import CallRequest, CallResult, ProviderError, RateLimited
from planner.llm.base import ServerBusy
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import Router

PARALLEL = 25
TOKENS = (100, 20)


class Recorded:
    """A model's provider: answers `text`, or raises `fail(n)` for call n, and
    notes the virtual time of every call."""

    def __init__(
        self,
        clock: FakeClock,
        text: str,
        fail: dict[int, ProviderError] | None = None,
    ) -> None:
        self.clock = clock
        self.text = text
        self.fail = fail or {}
        self.times: list[float] = []
        self.provider = ScriptedProvider([self._reply])

    def _reply(self, request: CallRequest) -> CallResult:
        self.times.append(self.clock())
        error = self.fail.get(len(self.times))
        if error is not None:
            raise error
        return ok(self.text, TOKENS)

    def most_in_a_minute(self) -> int:
        return max(
            (
                sum(1 for t in self.times if start <= t < start + 60)
                for start in self.times
            ),
            default=0,
        )


class Load:
    def __init__(
        self,
        index: Path,
        models: dict[str, tuple[str, dict[str, int]]],
        chains: dict[str, list[str]],
        *,
        total_usd: float = 10.0,
        fail: dict[str, dict[int, ProviderError]] | None = None,
    ) -> None:
        self.clock = FakeClock()
        self.models = {
            name: Recorded(self.clock, text, (fail or {}).get(name))
            for name, (text, _) in models.items()
        }
        entries = [
            model_entry(name, provider=f"p-{name}", **limits)
            for name, (_, limits) in models.items()
        ]
        self.routing = routing(entries, chains)
        self.ledger = Ledger(total_budget_usd=total_usd)
        settings = Settings(
            index_path=index,
            per_request_max_usd=0.05,
            total_budget_usd=total_usd,
            request_timeout_s=3600,
            draft_context_tokens=2000,
        )
        router = Router(
            self.routing,
            {name: m.provider for name, m in self.models.items()},  # type: ignore[misc]
            self.ledger,
            Limiter(clock=self.clock, sleep=self.clock.sleep),
            clock=self.clock,
            sleep=self.clock.sleep,
            rng=lambda: 0.0,
            max_retries=0,
            prefer_idle=True,
        )
        self.service = Service(
            settings,
            self.routing,
            router,
            self.ledger,
            Prompts.load(PROMPTS),
            None,
            clock=self.clock,
        )

    async def burst(self, n: int = PARALLEL) -> list[httpx.Response]:
        transport = httpx.ASGITransport(
            app=create_app(self.service), raise_app_exceptions=False
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await asyncio.gather(
                *(c.post("/v1/plan", json={"scenario": SCENARIO}) for _ in range(n))
            )

    def calls(self) -> int:
        return sum(len(m.times) for m in self.models.values())


def call_cost(load: Load) -> float:
    return load.routing.entry("a").cost_usd(*TOKENS)


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return build_corpus(tmp_path)


@pytest.mark.anyio
async def test_a_burst_waits_for_each_model_limit_and_spend_adds_up(
    index: Path,
) -> None:
    load = Load(
        index,
        {
            "a": (ANALYSIS, {"requests_per_minute": 4}),
            "d": (ANSWER, {"requests_per_minute": 4}),
        },
        {"analyze": ["a"], "draft": ["d"], "repair": ["d"]},
    )

    responses = await load.burst()

    assert [r.status_code for r in responses] == [200] * PARALLEL
    assert len({r.headers["x-request-id"] for r in responses}) == PARALLEL
    assert load.models["a"].most_in_a_minute() <= 4
    assert load.models["d"].most_in_a_minute() <= 4
    assert load.calls() == 2 * PARALLEL
    costs = [r.json()["usage"]["cost_usd"] for r in responses]
    assert sum(costs) == pytest.approx(load.ledger.spent_usd, abs=1e-6)
    assert load.ledger.spent_usd == pytest.approx(load.calls() * call_cost(load))
    assert load.ledger.reserved_nano == 0


@pytest.mark.anyio
async def test_a_busy_minute_sends_requests_to_an_idle_fallback(index: Path) -> None:
    load = Load(
        index,
        {
            "a": (ANALYSIS, {}),
            "d": (ANSWER, {"requests_per_minute": 4}),
            "f": (ANSWER, {}),
        },
        {"analyze": ["a"], "draft": ["d", "f"], "repair": ["d", "f"]},
    )

    responses = await load.burst()

    assert [r.status_code for r in responses] == [200] * PARALLEL
    assert len(load.models["d"].times) == 4
    assert len(load.models["f"].times) == PARALLEL - 4
    assert load.clock.slept == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error",
    [
        ServerBusy("down", retry_after_s=None),
        RateLimited("slow down", retry_after_s=2.0, daily=False),
        RateLimited("out for today", retry_after_s=None, daily=True),
    ],
    ids=["server-busy", "per-minute", "daily"],
)
async def test_injected_provider_errors_fall_back_and_charge_only_billed_calls(
    index: Path, error: ProviderError
) -> None:
    failing = {n: error for n in range(1, PARALLEL + 1, 2)}
    load = Load(
        index,
        {"a": (ANALYSIS, {}), "d": (ANSWER, {}), "f": (ANSWER, {})},
        {"analyze": ["a"], "draft": ["d", "f"], "repair": ["d", "f"]},
        fail={"d": failing},
    )

    responses = await load.burst()

    assert [r.status_code for r in responses] == [200] * PARALLEL
    drafted_by: dict[str, int] = defaultdict(int)
    for response in responses:
        drafted_by[response.json()["usage"]["models"][-1]["model"]] += 1
    assert drafted_by["f"] >= 1 and sum(drafted_by.values()) == PARALLEL
    failed = sum(1 for n in range(1, len(load.models["d"].times) + 1) if n in failing)
    answered_cost = (load.calls() - failed) * call_cost(load)
    if error.may_have_run:
        # A 5xx may have run, so each one is charged at its reserved estimate.
        assert load.ledger.spent_usd > answered_cost
    else:
        assert load.ledger.spent_usd == pytest.approx(answered_cost)
    costs = [r.json()["usage"]["cost_usd"] for r in responses]
    assert sum(costs) == pytest.approx(load.ledger.spent_usd, abs=1e-6)
    assert load.ledger.reserved_nano == 0


@pytest.mark.anyio
async def test_a_burst_never_spends_past_the_total_budget(index: Path) -> None:
    # A draft holds about $0.005 (its output cap) while each request spends
    # $0.00028, so this lets roughly ten requests through.
    total = 0.0085
    load = Load(
        index,
        {"a": (ANALYSIS, {}), "d": (ANSWER, {})},
        {"analyze": ["a"], "draft": ["d"], "repair": ["d"]},
        total_usd=total,
    )

    responses = await load.burst()

    codes = [r.status_code for r in responses]
    assert set(codes) <= {200, 503}
    assert 0 < codes.count(200) < PARALLEL
    assert all(
        r.json()["error"]["type"] == "total_budget_exhausted"
        for r in responses
        if r.status_code == 503
    )
    assert load.ledger.committed_usd <= total
    assert load.ledger.spent_usd == pytest.approx(load.calls() * call_cost(load))
    assert load.ledger.reserved_nano == 0
