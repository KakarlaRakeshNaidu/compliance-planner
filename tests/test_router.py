from __future__ import annotations

import asyncio

import pytest

from fakes import FakeClock, ScriptedProvider, model_entry, ok, routing
from planner.core.config import Price
from planner.llm.base import (
    CallRequest,
    CallResult,
    ProviderError,
    RateLimited,
    ServerBusy,
    StepPrompt,
    Truncated,
    Unauthorized,
)
from planner.llm.ledger import BudgetExceeded, Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import (
    AllModelsFailed,
    DeadlineExceeded,
    Router,
    estimate_tokens,
)

PROMPT = StepPrompt(system="rules", user="a scenario " * 10, max_output_tokens=100)


def make_router(
    providers: dict[str, ScriptedProvider],
    chains: dict[str, list[str]],
    clock: FakeClock,
    *,
    total_usd: float = 10.0,
    max_retries: int = 2,
) -> tuple[Router, Ledger, Limiter]:
    entries = [model_entry(name, provider=f"p-{name}") for name in providers]
    ledger = Ledger(total_budget_usd=total_usd)
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    router = Router(
        routing(entries, chains),
        providers,
        ledger,
        limiter,
        clock=clock,
        sleep=clock.sleep,
        rng=lambda: 0.0,
        max_retries=max_retries,
        base_delay_s=1.0,
        call_timeout_s=30.0,
    )
    return router, ledger, limiter


def far(clock: FakeClock) -> float:
    return clock() + 600


@pytest.mark.anyio
async def test_first_model_answers() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok(tokens=(100, 20))])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)
    budget = ledger.open_request(cap_usd=1.0)

    result = await router.call("draft", PROMPT, budget, far(clock))

    assert result.text == "answer"
    assert result.model_id == "a"
    assert (result.input_tokens, result.output_tokens) == (100, 20)
    # price is 1 per million input and 2 per million output
    assert result.cost_usd == pytest.approx((100 * 1 + 20 * 2) / 1e6)
    assert ledger.spent_usd == pytest.approx(result.cost_usd)
    assert budget.attempts == 1


@pytest.mark.anyio
async def test_retry_after_is_honoured_and_a_rejected_attempt_costs_nothing() -> None:
    clock = FakeClock()
    busy = RateLimited("slow down", retry_after_s=3.0, daily=False)
    a = ScriptedProvider([busy, ok()])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)
    budget = ledger.open_request(cap_usd=1.0)

    result = await router.call("draft", PROMPT, budget, far(clock))

    assert len(a.calls) == 2
    assert clock() - 1000 == pytest.approx(3.0)
    assert budget.attempts == 2
    assert ledger.spent_usd == pytest.approx(result.cost_usd)


@pytest.mark.anyio
async def test_backoff_doubles_without_retry_after() -> None:
    clock = FakeClock()
    flaky = ServerBusy("busy", retry_after_s=None)
    a = ScriptedProvider([flaky, flaky, ok()])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)

    await router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock))

    assert clock.slept == [pytest.approx(1.0), pytest.approx(2.0)]


@pytest.mark.anyio
async def test_jitter_spreads_retries() -> None:
    clock = FakeClock()
    flaky = ServerBusy("busy", retry_after_s=None)
    a = ScriptedProvider([flaky, ok()])
    entries = [model_entry("a")]
    router = Router(
        routing(entries, {"draft": ["a"]}),
        {"a": a},
        Ledger(total_budget_usd=1.0),
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
        rng=lambda: 0.5,
        base_delay_s=1.0,
    )

    await router.call("draft", PROMPT, router.ledger.open_request(1.0), far(clock))

    assert clock.slept == [pytest.approx(1.5)]


@pytest.mark.anyio
async def test_a_billed_failure_is_charged_its_hold() -> None:
    clock = FakeClock()
    timeout = ProviderError("slow", retryable=True, timed_out=True, may_have_run=True)
    a = ScriptedProvider([timeout, ok(tokens=(10, 10))])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)
    budget = ledger.open_request(cap_usd=1.0)

    result = await router.call("draft", PROMPT, budget, far(clock))

    hold = (estimate_tokens(PROMPT) * 1 + PROMPT.max_output_tokens * 2) / 1e6
    assert ledger.spent_usd == pytest.approx(hold + (10 * 1 + 10 * 2) / 1e6)
    # The step's cost includes the failed attempt, so usage reports all of it.
    assert result.cost_usd == pytest.approx(ledger.spent_usd)


@pytest.mark.anyio
async def test_step_cost_includes_a_billed_failure_on_an_earlier_model() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ProviderError("slow", timed_out=True, may_have_run=True)])
    b = ScriptedProvider([ok(tokens=(10, 10))])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)
    budget = ledger.open_request(cap_usd=1.0)

    result = await router.call("draft", PROMPT, budget, far(clock))

    assert result.model_id == "b"
    assert result.cost_usd == pytest.approx(ledger.spent_usd)
    assert result.cost_usd > (10 * 1 + 10 * 2) / 1e6


@pytest.mark.anyio
async def test_unauthorized_falls_back_without_retrying() -> None:
    clock = FakeClock()
    a = ScriptedProvider([Unauthorized("bad key")])
    b = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    result = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )

    assert len(a.calls) == 1
    assert result.model_id == "b"
    assert clock.slept == []


@pytest.mark.anyio
async def test_daily_quota_cools_the_model_down_and_falls_back_at_once() -> None:
    clock = FakeClock()
    gone = RateLimited("tokens per day reached", retry_after_s=None, daily=True)
    a = ScriptedProvider([gone, ok("from a")])
    b = ScriptedProvider([ok("from b")])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    first = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )
    second = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )

    assert first.model_id == "b"
    assert second.model_id == "b"
    # The cooled-down model is not called again.
    assert len(a.calls) == 1
    assert clock.slept == []


@pytest.mark.anyio
async def test_a_very_long_retry_after_is_treated_as_a_cooldown() -> None:
    clock = FakeClock()
    a = ScriptedProvider([RateLimited("wait", retry_after_s=900, daily=False)])
    b = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    result = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )

    assert result.model_id == "b"
    assert clock.slept == []


@pytest.mark.anyio
async def test_empty_fallbacks_retry_then_fail_typed() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ServerBusy("down", retry_after_s=None)])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock, max_retries=2)

    with pytest.raises(AllModelsFailed) as caught:
        await router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock))

    assert len(a.calls) == 3
    assert caught.value.step == "draft"
    assert caught.value.tried == ["a"]


@pytest.mark.anyio
async def test_all_providers_down() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ServerBusy("down", retry_after_s=None)])
    b = ScriptedProvider([ProviderError("refused", retryable=True)])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    with pytest.raises(AllModelsFailed) as caught:
        await router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock))

    assert caught.value.tried == ["a", "b"]
    assert caught.value.rate_limited is False


@pytest.mark.anyio
async def test_all_models_rate_limited_is_reported_as_such() -> None:
    clock = FakeClock()
    limited = RateLimited("tokens per day", retry_after_s=120, daily=True)
    a = ScriptedProvider([limited])
    b = ScriptedProvider([limited])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    with pytest.raises(AllModelsFailed) as caught:
        await router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock))

    assert caught.value.rate_limited is True
    assert caught.value.retry_after_s == pytest.approx(120)


@pytest.mark.anyio
async def test_a_budget_cap_stops_the_step_without_falling_back() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()])
    b = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    with pytest.raises(BudgetExceeded):
        await router.call(
            "draft", PROMPT, ledger.open_request(cap_usd=1e-9), far(clock)
        )

    assert a.calls == [] and b.calls == []


@pytest.mark.anyio
async def test_no_retry_is_started_past_the_deadline() -> None:
    clock = FakeClock()
    a = ScriptedProvider([RateLimited("slow", retry_after_s=50, daily=False)])
    b = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)

    result = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), clock() + 20
    )

    assert result.model_id == "b"
    assert clock.slept == []


@pytest.mark.anyio
async def test_a_passed_deadline_is_a_timeout() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)

    with pytest.raises(DeadlineExceeded):
        await router.call(
            "draft", PROMPT, ledger.open_request(cap_usd=1.0), clock() - 1
        )

    assert a.calls == []


@pytest.mark.anyio
async def test_each_call_gets_the_shorter_of_its_timeout_and_the_time_left() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)

    await router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), clock() + 12)

    assert a.calls[0].timeout_s == pytest.approx(12)


@pytest.mark.anyio
async def test_a_turn_too_close_to_the_deadline_is_refused_unstarted() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()])
    entry = model_entry("a", provider="p-a", requests_per_minute=1)
    ledger = Ledger(total_budget_usd=10.0)
    router = Router(
        routing([entry], {"draft": ["a"]}),
        {"a": a},
        ledger,
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
    )
    await router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock))

    # The next turn is at +60, which would leave 3 seconds: not enough to start.
    budget = ledger.open_request(cap_usd=1.0)
    with pytest.raises(AllModelsFailed) as caught:
        await router.call("draft", PROMPT, budget, clock() + 63)

    assert caught.value.rate_limited
    assert len(a.calls) == 1
    assert clock.slept == []
    assert budget.spent_nano == 0


@pytest.mark.anyio
async def test_missing_usage_falls_back_to_the_estimate() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok(tokens=(None, None))])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)

    result = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )

    assert result.input_tokens == estimate_tokens(PROMPT)
    assert result.output_tokens == PROMPT.max_output_tokens


@pytest.mark.anyio
async def test_latency_is_the_step_wall_time_including_retries() -> None:
    clock = FakeClock()
    a = ScriptedProvider(
        [RateLimited("slow", retry_after_s=2, daily=False), ok()],
        clock=clock,
        takes_s=0.5,
    )
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)

    result = await router.call(
        "draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )

    assert result.latency_ms == 3000


@pytest.mark.anyio
async def test_a_cancelled_call_is_charged_its_hold() -> None:
    clock = FakeClock()
    started = asyncio.Event()

    class Hanging:
        async def complete(self, request):  # type: ignore[no-untyped-def]
            started.set()
            await asyncio.Event().wait()

    entries = [model_entry("a")]
    ledger = Ledger(total_budget_usd=1.0)
    router = Router(
        routing(entries, {"draft": ["a"]}),
        {"a": Hanging()},
        ledger,
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
    )
    task = asyncio.create_task(
        router.call("draft", PROMPT, ledger.open_request(cap_usd=1.0), far(clock))
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    hold = (estimate_tokens(PROMPT) * 1 + PROMPT.max_output_tokens * 2) / 1e6
    assert ledger.spent_usd == pytest.approx(hold)
    assert ledger.reserved_nano == 0


def test_estimate_is_on_the_safe_side() -> None:
    # About three characters per token overestimates most text a little.
    assert estimate_tokens(StepPrompt("", "x" * 300, 10)) >= 100


@pytest.mark.anyio
async def test_an_idle_fallback_answers_instead_of_waiting_for_a_busy_model() -> None:
    clock = FakeClock()
    a, b = ScriptedProvider([ok()]), ScriptedProvider([ok()])
    entries = [model_entry(name, requests_per_minute=1) for name in ("a", "b")]
    ledger = Ledger(total_budget_usd=10.0)
    router = Router(
        routing(entries, {"draft": ["a", "b"]}),
        {"a": a, "b": b},
        ledger,
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
    )

    models = [
        (
            await router.call("draft", PROMPT, ledger.open_request(1.0), far(clock))
        ).model_id
        for _ in range(3)
    ]

    # The third call finds both busy and waits for the first to have room.
    assert models == ["a", "b", "a"]
    assert clock() == pytest.approx(1060)


class Hanging:
    """Never answers; gives up only at the timeout it was given."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[CallRequest] = []

    async def complete(self, request: CallRequest) -> CallResult:
        self.calls.append(request)
        await self.clock.sleep(request.timeout_s)
        raise ProviderError(
            "provider timed out", retryable=True, timed_out=True, may_have_run=True
        )


@pytest.mark.anyio
async def test_a_hanging_model_leaves_time_for_the_next_and_is_left_alone() -> None:
    clock = FakeClock()
    hanging = Hanging(clock)
    b = ScriptedProvider([ok()], clock=clock, takes_s=10.0)
    router, ledger, _ = make_router(
        {"a": hanging, "b": b},  # type: ignore[dict-item]
        {"analyze": ["a", "b"], "draft": ["a", "b"]},
        clock,
    )
    started, deadline = clock(), clock() + 60
    budget = ledger.open_request(cap_usd=1.0)

    first = await router.call("analyze", PROMPT, budget, deadline)
    second = await router.call("draft", PROMPT, budget, deadline)

    # One try on the model that hangs, for a third of the time; the next
    # step does not go back to it.
    assert (first.model_id, second.model_id) == ("b", "b")
    assert len(hanging.calls) == 1 and hanging.calls[0].timeout_s <= 20
    assert clock() - started <= 60


@pytest.mark.anyio
async def test_the_output_cap_shrinks_to_what_the_request_can_pay() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)
    prompt = StepPrompt("", "x" * 300, max_output_tokens=8000)

    # 100 input tokens at $1 and 8,000 output at $2 a million would cost $0.0161.
    await router.call("draft", prompt, ledger.open_request(0.0081), far(clock))

    assert a.calls[0].max_output_tokens == 4000


@pytest.mark.anyio
async def test_the_output_cap_follows_the_model_entry() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a}, {"draft": ["a"]}, clock)
    router.routing.usable[0].max_output_tokens = 2000
    prompt = StepPrompt("", "x" * 300, max_output_tokens=8000)

    await router.call("draft", prompt, ledger.open_request(1.0), far(clock))

    assert a.calls[0].max_output_tokens == 2000


@pytest.mark.anyio
async def test_a_cheaper_fallback_answers_when_the_first_model_costs_too_much() -> None:
    clock = FakeClock()
    a, b = ScriptedProvider([ok()]), ScriptedProvider([ok()])
    router, ledger, _ = make_router({"a": a, "b": b}, {"draft": ["a", "b"]}, clock)
    router.routing.usable[0].price_per_million_tokens = Price(input=1000, output=1000)

    result = await router.call("draft", PROMPT, ledger.open_request(0.01), far(clock))

    assert result.model_id == "b" and a.calls == []


@pytest.mark.anyio
async def test_time_waiting_for_the_minute_window_is_reported_apart() -> None:
    clock = FakeClock()
    a = ScriptedProvider([ok()], clock=clock, takes_s=2.0)
    entry = model_entry("a", requests_per_minute=1)
    ledger = Ledger(total_budget_usd=10.0)
    router = Router(
        routing([entry], {"draft": ["a"]}),
        {"a": a},
        ledger,
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
    )

    first = await router.call("draft", PROMPT, ledger.open_request(1.0), far(clock))
    second = await router.call("draft", PROMPT, ledger.open_request(1.0), far(clock))

    assert (first.latency_ms, first.queued_ms) == (2000, 0)
    # The second call waits a minute from the end of the first, then runs 2 s.
    assert (second.latency_ms, second.queued_ms) == (62_000, 60_000)


@pytest.mark.anyio
async def test_a_cut_off_reply_moves_to_the_next_model_and_is_charged() -> None:
    clock = FakeClock()
    a = ScriptedProvider([Truncated(PROMPT.max_output_tokens)])
    b = ScriptedProvider([ok(tokens=(10, 10))])
    router, ledger, _ = make_router({"a": a, "b": b}, {"repair": ["a", "b"]}, clock)

    result = await router.call(
        "repair", PROMPT, ledger.open_request(cap_usd=1.0), far(clock)
    )

    # The same call would stop at the same place, so a is not asked again.
    assert len(a.calls) == 1 and result.model_id == "b"
    assert clock.slept == []
    assert result.cost_usd > (10 * 1 + 10 * 2) / 1e6
