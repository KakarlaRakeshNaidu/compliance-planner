from __future__ import annotations

from pathlib import Path

import pytest

from fakes import FakeClock, ScriptedProvider, model_entry, ok, routing
from planner.llm.base import StepPrompt, StepResult
from planner.llm.cache import CallCache, cache_key
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import Router

PROMPT = StepPrompt(system="rules", user="scenario", max_output_tokens=50)


def test_key_changes_with_everything_that_changes_the_answer() -> None:
    base = model_entry("a")
    key = cache_key(base, PROMPT)

    assert cache_key(model_entry("a"), PROMPT) == key
    assert cache_key(base, StepPrompt("rules v2", "scenario", 50)) != key
    assert cache_key(base, StepPrompt("rules", "other", 50)) != key
    # Only finished replies are kept, and those do not depend on the cap.
    assert cache_key(base, StepPrompt("rules", "scenario", 60)) == key
    assert cache_key(base.model_copy(update={"model": "other"}), PROMPT) != key
    assert cache_key(base.model_copy(update={"params": {"x": 1}}), PROMPT) != key


def test_replay_keeps_the_original_numbers(tmp_path: Path) -> None:
    cache = CallCache(tmp_path / "calls.sqlite")
    original = StepResult(
        text="answer",
        model_id="a",
        provider_model="vendor-a-1",
        input_tokens=900,
        output_tokens=120,
        cost_usd=0.00042,
        latency_ms=2350,
        queued_ms=900,
    )
    cache.put("k", original)

    reopened = CallCache(tmp_path / "calls.sqlite")
    replay = reopened.get("k")

    assert replay is not None
    assert replay.cached is True
    assert (replay.input_tokens, replay.output_tokens) == (900, 120)
    assert replay.cost_usd == pytest.approx(0.00042)
    assert (replay.latency_ms, replay.queued_ms) == (2350, 900)
    assert reopened.get("missing") is None


@pytest.mark.anyio
async def test_router_replays_without_calling_or_spending(tmp_path: Path) -> None:
    clock = FakeClock()
    provider = ScriptedProvider([ok("first answer")], clock=clock, takes_s=1.5)
    ledger = Ledger(total_budget_usd=1.0)
    router = Router(
        routing([model_entry("a")], {"draft": ["a"]}),
        {"a": provider},
        ledger,
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
        cache=CallCache(tmp_path / "calls.sqlite"),
    )

    live = await router.call("draft", PROMPT, ledger.open_request(1.0), clock() + 60)
    spent_after_live = ledger.spent_nano
    replay = await router.call("draft", PROMPT, ledger.open_request(1.0), clock() + 60)

    assert len(provider.calls) == 1
    assert ledger.spent_nano == spent_after_live
    assert replay.cached is True
    assert replay.text == live.text
    assert replay.cost_usd == pytest.approx(live.cost_usd)
    assert replay.latency_ms == live.latency_ms == 1500


@pytest.mark.anyio
async def test_a_failed_step_is_not_cached(tmp_path: Path) -> None:
    from planner.llm.base import Unauthorized
    from planner.llm.router import AllModelsFailed

    clock = FakeClock()
    provider = ScriptedProvider([Unauthorized("no"), ok()])
    ledger = Ledger(total_budget_usd=1.0)
    router = Router(
        routing([model_entry("a")], {"draft": ["a"]}),
        {"a": provider},
        ledger,
        Limiter(clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
        cache=CallCache(tmp_path / "calls.sqlite"),
    )

    with pytest.raises(AllModelsFailed):
        await router.call("draft", PROMPT, ledger.open_request(1.0), clock() + 60)
    result = await router.call("draft", PROMPT, ledger.open_request(1.0), clock() + 60)

    assert result.cached is False
    assert len(provider.calls) == 2
