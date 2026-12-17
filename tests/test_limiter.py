from __future__ import annotations

import asyncio

import pytest
from fakes import FakeClock

from planner.core.config import ModelEntry
from planner.llm.base import RateLimited
from planner.llm.limiter import Grant, Limiter, Option, TooLarge


def model(model_id: str = "m", **limits: int | None) -> ModelEntry:
    base_limits = {"requests_per_minute": 60, "tokens_per_minute": 100_000}
    return ModelEntry.model_validate(
        {
            "id": model_id,
            "api": "openai",
            "base_url": "https://host.example/v1",
            "api_key_env": "KEY",
            "model": "vendor",
            "price_per_million_tokens": {"input": 1, "output": 1},
            "limits": {**base_limits, **limits},
        }
    )


def grouped(model_id: str, group: str) -> ModelEntry:
    return model(model_id, requests_per_minute=2).model_copy(
        update={"quota_group": group}
    )


FAR = 10_000.0


async def start(
    limiter: Limiter,
    entry: ModelEntry,
    tokens: int,
    deadline: float,
    output_tokens: int = 0,
) -> Grant:
    """Admit a call that is still running."""
    _, grant = await limiter.acquire([Option(entry, tokens, output_tokens)], deadline)
    return grant


async def call(
    limiter: Limiter,
    entry: ModelEntry,
    tokens: int,
    deadline: float,
    output_tokens: int = 0,
) -> None:
    """Admit a call that ends at once and uses all it asked for."""
    grant = await start(limiter, entry, tokens, deadline, output_tokens)
    limiter.record(grant, tokens, output_tokens)


@pytest.mark.anyio
async def test_requests_per_minute_are_never_exceeded() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=3)
    granted: list[float] = []

    for _ in range(7):
        await call(limiter, entry, tokens=10, deadline=clock() + FAR)
        granted.append(clock())

    # In every 60-second span there are at most 3 calls.
    for start in granted:
        assert sum(1 for t in granted if start <= t < start + 60) <= 3
    assert granted[3] == pytest.approx(granted[0] + 60)


@pytest.mark.anyio
async def test_tokens_per_minute_are_never_exceeded() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(tokens_per_minute=8000)

    await call(limiter, entry, tokens=5000, deadline=clock() + FAR)
    start = clock()
    await call(limiter, entry, tokens=5000, deadline=clock() + FAR)

    assert clock() - start == pytest.approx(60)


@pytest.mark.anyio
async def test_daily_limits_are_paced_and_flagged() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_day=2, tokens_per_day=1000)

    await call(limiter, entry, tokens=400, deadline=clock() + FAR)
    await call(limiter, entry, tokens=400, deadline=clock() + FAR)

    with pytest.raises(RateLimited) as caught:
        await call(limiter, entry, tokens=100, deadline=clock() + 60)

    assert caught.value.daily is True
    assert caught.value.retry_after_s == pytest.approx(86_400, rel=0.01)


@pytest.mark.anyio
async def test_a_wait_past_the_deadline_fails_without_sleeping() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=1)
    await call(limiter, entry, tokens=1, deadline=clock() + FAR)

    with pytest.raises(RateLimited) as caught:
        await call(limiter, entry, tokens=1, deadline=clock() + 5)

    assert caught.value.daily is False
    assert caught.value.retry_after_s == pytest.approx(60)
    assert clock.slept == []


@pytest.mark.anyio
async def test_a_request_bigger_than_any_window_is_refused_at_once() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)

    with pytest.raises(TooLarge):
        await call(
            limiter, model(tokens_per_minute=8000), tokens=9000, deadline=clock() + FAR
        )


@pytest.mark.anyio
async def test_models_in_one_quota_group_share_it() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    first, second = grouped("a", "shared"), grouped("b", "shared")

    await call(limiter, first, tokens=1, deadline=clock() + FAR)
    await call(limiter, second, tokens=1, deadline=clock() + FAR)

    with pytest.raises(RateLimited):
        await call(limiter, first, tokens=1, deadline=clock() + 1)


@pytest.mark.anyio
async def test_separate_models_do_not_share() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)

    await call(limiter, model("a", requests_per_minute=1), 1, clock() + FAR)
    await call(limiter, model("b", requests_per_minute=1), 1, clock() + FAR)

    assert clock.slept == []


@pytest.mark.anyio
async def test_actual_usage_replaces_the_estimate() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(tokens_per_minute=10_000)

    grant = await start(limiter, entry, tokens=9000, deadline=clock() + FAR)
    limiter.record(grant, actual_tokens=2000)
    await call(limiter, entry, tokens=7000, deadline=clock() + FAR)

    assert clock.slept == []


@pytest.mark.anyio
async def test_cooldown_blocks_until_it_ends() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model()

    limiter.cool_down(entry, seconds=300)

    with pytest.raises(RateLimited) as caught:
        await call(limiter, entry, tokens=1, deadline=clock() + 10)
    assert caught.value.retry_after_s == pytest.approx(300)

    await call(limiter, entry, tokens=1, deadline=clock() + 400)
    assert clock() == pytest.approx(1300)


@pytest.mark.anyio
async def test_twenty_five_parallel_callers_stay_within_limits() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=10, tokens_per_minute=8000)
    log: list[tuple[float, int]] = []

    async def caller(tokens: int) -> None:
        await call(limiter, entry, tokens=tokens, deadline=clock() + FAR)
        log.append((clock(), tokens))

    await asyncio.gather(*(caller(500 + 100 * (i % 7)) for i in range(25)))

    assert len(log) == 25
    for start, _ in log:
        window = [t for when, t in log if start <= when < start + 60]
        assert len(window) <= 10
        assert sum(window) <= 8000


@pytest.mark.anyio
async def test_room_freed_by_a_finished_call_is_used_at_once() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(tokens_per_minute=10_000)
    running = await start(limiter, entry, tokens=8000, deadline=clock() + FAR)
    waiting = asyncio.create_task(start(limiter, entry, 8000, clock() + FAR))
    await asyncio.sleep(0)
    assert not waiting.done()

    # It asked for 8,000 but used 1,500, so the next call fits now, not in a minute.
    limiter.record(running, 1500)
    await waiting

    assert clock() == pytest.approx(1000)


@pytest.mark.anyio
async def test_a_call_counts_until_a_full_minute_after_it_ends() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=1)
    running = await start(limiter, entry, tokens=1, deadline=clock() + FAR)
    clock.now += 45
    limiter.record(running, 1)

    await call(limiter, entry, tokens=1, deadline=clock() + FAR)

    assert clock() == pytest.approx(1000 + 45 + 60)


@pytest.mark.anyio
async def test_the_first_model_with_room_is_used() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    busy, idle = model("busy", requests_per_minute=1), model("idle")
    await call(limiter, busy, tokens=1, deadline=clock() + FAR)

    option, _ = await limiter.acquire(
        [Option(busy, 1, 0), Option(idle, 1, 0)], clock() + FAR
    )

    assert option.entry.id == "idle" and clock.slept == []


@pytest.mark.anyio
async def test_the_request_closest_to_its_deadline_goes_first() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=1)
    await call(limiter, entry, tokens=1, deadline=clock() + FAR)
    order: list[str] = []

    async def caller(name: str, deadline: float) -> None:
        await call(limiter, entry, tokens=1, deadline=deadline)
        order.append(name)

    late = asyncio.create_task(caller("late", clock() + 900))
    await asyncio.sleep(0)
    soon = asyncio.create_task(caller("soon", clock() + 300))
    await asyncio.gather(late, soon)

    assert order == ["soon", "late"]


@pytest.mark.anyio
async def test_a_cancelled_caller_gives_its_place_back() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=1)
    await call(limiter, entry, tokens=1, deadline=clock() + FAR)
    waiting = asyncio.create_task(
        call(limiter, entry, tokens=1, deadline=clock() + FAR)
    )
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    await call(limiter, entry, tokens=1, deadline=clock() + 70)
    assert clock() == pytest.approx(1060)


@pytest.mark.anyio
async def test_a_daily_stop_while_waiting_is_reported_on_waking() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(requests_per_minute=1)
    await call(limiter, entry, tokens=1, deadline=clock() + FAR)
    waiting = asyncio.create_task(
        call(limiter, entry, tokens=1, deadline=clock() + 900)
    )
    await asyncio.sleep(0)

    limiter.cool_down(entry, seconds=3600)

    with pytest.raises(RateLimited) as caught:
        await waiting
    assert caught.value.daily is True
    assert caught.value.retry_after_s == pytest.approx(3600)


@pytest.mark.anyio
async def test_output_tokens_per_minute_are_paced_and_corrected() -> None:
    clock = FakeClock()
    limiter = Limiter(clock=clock, sleep=clock.sleep)
    entry = model(output_tokens_per_minute=1000)

    with pytest.raises(TooLarge):
        await call(
            limiter, entry, tokens=3000, deadline=clock() + FAR, output_tokens=1200
        )

    first = await start(
        limiter, entry, tokens=2000, deadline=clock() + FAR, output_tokens=800
    )
    # The reply used only 100 of its 800, so a second 800 fits at once.
    limiter.record(first, 1300, output_tokens=100)
    await call(limiter, entry, tokens=2000, deadline=clock() + FAR, output_tokens=800)
    assert clock.slept == []

    await call(limiter, entry, tokens=2000, deadline=clock() + FAR, output_tokens=800)
    assert clock.slept == [60.0]


def test_a_model_fits_an_output_cap_only_within_its_limit() -> None:
    assert model().fits_output(2500)
    assert model(output_tokens_per_minute=1000).fits_output(800)
    assert not model(output_tokens_per_minute=1000).fits_output(2500)
