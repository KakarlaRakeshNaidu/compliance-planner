"""Run one pipeline step: pick a model, pace it, pay for it, retry, fall back.

Every attempt is admitted by the limiter and paid for through the ledger, so
pacing and spending stay correct however many requests run at once.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import Awaitable, Callable

from planner.core.config import ModelEntry, Routing
from planner.llm.base import (
    CallRequest,
    CallResult,
    Provider,
    ProviderError,
    RateLimited,
    StepPrompt,
    StepResult,
)
from planner.llm.cache import CallCache, cache_key
from planner.llm.ledger import NANO, Ledger, RequestBudget
from planner.llm.limiter import Limiter

# A wait this long means the quota is gone for a while: stop retrying, fall back.
LONG_WAIT_S = 120.0
# A call is not started with less time than this left. It would rarely finish,
# and a call cut off by the deadline is still charged, since the provider may
# have done the work.
MIN_CALL_S = 5.0
# How long to rest a model whose daily quota ran out when the provider gives no time.
DAILY_COOLDOWN_S = 3600.0
# Characters per token used for estimates. Lower than the usual four, so the
# estimate tends to be high and holds tend to cover the real cost.
CHARS_PER_TOKEN = 3


class DeadlineExceeded(Exception):
    """The request ran out of time before the step could finish."""


class AllModelsFailed(Exception):
    """Every model on the step's route failed."""

    def __init__(self, step: str, tried: list[str], errors: list[ProviderError]):
        super().__init__(f"step {step!r}: every model failed ({', '.join(tried)})")
        self.step = step
        self.tried = tried
        self.errors = errors

    @property
    def rate_limited(self) -> bool:
        return bool(self.errors) and all(
            isinstance(e, RateLimited) for e in self.errors
        )

    @property
    def retry_after_s(self) -> float | None:
        waits = [
            e.retry_after_s
            for e in self.errors
            if isinstance(e, RateLimited) and e.retry_after_s is not None
        ]
        return min(waits) if waits else None


def estimate_tokens(prompt: StepPrompt) -> int:
    return math.ceil(len(prompt.system + prompt.user) / CHARS_PER_TOKEN)


class Router:
    def __init__(
        self,
        routing: Routing,
        providers: dict[str, Provider],
        ledger: Ledger,
        limiter: Limiter,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
        max_retries: int = 2,
        base_delay_s: float = 1.0,
        call_timeout_s: float = 30.0,
        cache: CallCache | None = None,
        prefer_idle: bool = False,
    ) -> None:
        self.routing = routing
        self.providers = providers
        self.ledger = ledger
        self.limiter = limiter
        self.clock = clock
        self.sleep = sleep
        self.rng = rng
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.call_timeout_s = call_timeout_s
        # Only evaluation and the optimizer pass a cache; the live service never does.
        self.cache = cache
        # Only the live service sets this. Evaluation and the optimizer measure
        # the configured model, so they wait for it instead.
        self.prefer_idle = prefer_idle

    async def call(
        self, step: str, prompt: StepPrompt, budget: RequestBudget, deadline: float
    ) -> StepResult:
        """Answer one step with the first model on its route that succeeds.

        A request runs its steps one after another, so the change in its spent
        total during this call is exactly what this step cost.
        """
        if self.clock() >= deadline:
            raise DeadlineExceeded(f"no time left for step {step!r}")

        started = self.clock()
        spent_before = budget.spent_nano
        tried: list[str] = []
        errors: list[ProviderError] = []
        queued: list[float] = []
        chain = self.routing.chain(step)
        if self.prefer_idle:
            chain = self._idle_first(chain, prompt)
        for entry in chain:
            tried.append(entry.id)
            key = cache_key(entry, prompt)
            if self.cache is not None and (hit := self.cache.get(key)) is not None:
                return hit
            try:
                reply, input_tokens, output_tokens = await self._try_model(
                    entry, prompt, budget, deadline, queued
                )
            except ProviderError as exc:
                errors.append(exc)
                continue
            result = StepResult(
                text=reply.text,
                model_id=entry.id,
                provider_model=reply.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=(budget.spent_nano - spent_before) / NANO,
                latency_ms=round((self.clock() - started) * 1000),
                queued_ms=round(sum(queued) * 1000),
            )
            if self.cache is not None:
                self.cache.put(key, result)
            return result

        if self.clock() >= deadline and any(e.timed_out for e in errors):
            raise DeadlineExceeded(f"step {step!r} timed out")
        raise AllModelsFailed(step, tried, errors)

    def _idle_first(
        self, chain: list[ModelEntry], prompt: StepPrompt
    ) -> list[ModelEntry]:
        """Models that can start now, then the rest, each group in configured order.

        A free tier gives each model a small allowance per minute, and one
        request's steps can use up a model's minute. An idle fallback then
        answers at once instead of the request waiting for that minute to pass.
        """
        tokens = estimate_tokens(prompt) + prompt.max_output_tokens
        ready = {e.id for e in chain if self.limiter.wait_s(e, tokens) <= 0}
        return [e for e in chain if e.id in ready] + [
            e for e in chain if e.id not in ready
        ]

    async def _try_model(
        self,
        entry: ModelEntry,
        prompt: StepPrompt,
        budget: RequestBudget,
        deadline: float,
        queued: list[float],
    ) -> tuple[CallResult, int, int]:
        """Call one model, retrying what can be retried.

        Time spent waiting for the limiter is appended to `queued`.
        """
        estimate_in = estimate_tokens(prompt)
        hold = entry.cost_usd(estimate_in, prompt.max_output_tokens)
        attempt = 0
        while True:
            # Budget first: a request that cannot pay should not wait in a queue.
            reservation = self.ledger.reserve(budget, hold)
            waiting_since = self.clock()
            try:
                grant = await self.limiter.acquire(
                    entry,
                    estimate_in + prompt.max_output_tokens,
                    deadline - MIN_CALL_S,
                    output_tokens=prompt.max_output_tokens,
                )
            except BaseException:
                self.ledger.settle(
                    reservation, cost_usd=0, input_tokens=0, output_tokens=0
                )
                raise
            finally:
                queued.append(self.clock() - waiting_since)

            request = CallRequest(
                system=prompt.system,
                user=prompt.user,
                max_output_tokens=prompt.max_output_tokens,
                timeout_s=min(self.call_timeout_s, deadline - self.clock()),
            )
            try:
                reply = await self.providers[entry.id].complete(request)
            except ProviderError as exc:
                # Charge only what the provider may have billed.
                billed = exc.may_have_run
                self.ledger.settle(
                    reservation,
                    cost_usd=hold if billed else 0.0,
                    input_tokens=estimate_in if billed else 0,
                    output_tokens=0,
                )
                self.limiter.record(grant, estimate_in if billed else 0, 0)
                delay = self._next_delay(entry, exc, attempt, deadline)
                if delay is None:
                    raise
                await self.sleep(delay)
                attempt += 1
                continue
            except asyncio.CancelledError:
                # The caller gave up mid-call; the provider may still bill it.
                self.ledger.settle(
                    reservation,
                    cost_usd=hold,
                    input_tokens=estimate_in,
                    output_tokens=0,
                )
                raise

            # Missing usage falls back to the estimate, which errs high.
            input_tokens = (
                reply.input_tokens if reply.input_tokens is not None else estimate_in
            )
            output_tokens = (
                reply.output_tokens
                if reply.output_tokens is not None
                else prompt.max_output_tokens
            )
            self.ledger.settle(
                reservation,
                cost_usd=entry.cost_usd(input_tokens, output_tokens),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            self.limiter.record(grant, input_tokens + output_tokens, output_tokens)
            return reply, input_tokens, output_tokens

    def _next_delay(
        self, entry: ModelEntry, exc: ProviderError, attempt: int, deadline: float
    ) -> float | None:
        """How long to wait before retrying this model, or None to move on."""
        if isinstance(exc, RateLimited):
            wait = exc.retry_after_s
            if exc.daily or (wait is not None and wait >= LONG_WAIT_S):
                self.limiter.cool_down(entry, wait or DAILY_COOLDOWN_S)
                return None
        if not exc.retryable or attempt >= self.max_retries:
            return None

        retry_after = getattr(exc, "retry_after_s", None)
        delay = (
            retry_after if retry_after is not None else self.base_delay_s * 2**attempt
        )
        # Jitter stops many requests that failed together from retrying together.
        delay += self.rng() * self.base_delay_s
        if self.clock() + delay > deadline - MIN_CALL_S:
            return None
        return delay
