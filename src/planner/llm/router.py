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
    MIN_OUTPUT_TOKENS,
    CallRequest,
    CallResult,
    Provider,
    ProviderError,
    RateLimited,
    StepPrompt,
    StepResult,
)
from planner.llm.cache import CallCache, cache_key
from planner.llm.ledger import NANO, BudgetExceeded, Ledger, RequestBudget
from planner.llm.limiter import Grant, Limiter, Option

# A call is not started with less time than this left. It would rarely finish,
# and a call cut off by the deadline is still charged, since the provider may
# have done the work.
MIN_CALL_S = 5.0
# How long to rest a model whose daily quota ran out when the provider gives no time.
DAILY_COOLDOWN_S = 3600.0
# The same for a per-minute limit.
BUSY_COOLDOWN_S = 5.0
# How long other requests leave a model alone after it hung or was down, unless
# they have no other.
REST_S = 30.0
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
        call_timeout_s: float = 90.0,
        cache: CallCache | None = None,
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
        # Models that hung or were down, and until when to leave them alone.
        self._resting: dict[str, float] = {}

    async def call(
        self, step: str, prompt: StepPrompt, budget: RequestBudget, deadline: float
    ) -> StepResult:
        """Answer one step with the first model on its route that succeeds.

        The route is gone through in order, skipping a model with no room while
        another has some. Only when every model has failed once are those worth
        a retry tried again, so one broken model never uses up the request's time.

        A request runs its steps one after another, so the change in its spent
        total during this call is exactly what this step cost.
        """
        started = self.clock()
        if started >= deadline:
            raise DeadlineExceeded(f"no time left for step {step!r}")
        chain = self.routing.chain(step)
        for entry in chain:
            if self.cache is not None:
                hit = self.cache.get(cache_key(entry, prompt))
                if hit is not None:
                    return hit

        spent_before = budget.spent_nano
        errors: list[ProviderError] = []
        queued = 0.0
        untried, retryable = list(chain), []
        rounds = 0
        while untried:
            waiting_since = self.clock()
            try:
                option, grant = await self._admit(untried, prompt, budget, deadline)
            except ProviderError as exc:
                errors.append(exc)
                untried = []
            else:
                queued += self.clock() - waiting_since
                entry = option.entry
                try:
                    result = await self._attempt(
                        option,
                        grant,
                        prompt,
                        budget,
                        deadline,
                        models_left=len(untried),
                    )
                except ProviderError as exc:
                    errors.append(exc)
                    untried.remove(entry)
                    if self._worth_retrying(entry, exc):
                        retryable.append(entry)
                else:
                    reply, input_tokens, output_tokens = result
                    done = StepResult(
                        text=reply.text,
                        model_id=entry.id,
                        provider_model=reply.model,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cost_usd=(budget.spent_nano - spent_before) / NANO,
                        latency_ms=round((self.clock() - started) * 1000),
                        queued_ms=round(queued * 1000),
                    )
                    if self.cache is not None:
                        self.cache.put(cache_key(entry, prompt), done)
                    return done
            if not untried and retryable and rounds < self.max_retries:
                # Jitter stops requests that failed together from retrying together.
                delay = self.base_delay_s * (2**rounds + self.rng())
                if self.clock() + delay <= deadline - MIN_CALL_S:
                    await self.sleep(delay)
                    untried, retryable = retryable, []
                    rounds += 1

        if self.clock() >= deadline - MIN_CALL_S and any(e.timed_out for e in errors):
            raise DeadlineExceeded(f"step {step!r} timed out")
        raise AllModelsFailed(step, [entry.id for entry in chain], errors)

    async def _admit(
        self,
        entries: list[ModelEntry],
        prompt: StepPrompt,
        budget: RequestBudget,
        deadline: float,
    ) -> tuple[Option, Grant]:
        """Wait for a place on one of the models this request can still pay for."""
        now = self.clock()
        awake = [e for e in entries if self._resting.get(e.id, 0.0) <= now]
        options, refused = [], None
        for entry in awake or entries:
            option = self._option(entry, prompt, budget)
            try:
                self.ledger.check(budget, _hold_usd(option))
            except BudgetExceeded as error:
                refused = refused or error
            else:
                options.append(option)
        if not options and refused is not None:
            # Out of money, not out of quota: it should not wait in a queue.
            raise refused
        return await self.limiter.acquire(options, deadline - MIN_CALL_S)

    def _option(
        self, entry: ModelEntry, prompt: StepPrompt, budget: RequestBudget
    ) -> Option:
        """The call as this model would get it: the step's output cap, cut to
        what the model's limits and the request's remaining budget allow."""
        estimate_in = estimate_tokens(prompt)
        cap = entry.output_cap(prompt.max_output_tokens, estimate_in)
        affordable = self.ledger.affordable_output(
            budget, entry.cost_usd(estimate_in, 0), entry.cost_usd(0, 1)
        )
        if affordable is not None:
            cap = min(cap, affordable)
        # Below this the reply would only be cut off, so ask for it and let the
        # limiter or the ledger refuse the call.
        cap = max(cap, min(MIN_OUTPUT_TOKENS, prompt.max_output_tokens))
        return Option(entry, estimate_in + cap, cap)

    async def _attempt(
        self,
        option: Option,
        grant: Grant,
        prompt: StepPrompt,
        budget: RequestBudget,
        deadline: float,
        *,
        models_left: int,
    ) -> tuple[CallResult, int, int]:
        """Make one admitted call, paying what it cost and freeing what it did not use."""
        entry, cap = option.entry, option.output_tokens
        estimate_in = option.tokens - cap
        hold = _hold_usd(option)
        # What to charge if the call ends in a way nobody foresaw, such as the
        # caller leaving: the provider may still do, and bill, the work.
        cost, used_in, used_out = hold, estimate_in, 0
        try:
            reservation = self.ledger.reserve(budget, hold)
        except BudgetExceeded:
            self.limiter.record(grant, 0, 0)
            raise
        remaining = deadline - self.clock()
        request = CallRequest(
            system=prompt.system,
            user=prompt.user,
            max_output_tokens=cap,
            # A model that hangs must leave time for the next one, and for that
            # one to wait its turn: with two models left, a third of the time.
            timeout_s=min(
                self.call_timeout_s,
                remaining / (models_left + 1) if models_left > 1 else remaining,
            ),
        )
        try:
            reply = await self.providers[entry.id].complete(request)
            # Missing usage falls back to the estimate, which errs high.
            used_in = (
                reply.input_tokens if reply.input_tokens is not None else estimate_in
            )
            used_out = reply.output_tokens if reply.output_tokens is not None else cap
            cost = entry.cost_usd(used_in, used_out)
            return reply, used_in, used_out
        except ProviderError as exc:
            if not exc.may_have_run:
                cost, used_in = 0.0, 0
            raise
        finally:
            self.ledger.settle(
                reservation,
                cost_usd=cost,
                input_tokens=used_in,
                output_tokens=used_out,
            )
            self.limiter.record(grant, used_in + used_out, used_out)

    def _worth_retrying(self, entry: ModelEntry, exc: ProviderError) -> bool:
        """Whether to try this model again later, noting how long it must rest."""
        if isinstance(exc, RateLimited):
            wait = exc.retry_after_s
            self.limiter.cool_down(
                entry, wait or (DAILY_COOLDOWN_S if exc.daily else BUSY_COOLDOWN_S)
            )
            return not exc.daily
        if exc.retryable:
            self._resting[entry.id] = self.clock() + REST_S
        return exc.retryable


def _hold_usd(option: Option) -> float:
    """The most the call can cost."""
    return option.entry.cost_usd(
        option.tokens - option.output_tokens, option.output_tokens
    )
