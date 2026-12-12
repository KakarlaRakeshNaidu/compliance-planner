"""Keep every model inside its requests and tokens per minute and per day.

Each limit is a sliding window: "in any 60 seconds, at most N requests and T
tokens". A token bucket that starts full can let almost twice N through in one
60-second span, which a provider counting by window would reject.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from planner.core.config import ModelEntry
from planner.llm.base import ProviderError, RateLimited

MINUTE = 60.0
DAY = 86_400.0


class TooLarge(ProviderError):
    """A call needs more tokens than a limit allows in a whole window."""


@dataclass
class Use:
    """One call's place in a window. Its token count is corrected after the call."""

    when: float
    tokens: int


@dataclass
class Window:
    length_s: float
    max_requests: int | None
    max_tokens: int | None
    uses: deque[Use] = field(default_factory=deque)

    def wait_s(self, tokens: int, now: float) -> float:
        """Seconds until one more call of this size fits, 0 if it fits now."""
        while self.uses and self.uses[0].when <= now - self.length_s:
            self.uses.popleft()
        count = len(self.uses)
        used = sum(use.tokens for use in self.uses)
        if self._fits(count, used, tokens):
            return 0.0
        # Find the oldest call whose expiry makes room.
        for use in self.uses:
            count -= 1
            used -= use.tokens
            if self._fits(count, used, tokens):
                return use.when + self.length_s - now
        return self.length_s

    def _fits(self, count: int, used: int, tokens: int) -> bool:
        if self.max_requests is not None and count + 1 > self.max_requests:
            return False
        return self.max_tokens is None or used + tokens <= self.max_tokens


@dataclass
class Quota:
    """The windows for one model, or for one shared quota_group."""

    minute: Window
    day: Window | None
    output: Window | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    blocked_until: float = 0.0

    def windows(self) -> list[Window]:
        return [self.minute] if self.day is None else [self.minute, self.day]

    def sized(self, tokens: int, output_tokens: int) -> list[tuple[Window, int]]:
        """Each window with what one call takes from it."""
        pairs = [(window, tokens) for window in self.windows()]
        if self.output is not None:
            pairs.append((self.output, output_tokens))
        return pairs


@dataclass
class Grant:
    """Proof that a call was admitted; used to record its real token count."""

    uses: list[Use]
    # The call's place in the output-tokens window, if the model has one.
    output: Use | None = None


class Limiter:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.clock = clock
        self.sleep = sleep
        self._quotas: dict[str, Quota] = {}

    def _quota(self, entry: ModelEntry) -> Quota:
        quota = self._quotas.get(entry.group)
        if quota is None:
            limits = entry.limits
            day = None
            if limits.requests_per_day or limits.tokens_per_day:
                day = Window(DAY, limits.requests_per_day, limits.tokens_per_day)
            quota = Quota(
                minute=Window(
                    MINUTE, limits.requests_per_minute, limits.tokens_per_minute
                ),
                day=day,
                output=(
                    Window(MINUTE, None, limits.output_tokens_per_minute)
                    if limits.output_tokens_per_minute
                    else None
                ),
            )
            self._quotas[entry.group] = quota
        return quota

    async def acquire(
        self, entry: ModelEntry, tokens: int, deadline: float, output_tokens: int = 0
    ) -> Grant:
        """Wait until the call fits every window, or fail if that is past deadline.

        tokens is input plus the output cap; output_tokens is the output cap
        alone, counted only against an output-tokens window.
        """
        quota = self._quota(entry)
        for window, size in quota.sized(tokens, output_tokens):
            if window.max_tokens is not None and size > window.max_tokens:
                raise TooLarge(
                    f"{entry.id} cannot take {size} tokens in one call "
                    f"(limit {window.max_tokens} per {int(window.length_s)}s)"
                )

        # One waiter at a time per quota keeps callers in arrival order.
        async with quota.lock:
            while True:
                now = self.clock()
                if now < quota.blocked_until:
                    wait, daily = quota.blocked_until - now, True
                else:
                    waits = [
                        (w.wait_s(size, now), w is quota.day)
                        for w, size in quota.sized(tokens, output_tokens)
                    ]
                    wait, daily = max(waits)
                if wait <= 0:
                    uses = [Use(now, tokens) for _ in quota.windows()]
                    for window, use in zip(quota.windows(), uses, strict=True):
                        window.uses.append(use)
                    output = None
                    if quota.output is not None:
                        output = Use(now, output_tokens)
                        quota.output.uses.append(output)
                    return Grant(uses=uses, output=output)
                if now + wait > deadline:
                    raise RateLimited(
                        f"{entry.id} is at its {'daily' if daily else 'per-minute'} "
                        "limit",
                        retry_after_s=wait,
                        daily=daily,
                    )
                await self.sleep(wait)

    def wait_s(self, entry: ModelEntry, tokens: int) -> float:
        """Seconds until a call of this size could start, without taking a place."""
        quota = self._quota(entry)
        now = self.clock()
        if now < quota.blocked_until:
            return quota.blocked_until - now
        return max(window.wait_s(tokens, now) for window in quota.windows())

    def record(
        self, grant: Grant, actual_tokens: int, output_tokens: int | None = None
    ) -> None:
        """Replace the estimates with what the provider reported."""
        for use in grant.uses:
            use.tokens = actual_tokens
        if grant.output is not None and output_tokens is not None:
            grant.output.tokens = output_tokens

    def cool_down(self, entry: ModelEntry, seconds: float) -> None:
        """Stop using a model for a while, e.g. after its daily quota ran out."""
        quota = self._quota(entry)
        quota.blocked_until = max(quota.blocked_until, self.clock() + seconds)
