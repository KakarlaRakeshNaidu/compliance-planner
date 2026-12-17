"""Keep every model inside its requests and tokens per minute and per day.

Each limit is a sliding window: "in any 60 seconds, at most N requests and T
tokens". A token bucket that starts full can let almost twice N through in one
60-second span, which a provider counting by window would reject.

A call holds its whole output cap until it finishes, then only what it used.
Waiting callers look again whenever a call finishes, so room freed early is
used early.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from planner.core.config import ModelEntry
from planner.llm.base import ProviderError, RateLimited

MINUTE = 60.0
DAY = 86_400.0


class TooLarge(ProviderError):
    """A call needs more tokens than a limit allows in a whole window."""


# Compared by identity, so giving back one place never removes an equal one.
@dataclass(eq=False)
class Use:
    """One call's place in a window.

    `ended` is None while the call runs. A provider may count a call when it
    arrives or when it is answered; counting it from start until a full window
    after its end stays inside the limit either way.
    """

    tokens: int
    ended: float | None = None


@dataclass
class Window:
    length_s: float
    max_requests: int | None
    max_tokens: int | None
    uses: list[Use] = field(default_factory=list)

    def wait_s(self, tokens: int, now: float) -> float:
        """Seconds until one more call of this size fits, 0 if it fits now.

        Infinite when that depends on a running call.
        """
        self.uses = [u for u in self.uses if self._expiry(u) > now]
        count = len(self.uses)
        used = sum(use.tokens for use in self.uses)
        if self._fits(count, used, tokens):
            return 0.0
        for use in sorted(self.uses, key=self._expiry):
            count -= 1
            used -= use.tokens
            if self._fits(count, used, tokens):
                return self._expiry(use) - now
        return math.inf

    def _expiry(self, use: Use) -> float:
        return math.inf if use.ended is None else use.ended + self.length_s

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
    blocked_until: float = 0.0


@dataclass(frozen=True)
class Option:
    """One model a call could go to, and how big the call would be there."""

    entry: ModelEntry
    # Input plus the output cap.
    tokens: int
    output_tokens: int


@dataclass
class Grant:
    """Proof that a call was admitted; used to record its real token count."""

    uses: list[Use]
    # The call's place in the output-tokens window, if the model has one.
    output: Use | None = None


@dataclass(eq=False)
class _Waiter:
    deadline: float
    groups: frozenset[str]


class Limiter:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.clock = clock
        self.sleep = sleep
        self._quotas: dict[str, Quota] = {}
        self._waiting: list[_Waiter] = []
        self._changed = asyncio.Event()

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
        self, options: Sequence[Option], deadline: float
    ) -> tuple[Option, Grant]:
        """Wait until one of the models has room and take it, first option first.

        Callers waiting for the same model are served by deadline, so a request
        that is half done goes before one that has just arrived. Raises
        RateLimited once no model can have room before the deadline.
        """
        fitting = [o for o in options if self.too_large(o) is None]
        if not fitting:
            raise TooLarge(self.too_large(options[0]) or "no model given")
        me = _Waiter(deadline, frozenset(o.entry.group for o in fitting))
        self._waiting.append(me)
        self._waiting.sort(key=lambda waiter: waiter.deadline)
        try:
            while True:
                now = self.clock()
                waits = [(self._wait(o, now), o) for o in fitting]
                if self._is_next(me):
                    for wait, option in waits:
                        if wait <= 0:
                            return option, self._take(option)
                # Daily quotas do not come back in time, so say so at once.
                soonest = min(wait for wait, _ in waits)
                if now >= deadline or (
                    math.isfinite(soonest) and now + soonest > deadline
                ):
                    raise self._refusal(fitting, soonest, now)
                await self._pause(min(soonest or math.inf, deadline - now))
        finally:
            self._waiting.remove(me)
            self._wake()

    def too_large(self, option: Option) -> str | None:
        """Why this call could never run on this model, or None."""
        for window, size in self._sized(option):
            if window.max_tokens is not None and size > window.max_tokens:
                return (
                    f"{option.entry.id} cannot take {size} tokens in one call "
                    f"(limit {window.max_tokens} per {int(window.length_s)}s)"
                )
        return None

    def record(
        self, grant: Grant, actual_tokens: int, output_tokens: int | None = None
    ) -> None:
        """The call ended: replace its estimates with what it really used."""
        now = self.clock()
        for use in grant.uses:
            use.tokens, use.ended = actual_tokens, now
        if grant.output is not None:
            grant.output.ended = now
            if output_tokens is not None:
                grant.output.tokens = output_tokens
        self._wake()

    def cool_down(self, entry: ModelEntry, seconds: float) -> None:
        """Stop using a model for a while, because its provider said to wait."""
        quota = self._quota(entry)
        quota.blocked_until = max(quota.blocked_until, self.clock() + seconds)
        self._wake()

    def _sized(self, option: Option) -> list[tuple[Window, int]]:
        """Each window with what one call takes from it."""
        quota = self._quota(option.entry)
        pairs = [(quota.minute, option.tokens)]
        if quota.day is not None:
            pairs.append((quota.day, option.tokens))
        if quota.output is not None:
            pairs.append((quota.output, option.output_tokens))
        return pairs

    def _wait(self, option: Option, now: float) -> float:
        blocked = max(self._quota(option.entry).blocked_until - now, 0.0)
        return max(
            blocked, *(window.wait_s(size, now) for window, size in self._sized(option))
        )

    def _is_next(self, me: _Waiter) -> bool:
        """No caller with an earlier deadline waits for one of the same models."""
        for waiter in self._waiting:
            if waiter is me:
                return True
            if waiter.groups & me.groups:
                return False
        return True

    def _take(self, option: Option) -> Grant:
        quota = self._quota(option.entry)
        grant = Grant(uses=[])
        for window in (quota.minute, quota.day):
            if window is not None:
                use = Use(option.tokens)
                window.uses.append(use)
                grant.uses.append(use)
        if quota.output is not None:
            grant.output = Use(option.output_tokens)
            quota.output.uses.append(grant.output)
        return grant

    def _refusal(
        self, options: Sequence[Option], soonest: float, now: float
    ) -> RateLimited:
        daily = all(
            self._quota(o.entry).blocked_until - now > MINUTE
            or (
                (day := self._quota(o.entry).day) is not None
                and day.wait_s(o.tokens, now) > 0
            )
            for o in options
        )
        names = ", ".join(o.entry.id for o in options)
        return RateLimited(
            f"{names} at {'daily' if daily else 'per-minute'} limit",
            retry_after_s=soonest if math.isfinite(soonest) else MINUTE,
            daily=daily,
        )

    async def _pause(self, seconds: float) -> None:
        """Until the time passes or another call frees room, whichever is first."""
        changed = asyncio.ensure_future(self._changed.wait())
        slept = asyncio.ensure_future(self.sleep(seconds))
        try:
            await asyncio.wait({changed, slept}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            changed.cancel()
            slept.cancel()

    def _wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()
