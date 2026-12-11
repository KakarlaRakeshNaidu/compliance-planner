"""Test doubles shared by several test files: a scripted provider and a fake clock."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from planner.core.config import ModelEntry, Routing, StepRoute
from planner.llm.base import CallRequest, CallResult, ProviderError

Reply = CallResult | ProviderError | Callable[[CallRequest], CallResult]


class FakeClock:
    """Virtual time: sleeping moves the clock instead of waiting."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


@dataclass
class ScriptedProvider:
    """Answers from a script, then repeats its last entry. Records every call."""

    script: list[Reply]
    clock: FakeClock | None = None
    takes_s: float = 0.0
    calls: list[CallRequest] = field(default_factory=list)

    async def complete(self, request: CallRequest) -> CallResult:
        self.calls.append(request)
        if self.clock is not None and self.takes_s:
            await self.clock.sleep(self.takes_s)
        reply = self.script[min(len(self.calls), len(self.script)) - 1]
        if isinstance(reply, ProviderError):
            raise reply
        if isinstance(reply, CallResult):
            return reply
        return reply(request)


def ok(
    text: str = "answer", tokens: tuple[int | None, int | None] = (100, 20)
) -> CallResult:
    return CallResult(
        text=text,
        model="vendor-reported",
        input_tokens=tokens[0],
        output_tokens=tokens[1],
    )


def model_entry(model_id: str, provider: str = "p1", **limits: int) -> ModelEntry:
    return ModelEntry.model_validate(
        {
            "id": model_id,
            "api": "openai",
            "base_url": "https://host.example/v1",
            "api_key_env": "KEY",
            "model": f"vendor-{model_id}",
            "provider": provider,
            "price_per_million_tokens": {"input": 1.0, "output": 2.0},
            "limits": {
                "requests_per_minute": 1000,
                "tokens_per_minute": 10_000_000,
                **limits,
            },
        }
    )


def routing(entries: list[ModelEntry], routes: dict[str, list[str]]) -> Routing:
    return Routing(
        usable=entries,
        routes={
            step: StepRoute(model=chain[0], fallbacks=chain[1:])
            for step, chain in routes.items()
        },
    )
