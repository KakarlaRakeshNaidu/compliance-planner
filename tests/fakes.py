"""Test doubles shared by several test files: a scripted provider, a fake clock,
a fake embedding model and a tiny PDF writer."""

from __future__ import annotations

import asyncio
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from planner.core.config import ModelEntry, Routing, StepRoute
from planner.llm.base import CallRequest, CallResult, ProviderError

Reply = CallResult | ProviderError | Callable[[CallRequest], CallResult]


QUIET_TURNS = 100


class FakeClock:
    """Virtual time: sleeping moves the clock instead of waiting."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.slept: list[float] = []
        self._wakes: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        wake = self.now + seconds
        self._wakes.append(wake)
        try:
            # The clock moves only to the earliest pending wake, so concurrent
            # sleepers wake in time order, as they would in real time. Tasks
            # that can still run go first: they take no virtual time.
            while self.now < wake:
                for _ in range(QUIET_TURNS):
                    await asyncio.sleep(0)
                if wake <= min(self._wakes):
                    self.now = max(self.now, wake)
        finally:
            self._wakes.remove(wake)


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


DIM = 16


class FakeEmbedder:
    """Hashes words into a small unit vector; enough to check storage."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        return np.stack([self.embed_query(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.zeros(DIM, dtype=np.float32)
        for word in text.lower().split():
            vector[zlib.crc32(word.encode()) % DIM] += 1
        return vector / max(float(np.linalg.norm(vector)), 1e-9)


def write_pdf(path: Path, pages: list[str]) -> None:
    """One PDF page per string; each line of a string is a printed line."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        for row, line in enumerate(text.splitlines()):
            page.insert_text((72, 72 + 14 * row), line, fontsize=10)
    doc.save(path)
