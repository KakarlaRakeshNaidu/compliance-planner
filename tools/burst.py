"""Send many different scenarios at once to the real service and check the answers.

    .venv/bin/python tools/burst.py              # 25 requests, two healthy models
    .venv/bin/python tools/burst.py --hang       # the first model never answers
    .venv/bin/python tools/burst.py --url http://127.0.0.1:8000   # a running service

Without --url it starts the service as its own process with every setting at its
default, and a small provider next to it that speaks both supported APIs.
That provider has the limits the brief gives as its example (60 requests and
100,000 tokens a minute for each model), takes a few seconds per answer, and
refuses and counts every call that crosses a limit. So the service, its queue, its
limiter and its HTTP calls are the real ones; only the model's text is canned.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# One model on each API, with only the fields the brief asks for and, for the
# second, the price of a dear one.
MODELS = {
    "stub-a": ("openai", "/v1", {"input": 0.15, "output": 0.60}),
    "stub-b": ("anthropic", "", {"input": 3.00, "output": 15.00}),
}
FIRST = "stub-a"
LIMITS = {"requests_per_minute": 60, "tokens_per_minute": 100_000}
TOKENS_PER_SECOND = 250


class StubProvider:
    """A provider that enforces its limits the way a real one does."""

    def __init__(self, hang: bool) -> None:
        self.hang = hang
        self.calls: dict[str, deque[tuple[float, int]]] = {m: deque() for m in MODELS}
        self.answered = dict.fromkeys(MODELS, 0)
        self.refused = 0
        self.peak = {"requests_per_minute": 0, "tokens_per_minute": 0}
        self.app = FastAPI()
        self.app.post("/v1/chat/completions")(self.chat_completions)
        self.app.post("/v1/messages")(self.messages)

    async def chat_completions(self, request: Request) -> Any:
        body = await request.json()
        system, user = (message["content"] for message in body["messages"])
        if (reply := await self.answer(body["model"], system, user)) is None:
            return JSONResponse({"error": {"message": "rate limit"}}, 429)
        text, tokens_in, tokens_out = reply
        return {
            "model": body["model"],
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
        }

    async def messages(self, request: Request) -> Any:
        body = await request.json()
        user = body["messages"][0]["content"]
        if (reply := await self.answer(body["model"], body["system"], user)) is None:
            return JSONResponse({"error": {"message": "rate limit"}}, 429)
        text, tokens_in, tokens_out = reply
        return {
            "model": body["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out},
        }

    async def answer(
        self, model: str, system: str, user: str
    ) -> tuple[str, int, int] | None:
        """The reply and its tokens, or None when the call crosses a limit."""
        if self.hang and model == FIRST:
            await asyncio.sleep(3600)
        text, tokens_out = canned(system)
        tokens_in = (len(system) + len(user)) // 4
        tokens = tokens_in + tokens_out

        now = time.monotonic()
        calls = self.calls[model]
        while calls and calls[0][0] <= now - 60:
            calls.popleft()
        used = {
            "requests_per_minute": len(calls) + 1,
            "tokens_per_minute": sum(t for _, t in calls) + tokens,
        }
        if any(used[name] > LIMITS[name] for name in LIMITS):
            self.refused += 1
            return None
        self.peak = {name: max(self.peak[name], used[name]) for name in LIMITS}
        calls.append((now, tokens))

        await asyncio.sleep(tokens_out / TOKENS_PER_SECOND)
        self.answered[model] += 1
        return text, tokens_in, tokens_out


def canned(system: str) -> tuple[str, int]:
    """A reply of the right shape and size for the step that asks."""
    if "topics of a rule register" in system:
        return json.dumps({"topics": ["api_access", "hosting", "order_rate"]}), 100
    steps = [
        {"step": "Follow what the cited clause of the circular says.", "rules": [n]}
        for n in range(1, 9)
    ]
    return json.dumps({"plan": steps}), 900


def serve(app: FastAPI, port: int) -> None:
    config = uvicorn.Config(app, port=port, log_level="error")
    threading.Thread(target=uvicorn.Server(config).run, daemon=True).start()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_service(folder: Path, provider_port: int, port: int) -> subprocess.Popen:  # type: ignore[type-arg]
    models = [
        {
            "id": name,
            "api": api,
            "base_url": f"http://127.0.0.1:{provider_port}{path}",
            "api_key_env": "STUB_API_KEY",
            "model": name,
            "price_per_million_tokens": price,
            "limits": LIMITS,
        }
        for name, (api, path, price) in MODELS.items()
    ]
    (folder / "models.yaml").write_text(yaml.safe_dump({"models": models}))
    # Only what must differ from a normal start; every limit and timeout is default.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", ""),
        "STUB_API_KEY": "stub",
        "MODELS_PATH": str(folder / "models.yaml"),
        "SELECTED_PATH": str(folder / "selected.yaml"),
        "STATE_PATH": str(folder / "spend.json"),
        "PORT": str(port),
        "LOG_LEVEL": "ERROR",
    }
    command = [sys.executable, "-c", "from planner.api.app import main; main()"]
    return subprocess.Popen(command, env=env)


async def wait_ready(client: httpx.AsyncClient) -> None:
    for _ in range(240):
        try:
            if (await client.get("/healthz")).json()["status"] == "ok":
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.25)
    raise SystemExit("the service did not become ready; has ingest been run?")


async def burst(url: str, n: int) -> list[tuple[str, int, float, dict[str, Any]]]:
    lines = Path("eval/scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    scenarios = [json.loads(line) for line in lines if line.strip()]
    limits = httpx.Limits(max_connections=n)
    async with httpx.AsyncClient(base_url=url, timeout=900, limits=limits) as client:
        await wait_ready(client)

        async def one(i: int) -> tuple[str, int, float, dict[str, Any]]:
            scenario = scenarios[i % len(scenarios)]
            started = time.monotonic()
            reply = await client.post(
                "/v1/plan", json={"scenario": scenario["scenario"]}
            )
            took = time.monotonic() - started
            return scenario["id"], reply.status_code, took, reply.json()

        return await asyncio.gather(*(one(i) for i in range(n)))


def report(results: list[Any], provider: StubProvider | None) -> list[str]:
    codes = [code for _, code, _, _ in results]
    times = sorted(took for _, _, took, _ in results)
    lines = [
        f"- Requests sent at the same moment: {len(results)}, answered: {codes.count(200)}",
        f"- Answer time: fastest {times[0]:.1f} s, median {times[len(times) // 2]:.1f} s, "
        f"slowest {times[-1]:.1f} s",
    ]
    if provider is not None:
        lines += [
            f"- Calls answered by each model: {provider.answered}",
            f"- Calls the provider refused for crossing a limit: {provider.refused}",
            f"- Busiest minute of any model: {provider.peak['requests_per_minute']} of "
            f"{LIMITS['requests_per_minute']} requests, {provider.peak['tokens_per_minute']:,} of "
            f"{LIMITS['tokens_per_minute']:,} tokens",
        ]
    failed = [(i, c, b.get("error")) for i, c, _, b in results if c != 200]
    return lines + [f"- Failed: {item}" for item in failed]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=25, help="requests at once")
    parser.add_argument("--hang", action="store_true", help="first model never answers")
    parser.add_argument("--url", help="test a service that is already running")
    args = parser.parse_args()

    provider, service = None, None
    with tempfile.TemporaryDirectory() as folder:
        try:
            if args.url is None:
                provider = StubProvider(args.hang)
                provider_port, port = free_port(), free_port()
                serve(provider.app, provider_port)
                service = start_service(Path(folder), provider_port, port)
                args.url = f"http://127.0.0.1:{port}"
            results = asyncio.run(burst(args.url, args.n))
        finally:
            if service is not None:
                service.terminate()
                service.wait()
    print("\n".join(report(results, provider)))
    ok = all(code == 200 for _, code, _, _ in results)
    return 0 if ok and (provider is None or provider.refused == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
