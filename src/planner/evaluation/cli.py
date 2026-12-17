"""`evaluate`: run the evaluation set on the configured models and write reports.

Uses the same routes the service would start with (config/selected.yaml, or
the first model in models.yaml), without fallbacks, and the same pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

import httpx
from dotenv import find_dotenv, load_dotenv

from planner.core import logs
from planner.core.config import STEPS, ConfigError, load_routes
from planner.core.pipeline import Planner
from planner.core.settings import Settings
from planner.core.steps import Prompts
from planner.docs.embed import load_embedder
from planner.docs.retrieve import IndexMissing, Retriever
from planner.evaluation.gold import GoldError, Scenario, load_scenarios
from planner.evaluation.judge import Judge
from planner.evaluation.report import report_path, run_json, write_reports
from planner.evaluation.runner import Evaluator, EvalRun, measured_routing
from planner.llm.cache import CallCache
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.providers import provider_for
from planner.llm.router import Router
from planner.verify.citations import Verifier

log = logging.getLogger("planner.evaluate")

# Exit code for a run that stopped early; rerunning resumes from the cache.
INCOMPLETE = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evaluate", description=__doc__)
    parser.add_argument(
        "--eval", type=Path, required=True, help="scenarios .jsonl file"
    )
    parser.add_argument(
        "--judge", help="model id for the judge (default: the dearest model)"
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=2.0,
        help="stop before notional spend, judge included, would pass this",
    )
    parser.add_argument(
        "--screening", action="store_true", help="only the screening subset"
    )
    parser.add_argument("--only", help="comma-separated scenario ids")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/evaluate.json"),
        help="JSON report; the markdown summary goes next to it",
    )
    args = parser.parse_args(argv)
    if args.budget_usd <= 0:
        parser.error("--budget-usd must be greater than zero")
    return args


def pick(
    scenarios: list[Scenario], screening: bool, only: str | None
) -> list[Scenario]:
    chosen = [s for s in scenarios if s.screening] if screening else scenarios
    if only:
        wanted = {name.strip() for name in only.split(",") if name.strip()}
        unknown = wanted - {s.id for s in scenarios}
        if unknown:
            raise GoldError(f"unknown scenario ids: {', '.join(sorted(unknown))}")
        chosen = [s for s in chosen if s.id in wanted]
    if not chosen:
        raise GoldError("no scenarios selected")
    return chosen


async def evaluate(
    args: argparse.Namespace, settings: Settings, env: dict[str, str]
) -> EvalRun:
    routing = load_routes(settings.models_path, settings.selected_path, env)
    for warning in routing.warnings:
        log.warning(warning)
    judge_id = routing.judge_id(args.judge)
    routing = measured_routing(routing, judge_id)
    scenarios = pick(load_scenarios(args.eval), args.screening, args.only)

    ledger = Ledger(args.budget_usd)
    cache = CallCache(settings.cache_path)
    verifier = Verifier.from_index(settings.index_path)
    async with httpx.AsyncClient() as client:
        providers = {
            entry.id: provider_for(entry, env[entry.api_key_env], client)
            for entry in routing.usable
        }
        router = Router(
            routing,
            providers,
            ledger,
            Limiter(),
            call_timeout_s=settings.call_timeout_s,
            cache=cache,
        )
        planner = Planner(
            router,
            Retriever(
                settings.index_path,
                load_embedder(settings.embed_model, settings.embed_cache_path),
            ),
            verifier,
            Prompts.load(settings.prompts_path),
            context_tokens=settings.draft_context_tokens,
            stop_on_quota=True,
        )
        evaluator = Evaluator(
            planner,
            Judge.load(router, settings.prompts_path, verifier),
            verifier,
            ledger,
            request_cap_usd=settings.per_request_max_usd,
        )
        log.info(
            "evaluating",
            extra={
                "fields": {
                    "scenarios": len(scenarios),
                    "models": {step: routing.routes[step].model for step in STEPS},
                    "judge": judge_id,
                }
            },
        )
        run = await evaluator.run(scenarios)

    about = {
        "eval": args.eval.as_posix(),
        "scenarios": len(scenarios),
        "models": {step: routing.routes[step].model for step in STEPS},
        "judge": judge_id,
        "cached_calls": cache.hits,
        "new_spend_usd": round(ledger.spent_usd, 6),
    }
    cache.close()
    out = report_path(args.out, run.complete)
    markdown = write_reports(run_json(run, about), out)
    log.info(
        "reports written",
        extra={"fields": {"json": str(out), "markdown": str(markdown)}},
    )
    return run


def summary_line(run: EvalRun) -> str:
    summary = run.summary()
    return (
        f"accuracy {summary.accuracy:.2f} | hallucination rate {summary.hallucination_rate:.2f} | "
        f"cost per answer ${summary.cost_per_answer_usd:.5f} | "
        f"latency p50 {summary.p50_latency_ms / 1000:.1f} s, p95 {summary.p95_latency_ms / 1000:.1f} s | "
        f"judge ${run.judge_cost_usd:.5f}"
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv(find_dotenv(usecwd=True))
    env = dict(os.environ)
    try:
        settings = Settings.from_env(env)
    except ConfigError as error:
        print(f"evaluate: {error}", file=sys.stderr)
        return 2
    logs.configure(settings.log_level)
    args = parse_args(argv)
    try:
        run = asyncio.run(evaluate(args, settings, env))
    except (ConfigError, GoldError, IndexMissing) as error:
        print(f"evaluate: {error}", file=sys.stderr)
        return 2
    if run.complete:
        print(summary_line(run))
        return 0
    print(
        f"stopped early: {run.stopped_because}. Run again to resume.",
        file=sys.stderr,
    )
    if run.results:
        print(
            f"partial, {len(run.results)} answers: {summary_line(run)}", file=sys.stderr
        )
    print(
        f"this run's report is in {report_path(args.out, complete=False)}; "
        f"{args.out} was left as it was",
        file=sys.stderr,
    )
    return INCOMPLETE
