"""`optimize`: search models for analyze and draft, then write selected.yaml.

    optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

Spend goes through the same ledger class as the service, with its own spend
file, so a stopped search that is run again keeps counting against the same
budget. Model replies are cached, so a rerun repeats finished work for free.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import find_dotenv, load_dotenv

from planner.core import logs
from planner.core.config import ConfigError, ModelEntry, Routing, StepRoute, load_routes
from planner.core.pipeline import Planner
from planner.core.settings import Settings
from planner.core.steps import Prompts
from planner.docs.embed import load_embedder
from planner.docs.retrieve import IndexMissing, Retriever
from planner.evaluation.gold import GoldError, Scenario, load_scenarios
from planner.evaluation.judge import JUDGE_REPLY_TOKENS, JUDGE_STEP, Judge
from planner.evaluation.report import report_path
from planner.evaluation.runner import EvalRun, Evaluator
from planner.llm.base import CallRequest, CallResult, Provider
from planner.llm.cache import CallCache
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.providers import provider_for
from planner.llm.router import Router
from planner.optimize.budget import BudgetGuard, Estimator, by_id
from planner.optimize.report import markdown, write_csv, write_selected
from planner.optimize.search import Combo, Outcome, Search
from planner.verify.citations import Verifier

log = logging.getLogger("planner.optimize")

INCOMPLETE = 3
NO_CHOICE = 4
SPEND_FILE = "optimize-spend.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="optimize", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--eval", type=Path, required=True, help="scenarios .jsonl file"
    )
    parser.add_argument(
        "--min-quality", type=float, default=0.8, help="accuracy bar, 0 to 1"
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=5.0,
        help="hard stop on notional spend, judge included",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="how far below the bar a screened model may land and still go on",
    )
    parser.add_argument(
        "--judge", help="model id for the judge (default: the dearest model)"
    )
    parser.add_argument(
        "--max-calls", type=int, default=800, help="cap on new model calls in this run"
    )
    parser.add_argument(
        "--reset-budget",
        action="store_true",
        help="forget what earlier optimize runs spent",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="skip the baseline and runner-up full runs once a choice is made",
    )
    parser.add_argument("--csv", type=Path, default=Path("reports/optimize.csv"))
    args = parser.parse_args(argv)
    if not 0 < args.min_quality <= 1:
        parser.error("--min-quality must be above 0 and at most 1")
    if args.budget_usd <= 0 or args.margin < 0 or args.max_calls <= 0:
        parser.error(
            "--budget-usd and --max-calls must be positive, --margin not negative"
        )
    return args


@dataclass
class _Counted:
    """Counts calls that reach a provider; cached replies never get here."""

    inner: Provider
    tally: list[int]

    async def complete(self, request: CallRequest) -> CallResult:
        self.tally[0] += 1
        return await self.inner.complete(request)


async def optimize(
    args: argparse.Namespace, settings: Settings, env: dict[str, str]
) -> tuple[Outcome, list[ModelEntry], Estimator, str]:
    configured = load_routes(settings.models_path, settings.selected_path, env)
    models = configured.usable
    judge_id = configured.judge_id(args.judge)
    if not configured.entry(judge_id).fits_output(JUDGE_REPLY_TOKENS):
        raise ConfigError(
            f"judge {judge_id!r} cannot give {JUDGE_REPLY_TOKENS} output tokens in one call; "
            "choose another with --judge"
        )
    scenarios = load_scenarios(args.eval)
    screen = [s for s in scenarios if s.screening]
    if not screen:
        raise GoldError(f"{args.eval} marks no screening scenarios")

    spend = settings.state_path.parent / SPEND_FILE
    if args.reset_budget:
        spend.unlink(missing_ok=True)
    ledger = Ledger(args.budget_usd, spend)
    cache = CallCache(settings.cache_path)
    verifier = Verifier.from_index(settings.index_path)
    retriever = Retriever(
        settings.index_path,
        load_embedder(settings.embed_model, settings.embed_cache_path),
    )
    prompts = Prompts.load(settings.prompts_path)
    limiter = Limiter()
    tally = [0]
    estimator = Estimator(by_id(models), judge_id)
    guard = BudgetGuard(
        estimator, ledger, max_calls=args.max_calls, calls_made=lambda: tally[0]
    )

    async with httpx.AsyncClient() as client:
        providers: dict[str, Provider] = {
            m.id: _Counted(provider_for(m, env[m.api_key_env], client), tally)
            for m in models
        }

        async def run(combo: Combo, chosen: list[Scenario]) -> EvalRun:
            # No fallbacks: every score belongs to the models named in the combination.
            routes = {
                "analyze": StepRoute(model=combo.analyze),
                "draft": StepRoute(model=combo.draft),
                "repair": StepRoute(model=combo.draft),
                JUDGE_STEP: StepRoute(model=judge_id),
            }
            router = Router(
                Routing(usable=models, routes=routes),
                providers,
                ledger,
                limiter,
                call_timeout_s=settings.call_timeout_s,
                cache=cache,
            )
            planner = Planner(
                router,
                retriever,
                verifier,
                prompts,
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
                "run", extra={"fields": {"combo": str(combo), "scenarios": len(chosen)}}
            )
            result = await evaluator.run(chosen)
            summary = result.summary()
            log.info(
                "run done",
                extra={
                    "fields": {
                        "combo": str(combo),
                        "scenarios": len(chosen),
                        "complete": result.complete,
                        "accuracy": round(summary.accuracy, 4),
                        "cost_per_answer_usd": round(summary.cost_per_answer_usd, 6),
                        "spent_usd": round(ledger.spent_usd, 6),
                        "new_calls": tally[0],
                    }
                },
            )
            return result

        search = Search(
            models,
            screen,
            scenarios,
            bar=args.min_quality,
            margin=args.margin,
            run=run,
            guard=guard,
            judge_id=judge_id,
            compare=not args.no_compare,
        )
        outcome = await search.run()
    cache.close()
    return outcome, models, estimator, judge_id


def main(argv: list[str] | None = None) -> int:
    load_dotenv(find_dotenv(usecwd=True))
    env = dict(os.environ)
    try:
        settings = Settings.from_env(env)
    except ConfigError as error:
        print(f"optimize: {error}", file=sys.stderr)
        return 2
    logs.configure(settings.log_level)
    args = parse_args(argv)
    try:
        outcome, models, estimator, judge_id = asyncio.run(
            optimize(args, settings, env)
        )
    except (ConfigError, GoldError, IndexMissing) as error:
        print(f"optimize: {error}", file=sys.stderr)
        return 2

    chose = outcome.stopped_because is None and outcome.chosen is not None
    csv_path = report_path(args.csv, chose)
    write_csv(outcome.trials, csv_path)
    csv_path.with_suffix(".md").write_text(
        markdown(outcome, args.min_quality, judge_id), encoding="utf-8"
    )
    for message in outcome.messages:
        print(message)
    if not chose:
        print(
            f"optimize: this run's table is in {csv_path}; {args.csv} was left as it was",
            file=sys.stderr,
        )
    if outcome.stopped_because is not None:
        return INCOMPLETE
    if outcome.chosen is None:
        print(
            "optimize: nothing to select; selected.yaml left as it was", file=sys.stderr
        )
        return NO_CHOICE
    cost = {
        step: {m.id: estimator.step_usd(step, m.id) for m in models}
        for step in ("analyze", "draft")
    }
    write_selected(settings.selected_path, outcome, models, cost, args.min_quality)
    print(f"selected: {outcome.chosen.combo} -> {settings.selected_path}")
    return 0
