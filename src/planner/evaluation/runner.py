"""Run the evaluation set through the pipeline and score every answer.

Scenarios run one at a time, and each answer is judged while the next one is
being planned, so the pipeline model and the judge model work side by side.

A run stops cleanly, keeping what it has, when the total budget is spent or a
model's quota is gone. Every model reply is cached, so running the same
command again later picks up where it stopped without paying twice.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from planner.api.schemas import Answer, PlanResponse
from planner.core.config import STEPS, Routing, StepRoute
from planner.core.pipeline import (
    ModelOutputInvalid,
    Planner,
    PlanOutcome,
    out_of_quota,
)
from planner.evaluation.gold import Scenario
from planner.evaluation.judge import JUDGE_STEP, Judge, JudgeFailed
from planner.evaluation.measures import (
    AnswerRecord,
    PointResult,
    Scored,
    Summary,
    answer_items,
    raw_draft_flags,
    summarize,
)
from planner.llm.ledger import BudgetExceeded, Ledger
from planner.llm.router import AllModelsFailed, DeadlineExceeded
from planner.verify.citations import Verifier

log = logging.getLogger(__name__)

# Evaluation waits for the configured model's per-minute window instead of
# falling back, so an answer may queue for a few minutes on a free tier.
ANSWER_DEADLINE_S = 900.0


class RunStopped(Exception):
    """The run cannot go on now: budget spent or a quota gone."""


def measured_routing(routing: Routing, judge_id: str) -> Routing:
    """The configured model on each step with no fallbacks, plus the judge.

    Without fallbacks every score belongs to the model named for the step.
    """
    routes = {step: StepRoute(model=routing.routes[step].model) for step in STEPS}
    routes[JUDGE_STEP] = StepRoute(model=judge_id)
    return Routing(usable=routing.usable, routes=routes, warnings=routing.warnings)


@dataclass
class ScenarioResult:
    scenario: Scenario
    status: Literal["answered", "failed"]
    record: AnswerRecord
    response: PlanResponse | None = None
    error: str | None = None
    queued_ms: int = 0
    repaired: bool = False
    # (claims, claims failing the code check) in the draft before verify.
    raw_draft: tuple[int, int] | None = None
    step_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class EvalRun:
    results: list[ScenarioResult] = field(default_factory=list)
    stopped_because: str | None = None
    judge_cost_usd: float = 0.0
    judge_calls: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0

    @property
    def complete(self) -> bool:
        return self.stopped_because is None

    def summary(self) -> Summary:
        return summarize([result.record for result in self.results])


class Evaluator:
    def __init__(
        self,
        planner: Planner,
        judge: Judge,
        verifier: Verifier,
        ledger: Ledger,
        *,
        request_cap_usd: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.planner = planner
        self.judge = judge
        self.verifier = verifier
        self.ledger = ledger
        self.request_cap_usd = request_cap_usd
        self.clock = clock

    async def run(self, scenarios: Sequence[Scenario]) -> EvalRun:
        run = EvalRun()
        judging: asyncio.Task[ScenarioResult] | None = None
        try:
            for scenario in scenarios:
                planned = await self._plan(scenario)
                if judging is not None:
                    run.results.append(await judging)
                judging = asyncio.create_task(self._judge(planned))
            if judging is not None:
                run.results.append(await judging)
                judging = None
        except RunStopped as stop:
            run.stopped_because = str(stop)
            log.warning("evaluation stopped: %s", stop)
            if judging is not None:
                # Judge what was already planned; its replies are cached either way.
                try:
                    run.results.append(await judging)
                except RunStopped:
                    pass
        run.judge_cost_usd = self.judge.spent_usd
        run.judge_calls = self.judge.calls
        run.judge_input_tokens = self.judge.input_tokens
        run.judge_output_tokens = self.judge.output_tokens
        return run

    async def _plan(self, scenario: Scenario) -> ScenarioResult:
        budget = self.ledger.open_request(self.request_cap_usd)
        started = self.clock()
        try:
            outcome = await self.planner.plan(
                scenario.scenario, budget, started + ANSWER_DEADLINE_S
            )
        except (AllModelsFailed, BudgetExceeded) as error:
            if _is_stop(error):
                raise RunStopped(f"{scenario.id}: {_reason(error)}") from error
            return self._failed(scenario, error, budget.spent_usd, started)
        except (ModelOutputInvalid, DeadlineExceeded) as error:
            return self._failed(scenario, error, budget.spent_usd, started)
        return _answered(scenario, outcome, self.verifier)

    def _failed(
        self, scenario: Scenario, error: Exception, cost_usd: float, started: float
    ) -> ScenarioResult:
        """A failed answer covers nothing but still counts, with what it cost."""
        log.warning("scenario %s failed: %s", scenario.id, error)
        missed = Scored(
            points=[
                PointResult(point.section, point.point, False, ())
                for point in scenario.key_points
            ]
        )
        latency = round((self.clock() - started) * 1000)
        return ScenarioResult(
            scenario,
            "failed",
            AnswerRecord(missed, cost_usd, latency),
            error=f"{type(error).__name__}: {error}",
        )

    async def _judge(self, planned: ScenarioResult) -> ScenarioResult:
        if planned.response is None:
            return planned
        answer = Answer.model_validate(planned.response.model_dump(exclude={"usage"}))
        items = answer_items(answer, self.verifier)
        budget = self.ledger.open_request(self.request_cap_usd)
        try:
            scored = await self.judge.score(
                planned.scenario.scenario,
                items,
                planned.scenario.key_points,
                budget,
                self.clock() + ANSWER_DEADLINE_S,
            )
        except (AllModelsFailed, BudgetExceeded) as error:
            if _is_stop(error):
                raise RunStopped(
                    f"judge on {planned.scenario.id}: {_reason(error)}"
                ) from error
            scored = _not_judged(planned, error)
        except (JudgeFailed, DeadlineExceeded) as error:
            scored = _not_judged(planned, error)
        planned.record = AnswerRecord(
            scored, planned.record.cost_usd, planned.record.latency_ms
        )
        return planned


def _answered(
    scenario: Scenario, outcome: PlanOutcome, verifier: Verifier
) -> ScenarioResult:
    usage = outcome.response.usage
    return ScenarioResult(
        scenario,
        "answered",
        # Scored for real once the judge has read it.
        AnswerRecord(
            Scored(judged=False), usage.cost_usd, usage.latency_ms - outcome.queued_ms
        ),
        response=outcome.response,
        queued_ms=outcome.queued_ms,
        repaired=outcome.repaired,
        step_tokens=outcome.step_tokens,
        raw_draft=(
            raw_draft_flags(outcome.draft, verifier)
            if outcome.draft is not None
            else None
        ),
    )


def _not_judged(planned: ScenarioResult, error: Exception) -> Scored:
    log.warning("judge failed on %s: %s", planned.scenario.id, error)
    planned.error = f"judge: {type(error).__name__}: {error}"
    return Scored(judged=False)


def _is_stop(error: Exception) -> bool:
    """Waiting will not fix these within a run: stop and resume later."""
    return out_of_quota(error)


def _reason(error: Exception) -> str:
    """The error with each model's own message, so a stop says which limit was hit."""
    if isinstance(error, AllModelsFailed):
        return f"{error} [{'; '.join(str(e) for e in error.errors)}]"
    return str(error)
