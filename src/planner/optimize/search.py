"""Find the cheapest models for analyze and draft that still meet the quality bar.

1. Baseline: on each step, the dearest model whose limits let it give that
   step's full output, run on the screening subset. If it misses the bar
   there, say so at once.
2. Swaps: for each step, try every other model while the other step keeps the
   baseline model. A model survives for a step if its screen accuracy is
   within a small margin of the bar.
3. Full set: run the baseline (the "before" cost), then every combination of
   survivors, cheapest measured cost first. Stop at the first that meets the
   bar, and run one runner-up for comparison if the budget allows.
4. If nothing meets the bar, say so and keep the best combination found.
   When no model survived the screen, the best screened combination is also
   run on the full set, so "best found" compares full-set numbers and is not
   the baseline by default.

Repair is not searched: it runs only when verify fails, so a small subset
cannot measure it. It always uses the draft step's model.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from planner.core.config import ConfigError, ModelEntry
from planner.core.steps import ANALYZE_MAX_OUTPUT, DRAFT_MAX_OUTPUT, REPAIR_MAX_OUTPUT
from planner.evaluation.gold import Scenario
from planner.evaluation.measures import Summary
from planner.evaluation.runner import EvalRun

SEARCHED = ("analyze", "draft")
# The most output a step may ask for. Repair runs on the draft model, so the
# draft step must also fit repair's cap.
STEP_OUTPUT = {
    "analyze": ANALYZE_MAX_OUTPUT,
    "draft": max(DRAFT_MAX_OUTPUT, REPAIR_MAX_OUTPUT),
}


@dataclass(frozen=True)
class Combo:
    analyze: str
    draft: str

    def model(self, step: str) -> str:
        return self.analyze if step == "analyze" else self.draft

    def swap(self, step: str, model_id: str) -> Combo:
        if step == "analyze":
            return Combo(model_id, self.draft)
        return Combo(self.analyze, model_id)

    def __str__(self) -> str:
        return f"analyze={self.analyze} draft={self.draft}"


@dataclass
class Trial:
    stage: Literal["screen", "full"]
    combo: Combo
    n_scenarios: int
    estimate_usd: float
    status: Literal["ran", "skipped", "stopped"]
    summary: Summary | None = None
    note: str = ""

    def meets(self, bar: float) -> bool:
        return self.summary is not None and self.summary.accuracy >= bar


class Guard(Protocol):
    """Estimates each run before it starts and says why it must be skipped."""

    def check(self, combo: Combo, n_scenarios: int) -> tuple[float, str | None]: ...

    def per_answer_usd(self, combo: Combo) -> float: ...

    def observe(self, combo: Combo, run: EvalRun) -> None: ...


RunFn = Callable[[Combo, Sequence[Scenario]], Awaitable[EvalRun]]


@dataclass
class Outcome:
    baseline: Combo
    trials: list[Trial] = field(default_factory=list)
    # Per step, the models whose screen accuracy was within the margin.
    survivors: dict[str, list[str]] = field(default_factory=dict)
    chosen: Trial | None = None
    passed: bool = False
    stopped_because: str | None = None
    messages: list[str] = field(default_factory=list)

    def full(self, combo: Combo) -> Trial | None:
        for trial in self.trials:
            if trial.stage == "full" and trial.combo == combo and trial.summary:
                return trial
        return None


def dearest(models: Sequence[ModelEntry]) -> ModelEntry:
    """Price stands in for capability, so no model name is written in code."""
    return max(
        models,
        key=lambda m: (
            m.price_per_million_tokens.output,
            m.price_per_million_tokens.input,
            m.id,
        ),
    )


def capable(models: Sequence[ModelEntry], step: str) -> list[ModelEntry]:
    """Models whose limits allow one call of the step's full output size."""
    return [m for m in models if m.fits_output(STEP_OUTPUT[step])]


class _Stopped(Exception):
    pass


class Search:
    def __init__(
        self,
        models: Sequence[ModelEntry],
        screen: Sequence[Scenario],
        full: Sequence[Scenario],
        *,
        bar: float,
        margin: float,
        run: RunFn,
        guard: Guard,
    ) -> None:
        self.models = list(models)
        self.capable = {step: capable(models, step) for step in SEARCHED}
        for step, fit in self.capable.items():
            if not fit:
                raise ConfigError(f"no configured model can answer the {step} step")
        self.screen = list(screen)
        self.full_set = list(full)
        self.bar = bar
        self.margin = margin
        self.run_fn = run
        self.guard = guard

    async def run(self) -> Outcome:
        outcome = Outcome(
            baseline=Combo(
                dearest(self.capable["analyze"]).id, dearest(self.capable["draft"]).id
            )
        )
        try:
            await self._search(outcome)
        except _Stopped as stop:
            outcome.stopped_because = str(stop)
            outcome.messages.append(
                f"stopped: {stop}. Run the same command again to resume from the cache."
            )
            return outcome
        self._choose(outcome)
        return outcome

    async def _search(self, outcome: Outcome) -> None:
        baseline = outcome.baseline
        first = await self._try(outcome, "screen", baseline, self.screen)
        survivors: dict[str, list[str]] = {step: [] for step in SEARCHED}
        if first.summary is not None:
            if first.summary.accuracy < self.bar:
                outcome.messages.append(
                    f"the baseline ({baseline}) misses the bar on the screen: "
                    f"accuracy {first.summary.accuracy:.2f} < {self.bar:.2f}"
                )
            if self._survives(first):
                for step in SEARCHED:
                    survivors[step].append(baseline.model(step))

        for step in SEARCHED:
            for model in self.capable[step]:
                if model.id == baseline.model(step):
                    continue
                trial = await self._try(
                    outcome, "screen", baseline.swap(step, model.id), self.screen
                )
                if self._survives(trial):
                    survivors[step].append(model.id)
        outcome.survivors = survivors

        # The full-set baseline is the "before" cost, whatever happens next.
        await self._try(outcome, "full", baseline, self.full_set)
        candidates = sorted(
            {Combo(a, d) for a in survivors["analyze"] for d in survivors["draft"]},
            key=lambda c: (self.guard.per_answer_usd(c), str(c)),
        )
        if not candidates:
            outcome.messages.append(
                f"no model came within {self.margin:.2f} of the bar on the screen"
            )
            best = self._best_screened(outcome)
            if best is not None:
                await self._try(
                    outcome, "full", best.combo, self.full_set, "best on the screen"
                )
            return
        for position, combo in enumerate(candidates):
            trial = outcome.full(combo) or await self._try(
                outcome, "full", combo, self.full_set
            )
            if trial.meets(self.bar):
                outcome.chosen, outcome.passed = trial, True
                if position + 1 < len(candidates):
                    runner_up = candidates[position + 1]
                    if outcome.full(runner_up) is None:
                        await self._try(
                            outcome, "full", runner_up, self.full_set, "runner-up"
                        )
                return

    async def _try(
        self,
        outcome: Outcome,
        stage: Literal["screen", "full"],
        combo: Combo,
        scenarios: list[Scenario],
        note: str = "",
    ) -> Trial:
        estimate, refusal = self.guard.check(combo, len(scenarios))
        if refusal is not None:
            trial = Trial(
                stage, combo, len(scenarios), estimate, "skipped", note=refusal
            )
            outcome.trials.append(trial)
            return trial
        run = await self.run_fn(combo, scenarios)
        self.guard.observe(combo, run)
        if not run.complete:
            outcome.trials.append(
                Trial(
                    stage,
                    combo,
                    len(scenarios),
                    estimate,
                    "stopped",
                    note=run.stopped_because or "",
                )
            )
            raise _Stopped(run.stopped_because or "the run stopped")
        trial = Trial(
            stage, combo, len(scenarios), estimate, "ran", run.summary(), note
        )
        outcome.trials.append(trial)
        return trial

    def _best_screened(self, outcome: Outcome) -> Trial | None:
        """The screened combination, other than the baseline, that beat it."""
        screened = [
            t for t in outcome.trials if t.stage == "screen" and t.summary is not None
        ]
        base = next((t for t in screened if t.combo == outcome.baseline), None)
        others = [t for t in screened if t.combo != outcome.baseline]
        if not others:
            return None
        best = max(
            others,
            key=lambda t: (
                t.summary.accuracy,  # type: ignore[union-attr]
                -t.summary.cost_per_answer_usd,  # type: ignore[union-attr]
            ),
        )
        if base is not None and base.summary.accuracy >= best.summary.accuracy:  # type: ignore[union-attr]
            return None
        return best

    def _survives(self, trial: Trial) -> bool:
        return (
            trial.summary is not None
            and trial.summary.accuracy >= self.bar - self.margin
        )

    def _choose(self, outcome: Outcome) -> None:
        if outcome.passed:
            return
        ran = [t for t in outcome.trials if t.summary is not None]
        full = [t for t in ran if t.stage == "full"] or ran
        if not full:
            outcome.messages.append("no run could be made within the budget")
            return
        best = max(
            full,
            key=lambda t: (
                t.summary.accuracy,  # type: ignore[union-attr]
                -t.summary.cost_per_answer_usd,  # type: ignore[union-attr]
            ),
        )
        outcome.chosen = best
        outcome.messages.append(
            f"nothing met --min-quality {self.bar:.2f}; best found: {best.combo} "
            f"with accuracy {best.summary.accuracy:.2f} on {best.n_scenarios} scenarios"  # type: ignore[union-attr]
        )
