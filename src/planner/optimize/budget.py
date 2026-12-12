"""Estimate a run before it starts, and refuse runs the budget or call cap cannot cover.

Estimates use the tokens each step actually took so far: first for the same
model on that step, else for any model on that step, else a starting guess.
Cached replies cost nothing new, so estimates err high on a resumed run.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from planner.core.config import ModelEntry
from planner.evaluation.runner import EvalRun
from planner.llm.ledger import Ledger
from planner.optimize.search import Combo

# Starting guesses per answer (input, output), close to what the first full
# evaluation measured; replaced by measured numbers after the first run.
DEFAULT_TOKENS: dict[str, tuple[int, int]] = {
    "analyze": (1500, 300),
    "draft": (5000, 1300),
    "judge": (1100, 300),
}
# analyze, draft, at most one repair, and the judge.
CALLS_PER_ANSWER = 4


@dataclass
class _Seen:
    input_tokens: int = 0
    output_tokens: int = 0
    answers: int = 0

    def mean(self) -> tuple[float, float]:
        return self.input_tokens / self.answers, self.output_tokens / self.answers


@dataclass
class Estimator:
    models: dict[str, ModelEntry]
    judge_id: str
    seen: dict[tuple[str, str], _Seen] = field(default_factory=dict)

    def observe(self, combo: Combo, run: EvalRun) -> None:
        for result in run.results:
            if result.response is None:
                continue
            for step in ("analyze", "draft"):
                tokens = result.step_tokens.get(step, (0, 0))
                self._add(step, combo.model(step), tokens, 1)
        if run.judge_calls:
            self._add(
                "judge",
                self.judge_id,
                (run.judge_input_tokens, run.judge_output_tokens),
                run.judge_calls,
            )

    def pipeline_usd(self, combo: Combo) -> float:
        """Expected notional pipeline cost of one answer."""
        return sum(self._cost(step, combo.model(step)) for step in ("analyze", "draft"))

    def run_usd(self, combo: Combo, n_scenarios: int) -> float:
        """Expected cost of a run, judge included, since the budget pays for it."""
        per_answer = self.pipeline_usd(combo) + self._cost("judge", self.judge_id)
        return n_scenarios * per_answer

    def _add(
        self, step: str, model_id: str, tokens: tuple[int, int], answers: int
    ) -> None:
        seen = self.seen.setdefault((step, model_id), _Seen())
        seen.input_tokens += tokens[0]
        seen.output_tokens += tokens[1]
        seen.answers += answers

    def step_usd(self, step: str, model_id: str) -> float:
        """Expected cost of one answer's analyze or draft (with repair) on a model."""
        return self._cost(step, model_id)

    def _cost(self, step: str, model_id: str) -> float:
        input_tokens, output_tokens = self._tokens(step, model_id)
        return self.models[model_id].cost_usd(input_tokens, output_tokens)

    def _tokens(self, step: str, model_id: str) -> tuple[float, float]:
        own = self.seen.get((step, model_id))
        if own is not None and own.answers:
            return own.mean()
        others = [s for (k, _), s in self.seen.items() if k == step and s.answers]
        if others:
            answers = sum(s.answers for s in others)
            return (
                sum(s.input_tokens for s in others) / answers,
                sum(s.output_tokens for s in others) / answers,
            )
        return DEFAULT_TOKENS[step]


class BudgetGuard:
    """The optimizer's Guard: dollars through the shared ledger, plus a call cap."""

    def __init__(
        self,
        estimator: Estimator,
        ledger: Ledger,
        *,
        max_calls: int,
        calls_made: Callable[[], int],
    ) -> None:
        self.estimator = estimator
        self.ledger = ledger
        self.max_calls = max_calls
        self.calls_made = calls_made

    def check(self, combo: Combo, n_scenarios: int) -> tuple[float, str | None]:
        estimate = self.estimator.run_usd(combo, n_scenarios)
        remaining = self.ledger.remaining_usd
        if estimate > remaining:
            return estimate, (
                f"skipped: estimated ${estimate:.4f} is more than the "
                f"${remaining:.4f} left in the budget"
            )
        needed = n_scenarios * CALLS_PER_ANSWER
        if self.calls_made() + needed > self.max_calls:
            return estimate, (
                f"skipped: up to {needed} more calls would pass the cap of "
                f"{self.max_calls} ({self.calls_made()} made)"
            )
        return estimate, None

    def per_answer_usd(self, combo: Combo) -> float:
        return self.estimator.pipeline_usd(combo)

    def observe(self, combo: Combo, run: EvalRun) -> None:
        self.estimator.observe(combo, run)


def by_id(models: Sequence[ModelEntry]) -> dict[str, ModelEntry]:
    return {model.id: model for model in models}
