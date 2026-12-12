from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest
from fakes import model_entry

from planner.core.config import ModelEntry
from planner.evaluation.gold import KeyPoint, Scenario
from planner.evaluation.measures import AnswerRecord, PointResult, Scored
from planner.evaluation.runner import EvalRun, ScenarioResult
from planner.llm.ledger import Ledger
from planner.optimize.budget import CALLS_PER_ANSWER, BudgetGuard, Estimator, by_id
from planner.optimize.search import Combo, Search, dearest


def priced(model_id: str, output: float, provider: str = "p1") -> ModelEntry:
    entry = model_entry(model_id, provider=provider)
    return entry.model_copy(
        update={
            "price_per_million_tokens": entry.price_per_million_tokens.model_copy(
                update={"input": output / 4, "output": output}
            )
        }
    )


SMALL, MEDIUM, LARGE = priced("small", 1.0), priced("medium", 2.0), priced("large", 8.0)
MODELS = [SMALL, MEDIUM, LARGE]


def scenario(n: int, screening: bool = False) -> Scenario:
    return Scenario(
        id=f"s{n}",
        kind="plan",
        screening=screening,
        scenario="x",
        key_points=[KeyPoint(section="open_questions", point="p")],
    )


FULL = [scenario(n, screening=n <= 2) for n in range(1, 6)]
SCREEN = [s for s in FULL if s.screening]


def fake_run(
    accuracy: float, n: int, cost: float = 0.001, stopped: str | None = None
) -> EvalRun:
    """n answers whose key points are covered in the given share."""
    covered = round(accuracy * n)
    results = [
        ScenarioResult(
            scenario(i),
            "answered",
            AnswerRecord(
                Scored([PointResult("open_questions", "p", i < covered, ())]),
                cost,
                1000,
            ),
        )
        for i in range(n)
    ]
    return EvalRun(results=results, stopped_because=stopped)


@dataclass
class Script:
    """Accuracy per combo (screen, full); records the order runs were made."""

    scores: dict[Combo, tuple[float, float]]
    stop_at: Combo | None = None
    made: list[tuple[str, Combo]] = field(default_factory=list)

    async def __call__(self, combo: Combo, scenarios: Sequence[Scenario]) -> EvalRun:
        stage = "screen" if len(scenarios) == len(SCREEN) else "full"
        self.made.append((stage, combo))
        if combo == self.stop_at:
            return fake_run(0, 0, stopped="tokens per day reached")
        screen, full = self.scores.get(combo, (0.0, 0.0))
        return fake_run(screen if stage == "screen" else full, len(scenarios))


@dataclass
class OpenGuard:
    """Allows everything except what `refuse` names; cost is the draft model's price."""

    refuse: set[tuple[int, Combo]] = field(default_factory=set)
    models: list[ModelEntry] = field(default_factory=lambda: MODELS)

    def check(self, combo: Combo, n_scenarios: int) -> tuple[float, str | None]:
        if (n_scenarios, combo) in self.refuse:
            return 1.0, "skipped: over budget"
        return 0.0, None

    def per_answer_usd(self, combo: Combo) -> float:
        prices = {m.id: m.price_per_million_tokens.output for m in self.models}
        return prices[combo.analyze] + prices[combo.draft]

    def observe(self, combo: Combo, run: EvalRun) -> None:
        pass


def search(
    script: Script, guard: OpenGuard | None = None, models: list[ModelEntry] = MODELS
) -> Search:
    return Search(
        models,
        SCREEN,
        FULL,
        bar=0.8,
        margin=0.1,
        run=script,
        guard=guard or OpenGuard(models=models),
    )


L, M, S = "large", "medium", "small"


@pytest.mark.anyio
async def test_the_search_runs_in_stages_and_stops_at_the_cheapest_pass() -> None:
    script = Script(
        {
            Combo(L, L): (1.0, 1.0),
            Combo(S, L): (1.0, 1.0),  # small survives for analyze
            Combo(M, L): (0.5, 0.5),  # medium does not
            Combo(L, S): (0.5, 0.0),  # small does not survive for draft
            Combo(L, M): (1.0, 0.8),  # medium survives for draft
            Combo(S, M): (0.0, 0.8),
        }
    )
    outcome = await search(script).run()

    assert script.made == [
        ("screen", Combo(L, L)),
        ("screen", Combo(S, L)),
        ("screen", Combo(M, L)),
        ("screen", Combo(L, S)),
        ("screen", Combo(L, M)),
        ("full", Combo(L, L)),  # baseline on the full set: the "before" cost
        ("full", Combo(S, M)),  # cheapest survivor combination passes
        ("full", Combo(S, L)),  # the next cheapest, as a runner-up for the table
    ]
    assert outcome.survivors == {"analyze": [L, S], "draft": [L, M]}
    assert outcome.passed and outcome.chosen is not None
    assert outcome.chosen.combo == Combo(S, M)
    assert outcome.messages == []


@pytest.mark.anyio
async def test_a_baseline_below_the_bar_is_reported_and_the_best_is_kept() -> None:
    script = Script({Combo(L, L): (0.6, 0.6), Combo(S, L): (0.65, 0.7)})
    outcome = await search(script).run()

    assert not outcome.passed
    assert outcome.messages[0].startswith(
        "the baseline (analyze=large draft=large) misses the bar"
    )
    assert any("no model came within" in m for m in outcome.messages)
    # Only the baseline ran on the full set, so it is the best found.
    assert outcome.chosen is not None and outcome.chosen.combo == Combo(L, L)
    assert outcome.chosen.stage == "full"
    assert "nothing met --min-quality 0.80" in outcome.messages[-1]


@pytest.mark.anyio
async def test_a_run_the_budget_cannot_cover_is_skipped_and_the_search_goes_on() -> (
    None
):
    script = Script({Combo(L, L): (1.0, 1.0), Combo(L, M): (1.0, 1.0)})
    guard = OpenGuard(refuse={(len(SCREEN), Combo(S, L))})
    outcome = await search(script, guard).run()

    skipped = [t for t in outcome.trials if t.status == "skipped"]
    assert [(t.combo, t.note) for t in skipped] == [
        (Combo(S, L), "skipped: over budget")
    ]
    assert ("screen", Combo(S, L)) not in script.made
    assert outcome.passed and outcome.chosen is not None
    assert outcome.chosen.combo == Combo(L, M)


@pytest.mark.anyio
async def test_a_quota_stop_ends_the_search_without_a_choice() -> None:
    script = Script({Combo(L, L): (1.0, 1.0)}, stop_at=Combo(M, L))
    outcome = await search(script).run()

    assert outcome.stopped_because == "tokens per day reached"
    assert outcome.chosen is None and not outcome.passed
    assert outcome.trials[-1].status == "stopped"
    assert script.made[-1] == ("screen", Combo(M, L))


@pytest.mark.anyio
async def test_any_models_file_works_without_code_changes() -> None:
    other = [priced("alpha", 3.0, "x"), priced("beta", 0.5, "y")]
    script = Script(
        {Combo("alpha", "alpha"): (1.0, 1.0), Combo("beta", "alpha"): (1.0, 1.0)}
    )
    outcome = await search(script, models=other).run()
    assert outcome.baseline == Combo("alpha", "alpha")
    assert outcome.chosen is not None and outcome.chosen.combo == Combo("beta", "alpha")

    alone = Script({Combo("alpha", "alpha"): (0.9, 0.9)})
    outcome = await search(alone, models=other[:1]).run()
    assert alone.made == [
        ("screen", Combo("alpha", "alpha")),
        ("full", Combo("alpha", "alpha")),
    ]
    assert outcome.passed


def test_the_baseline_is_the_dearest_model() -> None:
    assert dearest(MODELS).id == L


def tokened_run(
    steps: dict[str, tuple[int, int]], judge: tuple[int, int, int], n: int = 2
) -> EvalRun:
    run = fake_run(1.0, n)
    for result in run.results:
        result.step_tokens = dict(steps)
        result.response = object()  # type: ignore[assignment]
    run.judge_calls, run.judge_input_tokens, run.judge_output_tokens = judge
    return run


def test_estimates_use_measured_tokens_then_other_models_then_a_guess() -> None:
    estimator = Estimator(by_id(MODELS), judge_id=L)
    guess = estimator.run_usd(Combo(S, S), 1)
    assert guess > 0

    # Two answers: analyze 1000/100 and draft 4000/1000 each; judge 2 calls 800/200 in all.
    estimator.observe(
        Combo(S, M),
        tokened_run({"analyze": (1000, 100), "draft": (4000, 1000)}, (2, 800, 200)),
    )
    assert estimator.step_usd("analyze", S) == pytest.approx(SMALL.cost_usd(1000, 100))
    assert estimator.step_usd("draft", M) == pytest.approx(MEDIUM.cost_usd(4000, 1000))
    # Not seen on draft: medium's draft tokens at large's prices.
    assert estimator.step_usd("draft", L) == pytest.approx(LARGE.cost_usd(4000, 1000))
    judge = LARGE.cost_usd(400, 100)
    assert estimator.run_usd(Combo(S, M), 3) == pytest.approx(
        3 * (SMALL.cost_usd(1000, 100) + MEDIUM.cost_usd(4000, 1000) + judge)
    )


def test_the_guard_refuses_runs_past_the_budget_or_the_call_cap() -> None:
    estimator = Estimator(by_id(MODELS), judge_id=L)
    per_run = estimator.run_usd(Combo(L, L), 2)
    calls = [0]
    guard = BudgetGuard(
        estimator, Ledger(per_run * 1.5), max_calls=10, calls_made=lambda: calls[0]
    )

    estimate, refusal = guard.check(Combo(L, L), 2)
    assert estimate == pytest.approx(per_run) and refusal is None
    _, refusal = guard.check(Combo(L, L), 4)
    assert refusal is not None and "left in the budget" in refusal

    calls[0] = 10 - 2 * CALLS_PER_ANSWER + 1
    _, refusal = guard.check(Combo(S, S), 2)
    assert refusal is not None and "cap of 10" in refusal


def test_spent_budget_leaves_less_room() -> None:
    ledger = Ledger(1.0)
    reservation = ledger.reserve(ledger.open_request(1.0), 0.25)
    ledger.settle(reservation, cost_usd=0.4, input_tokens=1, output_tokens=1)
    assert ledger.remaining_usd == pytest.approx(0.6)
