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
            return 1.0, "over budget"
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
        ("full", Combo(S, M)),  # cheapest survivor combination passes
        ("full", Combo(L, L)),  # baseline on the full set: the "before" cost
        ("full", Combo(S, L)),  # the next cheapest, as a runner-up for the table
    ]
    assert outcome.survivors == {"analyze": [L, S], "draft": [L, M]}
    assert outcome.passed and outcome.chosen is not None
    assert outcome.chosen.combo == Combo(S, M)
    assert outcome.messages == []


@pytest.mark.anyio
async def test_a_baseline_below_the_bar_is_reported_and_the_best_is_kept() -> None:
    # Two screen scenarios, so screen accuracy moves in steps of 0.5.
    script = Script({Combo(L, L): (0.0, 0.6), Combo(S, L): (0.5, 0.7)})
    outcome = await search(script).run()

    assert not outcome.passed
    assert outcome.messages[0].startswith(
        "the baseline (analyze=large draft=large) misses the bar"
    )
    assert any("no model came within" in m for m in outcome.messages)
    # Nothing survived, so the best screened combination also runs on the full set.
    assert script.made[-2:] == [("full", Combo(L, L)), ("full", Combo(S, L))]
    assert outcome.chosen is not None and outcome.chosen.combo == Combo(S, L)
    assert outcome.chosen.stage == "full"
    assert outcome.chosen.note == "best on the screen"
    assert "nothing met --min-quality 0.80" in outcome.messages[-1]


@pytest.mark.anyio
async def test_with_nothing_better_on_the_screen_only_the_baseline_runs_in_full() -> (
    None
):
    script = Script({Combo(L, L): (0.5, 0.6), Combo(S, L): (0.0, 0.9)})
    outcome = await search(script).run()
    assert [c for stage, c in script.made if stage == "full"] == [Combo(L, L)]
    assert outcome.chosen is not None and outcome.chosen.combo == Combo(L, L)


@pytest.mark.anyio
async def test_a_run_the_budget_cannot_cover_is_skipped_and_the_search_goes_on() -> (
    None
):
    script = Script({Combo(L, L): (1.0, 1.0), Combo(L, M): (1.0, 1.0)})
    guard = OpenGuard(refuse={(len(SCREEN), Combo(S, L))})
    outcome = await search(script, guard).run()

    skipped = [t for t in outcome.trials if t.status == "skipped"]
    assert [(t.combo, t.note) for t in skipped] == [(Combo(S, L), "over budget")]
    assert ("screen", Combo(S, L)) not in script.made
    assert outcome.passed and outcome.chosen is not None
    assert outcome.chosen.combo == Combo(L, M)


@pytest.mark.anyio
async def test_a_quota_stop_does_not_end_the_search() -> None:
    # The baseline's own model is out of quota; a cheaper pair still passes.
    script = Script({Combo(S, L): (0.9, 0.9)}, stop_at=Combo(L, L))
    outcome = await search(script).run()

    assert outcome.trials[0].status == "stopped"
    assert outcome.passed and outcome.stopped_because is None
    assert outcome.chosen is not None and outcome.chosen.combo == Combo(S, L)
    assert any("stopped at a quota" in message for message in outcome.messages)


@pytest.mark.anyio
async def test_no_choice_is_made_when_a_stopped_run_might_have_passed() -> None:
    script = Script({Combo(L, L): (0.5, 0.5)}, stop_at=Combo(M, L))
    outcome = await search(script).run()

    assert outcome.stopped_because == "tokens per day reached"
    assert outcome.chosen is None and not outcome.passed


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


@pytest.mark.anyio
async def test_a_quota_stop_in_the_comparison_keeps_the_choice() -> None:
    @dataclass
    class StopsBaselineInFull(Script):
        async def __call__(
            self, combo: Combo, scenarios: Sequence[Scenario]
        ) -> EvalRun:
            if combo == Combo(L, L) and len(scenarios) == len(FULL):
                return fake_run(0, 0, stopped="tokens per day reached")
            return await super().__call__(combo, scenarios)

    script = StopsBaselineInFull({Combo(L, L): (1.0, 1.0), Combo(L, S): (1.0, 1.0)})
    outcome = await search(script).run()

    assert outcome.passed and outcome.stopped_because is None
    assert outcome.chosen is not None and outcome.chosen.combo == Combo(L, S)
    assert "stopped at a quota" in outcome.messages[-1]


@pytest.mark.anyio
async def test_the_judge_does_not_draft_while_another_model_can() -> None:
    script = Script({Combo(L, M): (1.0, 1.0)})
    searcher = search(script)
    judged = Search(
        MODELS,
        SCREEN,
        FULL,
        bar=0.8,
        margin=0.1,
        run=script,
        guard=OpenGuard(),
        judge_id=L,
    )
    assert L in {m.id for m in searcher.capable["draft"]}
    outcome = await judged.run()
    assert outcome.baseline == Combo(L, M)
    assert all(combo.draft != L for _, combo in script.made)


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
    # The trial's status already says "skipped"; the note gives only the reason.
    assert not refusal.startswith("skipped")

    calls[0] = 10 - 2 * CALLS_PER_ANSWER + 1
    _, refusal = guard.check(Combo(S, S), 2)
    assert refusal is not None and "cap of 10" in refusal
    assert not refusal.startswith("skipped")


def test_spent_budget_leaves_less_room() -> None:
    ledger = Ledger(1.0)
    reservation = ledger.reserve(ledger.open_request(1.0), 0.25)
    ledger.settle(reservation, cost_usd=0.4, input_tokens=1, output_tokens=1)
    assert ledger.remaining_usd == pytest.approx(0.6)


def trial(stage: str, combo: Combo, accuracy: float, cost: float = 0.001, n: int = 5):  # type: ignore[no-untyped-def]
    from planner.optimize.search import Trial

    return Trial(stage, combo, n, 0.0, "ran", fake_run(accuracy, n, cost).summary())  # type: ignore[arg-type]


def test_fallbacks_put_passing_models_elsewhere_first_then_the_same_provider() -> None:
    from planner.optimize.report import fallbacks

    models = [
        priced("a", 1.0, "p1"),
        priced("b", 2.0, "p1"),
        priced("c", 3.0, "p2"),
        priced("d", 0.5, "p2"),
    ]
    cost = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 0.5}
    # c and d are on another provider, but only c passed; b shares a's provider.
    assert fallbacks("draft", "a", ["a", "c"], models, cost) == ["c", "b"]
    assert fallbacks("draft", "c", ["a", "c"], models, cost) == ["a", "d"]
    assert fallbacks("draft", "a", [], models[:1], {"a": 1.0}) == []


def test_reports_and_selection_are_written(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import csv

    from planner.core.config import load_selection
    from planner.optimize.report import (
        CSV_COLUMNS,
        before_after,
        markdown,
        write_csv,
        write_selected,
    )
    from planner.optimize.search import Outcome, Trial

    outcome = Outcome(
        baseline=Combo(L, L), survivors={"analyze": [L, S], "draft": [L, M]}
    )
    outcome.trials = [
        trial("screen", Combo(L, L), 1.0, n=2),
        Trial("screen", Combo(M, L), 2, 0.5, "skipped", note="over budget"),
        trial("full", Combo(L, L), 1.0, cost=0.01),
        trial("full", Combo(S, M), 0.8, cost=0.002),
    ]
    outcome.chosen, outcome.passed = outcome.trials[-1], True

    path = tmp_path / "optimize.csv"
    write_csv(outcome.trials, path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == CSV_COLUMNS
    assert rows[1]["status"] == "skipped" and rows[1]["accuracy"] == ""
    assert rows[3]["repair"] == M and rows[3]["n_scenarios"] == "5"

    assert before_after(outcome) == (
        "full set",
        pytest.approx(0.01),
        pytest.approx(0.002),
    )
    text = markdown(outcome, 0.8, L)
    assert "before $0.01000 (baseline), after $0.00200 (chosen)" in text
    assert "| skipped: over budget |" in text

    cost = {"analyze": {S: 0.1, M: 0.2, L: 0.8}, "draft": {S: 0.1, M: 0.2, L: 0.8}}
    selected = tmp_path / "selected.yaml"
    write_selected(selected, outcome, MODELS, cost, 0.8)
    loaded = load_selection(selected)
    assert loaded is not None
    assert loaded.steps["analyze"].model == S and loaded.steps["draft"].model == M
    assert loaded.steps["repair"] == loaded.steps["draft"]
    # All on one provider: the others follow, cheapest first.
    assert loaded.steps["draft"].fallbacks == [S, L]
    assert selected.read_text().startswith("# Written by optimize.")


def test_costs_are_compared_on_the_screen_when_the_baseline_has_no_full_run() -> None:
    from planner.optimize.report import before_after
    from planner.optimize.search import Outcome

    before, after = Combo(L, L), Combo(S, L)
    outcome = Outcome(
        baseline=before,
        trials=[
            trial("screen", before, 0.9, cost=0.003),
            trial("screen", after, 0.9, cost=0.002),
            trial("full", after, 0.9, cost=0.0025),
        ],
    )
    outcome.chosen = outcome.trials[-1]
    assert before_after(outcome) == (
        "screening scenarios",
        pytest.approx(0.003),
        pytest.approx(0.002),
    )


def output_capped(entry: ModelEntry, per_minute: int) -> ModelEntry:
    limits = entry.limits.model_copy(update={"output_tokens_per_minute": per_minute})
    return entry.model_copy(update={"limits": limits})


@pytest.mark.anyio
async def test_a_model_is_searched_only_on_steps_whose_output_it_can_give() -> None:
    from planner.core.config import ConfigError

    # The dearest model may give 1,000 output tokens a minute: enough to analyze, not to draft.
    capped = [SMALL, MEDIUM, output_capped(LARGE, 1000)]
    script = Script({Combo(L, M): (1.0, 1.0)})
    outcome = await search(script, models=capped).run()

    assert outcome.baseline == Combo(L, M)
    assert all(combo.draft != L for _, combo in script.made)
    assert ("screen", Combo(L, S)) in script.made and (
        "screen",
        Combo(S, M),
    ) in script.made

    with pytest.raises(ConfigError):
        search(script, models=[output_capped(LARGE, 1000)])


@pytest.mark.anyio
async def test_comparison_runs_can_be_skipped() -> None:
    script = Script({Combo(L, L): (1.0, 1.0), Combo(L, S): (1.0, 1.0)})
    searcher = Search(
        MODELS,
        SCREEN,
        FULL,
        bar=0.8,
        margin=0.1,
        run=script,
        guard=OpenGuard(),
        compare=False,
    )
    outcome = await searcher.run()
    assert outcome.passed
    assert [made for made in script.made if made[0] == "full"] == [
        ("full", Combo(L, S))
    ]
