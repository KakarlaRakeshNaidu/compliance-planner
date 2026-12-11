from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import pytest

from planner.llm.ledger import BudgetExceeded, Ledger, LedgerError


def test_reserve_and_settle_records_actual_cost_and_tokens() -> None:
    ledger = Ledger(total_budget_usd=1.0)
    budget = ledger.open_request(cap_usd=0.10)

    held = ledger.reserve(budget, 0.03)
    assert ledger.committed_usd == pytest.approx(0.03)
    assert budget.committed_usd == pytest.approx(0.03)

    ledger.settle(held, cost_usd=0.01, input_tokens=900, output_tokens=40)

    assert ledger.spent_usd == pytest.approx(0.01)
    assert ledger.committed_usd == pytest.approx(0.01)
    assert budget.spent_usd == pytest.approx(0.01)
    assert (budget.input_tokens, budget.output_tokens) == (900, 40)
    assert (ledger.input_tokens, ledger.output_tokens) == (900, 40)
    assert budget.attempts == 1


def test_request_cap_refuses_before_spending() -> None:
    ledger = Ledger(total_budget_usd=1.0)
    budget = ledger.open_request(cap_usd=0.05)
    ledger.reserve(budget, 0.04)

    with pytest.raises(BudgetExceeded) as caught:
        ledger.reserve(budget, 0.02)

    assert caught.value.scope == "request"
    assert ledger.committed_usd == pytest.approx(0.04)


def test_total_budget_refuses_across_requests() -> None:
    ledger = Ledger(total_budget_usd=0.05)
    first = ledger.open_request(cap_usd=0.05)
    second = ledger.open_request(cap_usd=0.05)
    ledger.reserve(first, 0.04)

    with pytest.raises(BudgetExceeded) as caught:
        ledger.reserve(second, 0.02)

    assert caught.value.scope == "total"


def test_releasing_a_failed_attempt_frees_its_hold() -> None:
    ledger = Ledger(total_budget_usd=1.0)
    budget = ledger.open_request(cap_usd=0.05)
    held = ledger.reserve(budget, 0.04)

    # A call the provider rejected before doing any work costs nothing.
    ledger.settle(held, cost_usd=0.0, input_tokens=0, output_tokens=0)
    ledger.reserve(budget, 0.04)

    assert budget.attempts == 2
    assert ledger.spent_usd == 0


def test_a_reservation_settles_only_once() -> None:
    ledger = Ledger(total_budget_usd=1.0)
    held = ledger.reserve(ledger.open_request(cap_usd=0.1), 0.01)
    ledger.settle(held, cost_usd=0.01, input_tokens=1, output_tokens=1)

    with pytest.raises(LedgerError):
        ledger.settle(held, cost_usd=0.01, input_tokens=1, output_tokens=1)


def test_actual_cost_above_the_hold_is_still_recorded() -> None:
    # A provider can bill more than estimated; the ledger records the truth
    # so the next reservation sees it.
    ledger = Ledger(total_budget_usd=0.05)
    budget = ledger.open_request(cap_usd=0.05)
    held = ledger.reserve(budget, 0.01)
    ledger.settle(held, cost_usd=0.03, input_tokens=10, output_tokens=10)

    assert ledger.spent_usd == pytest.approx(0.03)
    with pytest.raises(BudgetExceeded):
        ledger.reserve(budget, 0.03)


def test_totals_are_exact_under_parallel_load() -> None:
    ledger = Ledger(total_budget_usd=0.5)
    costs = [random.Random(seed).uniform(0.0001, 0.003) for seed in range(400)]
    granted: list[float] = []
    refused = 0

    async def one_call(cost: float) -> None:
        nonlocal refused
        budget = ledger.open_request(cap_usd=0.05)
        try:
            held = ledger.reserve(budget, cost * 2)
        except BudgetExceeded:
            refused += 1
            return
        await asyncio.sleep(0)
        ledger.settle(held, cost_usd=cost, input_tokens=100, output_tokens=10)
        granted.append(cost)

    async def run_all() -> None:
        await asyncio.gather(*(one_call(c) for c in costs))

    asyncio.run(run_all())

    # Every granted call is counted exactly once, whatever order they finished in.
    assert ledger.spent_nano == sum(round(c * 1e9) for c in granted)
    assert ledger.input_tokens == 100 * len(granted)
    assert ledger.spent_usd <= 0.5
    assert refused > 0
    assert len(granted) + refused == len(costs)


def test_spend_survives_a_restart(tmp_path: Path) -> None:
    state = tmp_path / "state" / "spend.json"
    first = Ledger(total_budget_usd=1.0, state_path=state)
    held = first.reserve(first.open_request(cap_usd=0.1), 0.05)
    first.settle(held, cost_usd=0.02, input_tokens=5, output_tokens=5)

    restarted = Ledger(total_budget_usd=1.0, state_path=state)

    assert restarted.spent_usd == pytest.approx(0.02)


def test_unfinished_reservation_counts_as_spent_after_a_crash(tmp_path: Path) -> None:
    state = tmp_path / "spend.json"
    crashed = Ledger(total_budget_usd=1.0, state_path=state)
    crashed.reserve(crashed.open_request(cap_usd=0.1), 0.04)
    # The process dies here, before the call is settled.

    restarted = Ledger(total_budget_usd=1.0, state_path=state)

    assert restarted.spent_usd == pytest.approx(0.04)


def test_state_file_holds_no_more_than_numbers(tmp_path: Path) -> None:
    state = tmp_path / "spend.json"
    ledger = Ledger(total_budget_usd=1.0, state_path=state)
    held = ledger.reserve(ledger.open_request(cap_usd=0.1), 0.01)
    ledger.settle(held, cost_usd=0.01, input_tokens=3, output_tokens=4)

    assert set(json.loads(state.read_text())) == {
        "spent_nano",
        "input_tokens",
        "output_tokens",
    }


def test_unreadable_state_file_stops_startup(tmp_path: Path) -> None:
    state = tmp_path / "spend.json"
    state.write_text("not json")

    with pytest.raises(LedgerError):
        Ledger(total_budget_usd=1.0, state_path=state)


def test_negative_amounts_are_rejected() -> None:
    ledger = Ledger(total_budget_usd=1.0)
    budget = ledger.open_request(cap_usd=0.1)

    with pytest.raises(LedgerError):
        ledger.reserve(budget, -0.01)
