"""Spend accounting: reserve before every call, settle after it.

Amounts are kept as whole nano-dollars so totals stay exact no matter how many
calls finish at once or in which order.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

NANO = 1_000_000_000


class LedgerError(Exception):
    """Misuse of the ledger or an unreadable spend file."""


class BudgetExceeded(Exception):
    """A call would cross a spending cap, so it was never made."""

    def __init__(self, message: str, *, scope: Literal["request", "total"]) -> None:
        super().__init__(message)
        self.scope = scope


def to_nano(usd: float) -> int:
    if usd < 0:
        raise LedgerError(f"amount cannot be negative: {usd}")
    return round(usd * NANO)


@dataclass
class RequestBudget:
    """What one API request has spent and may still spend."""

    cap_nano: int
    reserved_nano: int = 0
    spent_nano: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 0

    @property
    def spent_usd(self) -> float:
        return self.spent_nano / NANO

    @property
    def committed_usd(self) -> float:
        return (self.spent_nano + self.reserved_nano) / NANO


@dataclass
class Reservation:
    budget: RequestBudget
    amount_nano: int
    settled: bool = False


class Ledger:
    """One per process. The service and the optimizer use the same class."""

    def __init__(self, total_budget_usd: float, state_path: Path | None = None) -> None:
        self.total_nano = to_nano(total_budget_usd)
        self.state_path = state_path
        # A plain lock is enough: nothing inside it awaits, and it also holds
        # if a caller ever uses threads.
        self._lock = threading.Lock()
        self.reserved_nano = 0
        self.spent_nano, self.input_tokens, self.output_tokens = self._load()

    @property
    def spent_usd(self) -> float:
        return self.spent_nano / NANO

    @property
    def committed_usd(self) -> float:
        return (self.spent_nano + self.reserved_nano) / NANO

    @property
    def remaining_usd(self) -> float:
        return max(self.total_nano - self.spent_nano - self.reserved_nano, 0) / NANO

    def open_request(self, cap_usd: float) -> RequestBudget:
        return RequestBudget(cap_nano=to_nano(cap_usd))

    def affordable_output(
        self, budget: RequestBudget, input_usd: float, usd_per_token: float
    ) -> int | None:
        """Output tokens this request can still pay for, None if output is free."""
        if usd_per_token <= 0:
            return None
        left = min(
            budget.cap_nano - budget.spent_nano - budget.reserved_nano,
            self.total_nano - self.spent_nano - self.reserved_nano,
        )
        return max(int((left / NANO - input_usd) / usd_per_token), 0)

    def check(self, budget: RequestBudget, amount_usd: float) -> None:
        """Raise BudgetExceeded if a call of this cost could not be made now."""
        self._refuse_over(budget, to_nano(amount_usd))

    def _refuse_over(self, budget: RequestBudget, amount: int) -> None:
        if budget.spent_nano + budget.reserved_nano + amount > budget.cap_nano:
            raise BudgetExceeded(
                "this request's cost cap would be crossed", scope="request"
            )
        if self.spent_nano + self.reserved_nano + amount > self.total_nano:
            raise BudgetExceeded("the total budget would be crossed", scope="total")

    def reserve(self, budget: RequestBudget, amount_usd: float) -> Reservation:
        """Hold the most a call could cost, or refuse before it is made."""
        amount = to_nano(amount_usd)
        with self._lock:
            self._refuse_over(budget, amount)
            budget.reserved_nano += amount
            budget.attempts += 1
            self.reserved_nano += amount
            self._save()
        return Reservation(budget=budget, amount_nano=amount)

    def settle(
        self,
        reservation: Reservation,
        *,
        cost_usd: float,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        """Swap the hold for what the call really cost (zero if nothing ran)."""
        cost = to_nano(cost_usd)
        with self._lock:
            if reservation.settled:
                raise LedgerError("reservation already settled")
            reservation.settled = True
            budget = reservation.budget
            budget.reserved_nano -= reservation.amount_nano
            budget.spent_nano += cost
            budget.input_tokens += input_tokens
            budget.output_tokens += output_tokens
            self.reserved_nano -= reservation.amount_nano
            self.spent_nano += cost
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self._save()

    def _load(self) -> tuple[int, int, int]:
        if self.state_path is None or not self.state_path.exists():
            return 0, 0, 0
        try:
            data = json.loads(self.state_path.read_text())
            return (
                int(data["spent_nano"]),
                int(data["input_tokens"]),
                int(data["output_tokens"]),
            )
        except (ValueError, KeyError, TypeError) as exc:
            # Starting from zero could spend the budget twice, so refuse instead.
            raise LedgerError(f"cannot read spend file {self.state_path}") from exc

    def _save(self) -> None:
        """Write spend plus open holds, so a crash mid-call counts the hold as spent."""
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "spent_nano": self.spent_nano + self.reserved_nano,
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                }
            )
        )
        os.replace(temporary, self.state_path)
