from __future__ import annotations

import pytest

from planner.verify.support import doubts

TAT = "TAT is defined as T+10 working days for Algo registration requests."
FROZEN = "No modification shall be allowed for registered Blackbox algos."


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("Do not modify the logic of a registered black-box algorithm.", FROZEN),
        ("The exchange takes T+10 working days for an algo registration.", TAT),
        ("Keep records for at least five years.", "Records are kept for 5 years."),
    ],
)
def test_a_faithful_step_raises_no_doubt(text: str, quote: str) -> None:
    assert doubts(text, [quote], "") == []


@pytest.mark.parametrize(
    ("text", "quote", "reason"),
    [
        ("The broker must register algos within T+10 working days.", TAT, "turnaround"),
        (
            "Keep records for 7 years.",
            "Records are kept for 5 years.",
            "do not state 7",
        ),
        ("Send weekly summaries to every subscriber by email.", FROZEN, "wording"),
        (
            "Register as a Research Analyst with the exchange.",
            "Any analyst shall register as a Research Analyst first.",
            "do not mention the exchange",
        ),
    ],
)
def test_a_step_its_quote_does_not_back_is_doubted(
    text: str, quote: str, reason: str
) -> None:
    assert any(reason in doubt for doubt in doubts(text, [quote], ""))
