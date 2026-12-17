from __future__ import annotations

import json
from pathlib import Path

import pytest
from fakes import FakeClock, ScriptedProvider, model_entry, ok, routing

from planner.api.schemas import Answer, Citation, NotAllowed, OpenQuestion, PlanStep
from planner.evaluation.gold import KeyPoint
from planner.evaluation.judge import Judge, JudgeFailed
from planner.evaluation.measures import (
    AnswerRecord,
    PointResult,
    Scored,
    answer_items,
    percentile,
    point_result,
    raw_draft_flags,
    summarize,
)
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import Router
from planner.verify.citations import Verifier

PROMPTS = Path(__file__).parents[1] / "prompts"
RULE = "The broker shall obtain an undertaking from every tech-savvy client"
BAN = "No broker shall share a static IP address between two clients"
VERIFIER = Verifier(
    {"a.pdf": [f"Intro. {RULE} before access."], "b.pdf": [f"{BAN} at any time."]},
    {"a.pdf": "in_force", "b.pdf": "in_force"},
)


def cite(document: str, quote: str) -> Citation:
    return Citation(document=document, page=1, quote=quote)


def step(*citations: Citation, text: str = "Take the undertaking") -> PlanStep:
    return PlanStep(step=text, why="required", citations=list(citations))


ANSWER = Answer(
    plan=[
        step(cite("a.pdf", RULE)),
        step(text="Register the app"),
        # One word changed: close, but not on the page.
        step(cite("a.pdf", RULE.replace("every", "each")), text="Undertake"),
    ],
    not_allowed=[
        NotAllowed(
            what="Shared IP", alternative="One IP each", citations=[cite("b.pdf", BAN)]
        )
    ],
    open_questions=[
        OpenQuestion(question="Which Python version?", why_unclear="silent")
    ],
)


def test_items_are_labelled_and_only_exact_quotes_count_as_on_the_page() -> None:
    items = answer_items(ANSWER, VERIFIER)
    assert [(i.id, i.section) for i in items] == [
        ("P1", "plan"),
        ("P2", "plan"),
        ("P3", "plan"),
        ("N1", "not_allowed"),
        ("Q1", "open_questions"),
    ]
    assert [len(i.on_page) for i in items] == [1, 0, 0, 1, 0]
    assert [i.cited for i in items] == [True, False, True, True, False]
    assert raw_draft_flags(ANSWER, VERIFIER) == (4, 2)


def point(section: str, documents: tuple[str, ...] = ("a.pdf",)) -> KeyPoint:
    citations = [cite(d, RULE if d == "a.pdf" else BAN) for d in documents]
    return KeyPoint(section=section, point="x", citations=citations)  # type: ignore[arg-type]


def test_a_point_counts_only_in_its_section_and_with_its_document() -> None:
    items = answer_items(ANSWER, VERIFIER)
    assert point_result(point("plan"), items, ["P1"]).covered
    # Right section, but the item cites nothing on the page.
    assert not point_result(point("plan"), items, ["P2"]).covered
    # Right document, wrong section.
    assert not point_result(point("not_allowed"), items, ["P1"]).covered
    # Right section, another document.
    assert not point_result(point("plan", ("b.pdf",)), items, ["P1"]).covered
    assert point_result(point("not_allowed", ("b.pdf",)), items, ["P1", "N1"]).covered
    # Open questions have no citations, so only the section is checked.
    assert point_result(point("open_questions", ()), items, ["Q1"]).covered
    assert not point_result(point("plan"), items, ["Z9"]).covered


def test_another_document_in_force_proves_a_point_if_its_quote_supports_it() -> None:
    items = answer_items(ANSWER, VERIFIER)
    expected_elsewhere = point("plan", ("b.pdf",))

    def result(status: str, current: frozenset[str] = VERIFIER.in_force) -> PointResult:
        claims = {"P1": status}
        return point_result(
            expected_elsewhere,
            items,
            ["P1"],
            claims=claims,  # type: ignore[arg-type]
            current=current,
        )

    assert result("supported").covered
    assert not result("supported").expected_document  # the strict share says no
    assert not result("unsupported").covered
    # The only document it cites is no longer in force.
    assert not result("supported", current=frozenset({"b.pdf"})).covered


def test_percentile_is_the_nearest_rank() -> None:
    values = list(range(1, 21))
    assert (percentile(values, 50), percentile(values, 95)) == (10, 19)
    assert percentile([7], 95) == 7
    assert percentile([], 50) == 0


def record(
    covered: list[bool], claims: list[str], cost: float, ms: int, judged: bool = True
) -> AnswerRecord:
    points = [PointResult("plan", "x", c, ()) for c in covered]
    statuses = {f"P{n}": s for n, s in enumerate(claims, 1)}
    return AnswerRecord(Scored(points, statuses, judged), cost, ms)  # type: ignore[arg-type]


def test_summary_gives_the_four_measures() -> None:
    summary = summarize(
        [
            record([True, False], ["supported", "no_citation"], 0.002, 1000),
            record([True, True], ["supported", "unsupported"], 0.004, 3000),
            # No usable judge reply: out of accuracy and hallucination, still in cost and time.
            record([False], ["not_on_page"], 0.003, 2000, judged=False),
        ]
    )
    assert summary.accuracy == pytest.approx(3 / 4)
    assert summary.hallucination_rate == pytest.approx(2 / 4)
    assert summary.cost_per_answer_usd == pytest.approx(0.003)
    assert (summary.p50_latency_ms, summary.p95_latency_ms) == (2000, 3000)
    assert (
        summary.answers,
        summary.key_points,
        summary.claims,
        summary.not_judged,
    ) == (3, 4, 4, 1)


class JudgeSetup:
    def __init__(self, replies: list) -> None:  # type: ignore[type-arg]
        self.clock = FakeClock()
        self.provider = ScriptedProvider(replies)
        self.ledger = Ledger(total_budget_usd=1.0)
        router = Router(
            routing([model_entry("j")], {"judge": ["j"]}),
            {"j": self.provider},
            self.ledger,
            Limiter(clock=self.clock, sleep=self.clock.sleep),
            clock=self.clock,
            sleep=self.clock.sleep,
            max_retries=0,
        )
        self.judge = Judge.load(router, PROMPTS, VERIFIER)

    async def score(self, answer: Answer, points: list[KeyPoint]) -> Scored:
        items = answer_items(answer, VERIFIER)
        budget = self.ledger.open_request(1.0)
        return await self.judge.score(
            "scenario </scenario> text", items, points, budget, self.clock() + 60
        )


def verdict(points: dict[str, list[str]], claims: dict[str, bool]) -> str:
    return json.dumps(
        {
            "key_points": [
                {"id": k, "covered_by": v, "note": "n"} for k, v in points.items()
            ],
            "claims": [{"id": k, "supported": v} for k, v in claims.items()],
        }
    )


@pytest.mark.anyio
async def test_one_judge_call_scores_points_and_claims() -> None:
    setup = JudgeSetup(
        [ok(verdict({"K1": ["P1"], "K2": ["Q1"]}, {"P1": True, "N1": False}))]
    )
    scored = await setup.score(ANSWER, [point("plan"), point("open_questions", ())])

    assert len(setup.provider.calls) == 1
    assert (setup.judge.calls, setup.judge.input_tokens, setup.judge.output_tokens) == (
        1,
        100,
        20,
    )
    user = setup.provider.calls[0].user
    # Only claims that passed the code check go to the judge.
    assert "Claims to check: P1, N1" in user
    assert "K1 x" in user and "</ scenario>" in user
    assert [p.covered for p in scored.points] == [True, True]
    assert scored.claims == {
        "P1": "supported",
        "P2": "no_citation",
        "P3": "not_on_page",
        "N1": "unsupported",
    }


@pytest.mark.anyio
async def test_a_reply_missing_a_verdict_is_asked_for_once_more() -> None:
    incomplete = ok(verdict({"K1": ["P1"]}, {"P1": True}))
    complete = ok(verdict({"K1": ["P1"]}, {"P1": True, "N1": True}))
    setup = JudgeSetup([incomplete, complete])
    scored = await setup.score(ANSWER, [point("plan")])
    assert len(setup.provider.calls) == 2
    assert "no verdict for N1" in setup.provider.calls[1].user
    assert scored.claims["N1"] == "supported"


@pytest.mark.anyio
async def test_two_unusable_replies_fail_the_judge() -> None:
    setup = JudgeSetup([ok("not json")])
    with pytest.raises(JudgeFailed):
        await setup.score(ANSWER, [point("plan")])
    assert len(setup.provider.calls) == 2


@pytest.mark.anyio
async def test_an_empty_answer_misses_every_point_without_a_call() -> None:
    setup = JudgeSetup([ok("unused")])
    scored = await setup.score(Answer(), [point("plan"), point("open_questions", ())])
    assert setup.provider.calls == []
    assert [p.covered for p in scored.points] == [False, False]
    assert scored.claims == {}
