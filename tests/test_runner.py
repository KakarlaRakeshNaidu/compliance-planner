from __future__ import annotations

import json
from pathlib import Path

import pytest
from fakes import FakeClock, ScriptedProvider, model_entry, ok, routing
from test_pipeline import ANALYSIS, NEW, RULE, answer, index  # noqa: F401

from planner.core.config import StepRoute
from planner.core.pipeline import Planner
from planner.core.steps import Prompts
from planner.docs.retrieve import Retriever
from planner.evaluation.cli import pick
from planner.evaluation.gold import GoldError, KeyPoint, Scenario
from planner.evaluation.judge import Judge
from planner.evaluation.report import run_json, run_markdown
from planner.evaluation.runner import Evaluator, measured_routing
from planner.llm.base import RateLimited
from planner.llm.cache import CallCache
from planner.llm.ledger import Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import Router
from planner.verify.citations import Verifier

PROMPTS = Path(__file__).parents[1] / "prompts"


def scenario(sid: str, screening: bool = False) -> Scenario:
    return Scenario(
        id=sid,
        kind="plan",
        screening=screening,
        scenario=f"A broker wants static IP access for a tech-savvy client ({sid}).",
        key_points=[
            KeyPoint(
                section="plan",
                point="Take an undertaking from the client",
                citations=[{"document": NEW, "page": 1, "quote": RULE}],  # type: ignore[list-item]
            ),
            KeyPoint(section="open_questions", point="Which Python version"),
        ],
    )


VERDICT = json.dumps(
    {
        "key_points": [
            {"id": "K1", "covered_by": ["P1"]},
            {"id": "K2", "covered_by": []},
        ],
        "claims": [{"id": "P1", "supported": True}],
    }
)


class Stack:
    def __init__(
        self,
        index: Path,  # noqa: F811
        *,
        analyze: list | None = None,  # type: ignore[type-arg]
        draft: list | None = None,  # type: ignore[type-arg]
        total_usd: float = 10.0,
        cache: CallCache | None = None,
    ) -> None:
        self.clock = FakeClock()
        self.providers = {
            "a": ScriptedProvider(analyze or [ok(ANALYSIS)]),
            "d": ScriptedProvider(
                draft or [ok(answer())], clock=self.clock, takes_s=2.0
            ),
            "j": ScriptedProvider([ok(VERDICT)]),
        }
        entries = [model_entry(name, provider=f"p-{name}") for name in self.providers]
        self.ledger = Ledger(total_budget_usd=total_usd)
        router = Router(
            routing(
                entries,
                {"analyze": ["a"], "draft": ["d"], "repair": ["d"], "judge": ["j"]},
            ),
            self.providers,  # type: ignore[arg-type]
            self.ledger,
            Limiter(clock=self.clock, sleep=self.clock.sleep),
            clock=self.clock,
            sleep=self.clock.sleep,
            rng=lambda: 0.0,
            max_retries=0,
            cache=cache,
        )
        verifier = Verifier.from_index(index)
        planner = Planner(
            router,
            Retriever(index, None),
            verifier,
            Prompts.load(PROMPTS),
            context_tokens=2000,
            clock=self.clock,
            stop_on_quota=True,
        )
        self.evaluator = Evaluator(
            planner,
            Judge.load(router, PROMPTS, verifier),
            verifier,
            self.ledger,
            request_cap_usd=1.0,
            clock=self.clock,
        )

    def calls(self, name: str) -> int:
        return len(self.providers[name].calls)


@pytest.mark.anyio
async def test_a_run_scores_every_answer_and_keeps_the_judge_apart(index: Path) -> None:  # noqa: F811
    stack = Stack(index)
    run = await stack.evaluator.run([scenario("s1"), scenario("s2")])

    assert run.complete and stack.calls("j") == 2
    summary = run.summary()
    # K1 covered in the plan with the expected document; K2 not asked about.
    assert summary.accuracy == pytest.approx(0.5)
    assert summary.hallucination_rate == 0.0
    pipeline_cost = sum(r.record.cost_usd for r in run.results)
    assert summary.cost_per_answer_usd == pytest.approx(pipeline_cost / 2)
    assert run.judge_cost_usd > 0
    assert stack.ledger.spent_usd == pytest.approx(pipeline_cost + run.judge_cost_usd)
    assert summary.p50_latency_ms == 2000
    assert run.results[0].raw_draft == (1, 0)


@pytest.mark.anyio
async def test_a_spent_budget_stops_the_run_and_keeps_what_it_has(index: Path) -> None:  # noqa: F811
    stack = Stack(index, total_usd=0.03)
    run = await stack.evaluator.run([scenario(f"s{n}") for n in range(1, 30)])

    assert not run.complete and "budget" in (run.stopped_because or "")
    assert 0 < len(run.results) < 29
    assert stack.ledger.spent_usd <= 0.03


@pytest.mark.anyio
async def test_a_quota_gone_for_the_day_stops_the_run(index: Path) -> None:  # noqa: F811
    daily = RateLimited("tokens per day reached", retry_after_s=None, daily=True)
    stack = Stack(index, draft=[daily])
    run = await stack.evaluator.run([scenario("s1"), scenario("s2")])

    assert not run.complete and run.results == []
    assert "s1" in (run.stopped_because or "")
    assert "tokens per day reached" in (run.stopped_because or "")


@pytest.mark.anyio
async def test_an_unreadable_answer_counts_and_covers_nothing(index: Path) -> None:  # noqa: F811
    stack = Stack(index, draft=[ok("no json here")])
    run = await stack.evaluator.run([scenario("s1")])

    result = run.results[0]
    assert run.complete and result.status == "failed"
    assert "ModelOutputInvalid" in (result.error or "")
    assert run.summary().accuracy == 0.0 and run.summary().answers == 1
    assert result.record.cost_usd > 0 and stack.calls("j") == 0


@pytest.mark.anyio
async def test_a_rerun_replays_from_the_cache_with_the_same_numbers(
    index: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    path = tmp_path / "calls.sqlite"
    first_stack = Stack(index, cache=CallCache(path))
    first = await first_stack.evaluator.run([scenario("s1")])
    again_stack = Stack(index, cache=CallCache(path))
    again = await again_stack.evaluator.run([scenario("s1")])

    assert sum(again_stack.calls(n) for n in "adj") == 0
    assert again_stack.ledger.spent_usd == 0
    assert again.summary() == first.summary()
    assert again.judge_cost_usd == pytest.approx(first.judge_cost_usd)


@pytest.mark.anyio
async def test_reports_carry_the_four_measures_and_each_answer(index: Path) -> None:  # noqa: F811
    stack = Stack(index)
    run = await stack.evaluator.run([scenario("s1")])
    about = {
        "eval": "eval/x.jsonl",
        "scenarios": 1,
        "models": {"draft": "d"},
        "judge": "j",
    }
    data = run_json(run, about)

    assert set(data["measures"]) == {
        "accuracy",
        "accuracy_expected_documents_only",
        "hallucination_rate",
        "cost_per_answer_usd",
        "p50_latency_ms",
        "p95_latency_ms",
    }
    assert data["scenarios"][0]["answer"]["plan"][0]["citations"][0]["quote"] == RULE
    json.dumps(data)
    markdown = run_markdown(data)
    assert "| Accuracy | 0.50 (1 of 2 key points) |" in markdown
    assert "- s1 (open_questions): Which Python version" in markdown


def test_measured_routes_drop_fallbacks_and_add_the_judge() -> None:
    entries = [model_entry("x"), model_entry("y")]
    configured = routing(
        entries, {"analyze": ["x", "y"], "draft": ["y", "x"], "repair": ["y"]}
    )
    measured = measured_routing(configured, "y")
    assert measured.routes["draft"] == StepRoute(model="y")
    assert measured.routes["analyze"] == StepRoute(model="x")
    assert measured.routes["judge"] == StepRoute(model="y")


def test_scenarios_can_be_narrowed_to_the_screen_or_by_id() -> None:
    every = [
        scenario("s1", screening=True),
        scenario("s2"),
        scenario("s3", screening=True),
    ]
    assert [s.id for s in pick(every, True, None)] == ["s1", "s3"]
    assert [s.id for s in pick(every, False, "s2, s3")] == ["s2", "s3"]
    with pytest.raises(GoldError):
        pick(every, False, "s9")
    with pytest.raises(GoldError):
        pick(every, True, "s2")


@pytest.mark.anyio
async def test_analyze_out_of_quota_stops_the_run_instead_of_a_weaker_answer(
    index: Path,  # noqa: F811
) -> None:
    daily = RateLimited("tokens per day reached", retry_after_s=None, daily=True)
    stack = Stack(index, analyze=[daily])
    run = await stack.evaluator.run([scenario("s1")])

    assert not run.complete and run.results == []
    assert stack.calls("d") == 0
