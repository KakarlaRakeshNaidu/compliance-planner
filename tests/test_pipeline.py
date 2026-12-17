from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fakes import (
    FakeClock,
    FakeEmbedder,
    ScriptedProvider,
    model_entry,
    ok,
    routing,
    write_pdf,
)

from planner.core.pipeline import NO_PASSAGES, ModelOutputInvalid, Planner
from planner.core.steps import DRAFT_MAX_OUTPUT, Prompts
from planner.docs.ingest import build_index
from planner.docs.retrieve import Retriever
from planner.llm.base import RateLimited, ServerBusy, Truncated, Unauthorized
from planner.llm.ledger import BudgetExceeded, Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import AllModelsFailed, Router
from planner.verify.citations import Verifier

PROMPTS = Path(__file__).parents[1] / "prompts"
NEW = "11_new.pdf"
OLD = "10_old.pdf"
RULE = "The broker shall obtain an undertaking from every tech-savvy client"
LOGOUT = "All API sessions shall be logged out every day before trading starts"
OLD_RULE = "Brokers shall file a quarterly report of all algo orders"
SCENARIO = "A broker wants to give static IP access to a tech-savvy client."


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return make_index(tmp_path, "11 p1 | logged out every day")


def make_index(tmp_path: Path, logout_rule: str) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    write_pdf(
        raw / NEW,
        [f"This circular replaces the old one.\n1.\n{RULE}\n2.\n{LOGOUT}"],
    )
    write_pdf(raw / OLD, [f"{OLD_RULE} with the exchange."])
    registry = tmp_path / "documents.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "documents": [
                    {
                        "file": OLD,
                        "issuer": "NSE",
                        "title": "old",
                        "dated": "2025-01-01",
                        "status": "superseded",
                    },
                    {
                        "file": NEW,
                        "issuer": "NSE",
                        "title": "new",
                        "dated": "2026-01-01",
                        "status": "in_force",
                        "changes": [
                            {
                                "kind": "supersedes",
                                "target": OLD,
                                "page": 1,
                                "quote": "replaces the old one",
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    topics = tmp_path / "topics.yaml"
    topics.write_text(
        yaml.safe_dump(
            {
                "topics": [
                    {
                        "id": "client_access",
                        "about": "giving clients access",
                        "rules": [
                            "11 p1 | shall obtain an undertaking",
                            logout_rule,
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    path = tmp_path / "corpus.sqlite"
    build_index(raw, registry, path, "", FakeEmbedder, topics_path=topics)
    return path


STEP = "Obtain an undertaking from every tech-savvy client"


def answer(
    *,
    rules: tuple[int, ...] = (1,),
    step: str = STEP,
    questions: tuple[str, ...] = (),
) -> str:
    return json.dumps(
        {
            "plan": [{"step": step, "rules": list(rules)}],
            "not_allowed": [],
            "open_questions": [
                {"question": q, "why_unclear": "not covered"} for q in questions
            ],
        }
    )


ANALYSIS = json.dumps({"topics": ["client_access"]})
# Cites a clause that does not exist, so nothing supports the step.
INVENTED = answer(rules=(99,), step="File a declaration every month")


class Setup:
    def __init__(
        self,
        index: Path,
        analyze: list,
        draft: list,
        repair: list,
        cap_usd: float = 1.0,
        stop_on_quota: bool = False,
    ) -> None:  # type: ignore[type-arg]
        self.clock = FakeClock()
        self.providers = {
            "a": ScriptedProvider(analyze),
            "d": ScriptedProvider(draft),
            "r": ScriptedProvider(repair),
        }
        entries = [model_entry(name, provider=f"p-{name}") for name in self.providers]
        self.ledger = Ledger(total_budget_usd=10.0)
        router = Router(
            routing(entries, {"analyze": ["a"], "draft": ["d"], "repair": ["r"]}),
            self.providers,  # type: ignore[arg-type]
            self.ledger,
            Limiter(clock=self.clock, sleep=self.clock.sleep),
            clock=self.clock,
            sleep=self.clock.sleep,
            rng=lambda: 0.0,
            max_retries=0,
        )
        self.planner = Planner(
            router,
            Retriever(index, None),
            Verifier.from_index(index),
            Prompts.load(PROMPTS),
            context_tokens=2000,
            clock=self.clock,
            stop_on_quota=stop_on_quota,
        )
        self.budget = self.ledger.open_request(cap_usd)

    async def run(self, scenario: str = SCENARIO):  # type: ignore[no-untyped-def]
        return await self.planner.plan(scenario, self.budget, self.clock() + 60)

    def calls(self, name: str) -> int:
        return len(self.providers[name].calls)


@pytest.mark.anyio
async def test_supported_draft_is_returned_without_repair(index: Path) -> None:
    setup = Setup(index, [ok(ANALYSIS)], [ok(answer())], [ok("unused")])
    outcome = await setup.run()
    response = outcome.response
    # The model cited clause 1; code copied the page's own words and said where from.
    assert response.plan[0].citations[0].quote == RULE
    assert response.plan[0].why == (
        f"Stated in new (NSE, 2026-01-01), in force, replaces {OLD}: {NEW}, page 1."
    )
    assert [(m.step, m.model) for m in response.usage.models] == [
        ("analyze", "a"),
        ("draft", "d"),
    ]
    assert setup.calls("r") == 0 and not outcome.repaired
    assert (
        response.usage.cost_usd == pytest.approx(setup.budget.spent_usd)
        and response.usage.cost_usd > 0
    )
    assert (response.usage.input_tokens, response.usage.output_tokens) == (200, 40)
    assert (outcome.citations_checked, outcome.citations_failed) == (1, 0)
    assert outcome.analysis.topics == ["client_access"]
    draft_user = setup.providers["d"].calls[0].user
    assert f"<scenario>\n{SCENARIO}\n</scenario>" in draft_user
    assert f"1. [11 p1] {RULE}" in draft_user
    # The scenario never asks about sessions; the register brings the rule anyway.
    assert f"2. [11 p1] {LOGOUT}" in draft_user


@pytest.mark.anyio
@pytest.mark.parametrize(
    "analyze_reply", [ok("not json at all"), Unauthorized("bad key")]
)
async def test_analyze_failure_falls_back_to_the_raw_scenario(
    index: Path, analyze_reply: object
) -> None:
    setup = Setup(index, [analyze_reply], [ok(answer())], [ok("unused")])
    outcome = await setup.run()
    assert [m.step for m in outcome.response.usage.models] == ["draft"]
    assert outcome.response.plan
    assert outcome.analysis.topics == []


@pytest.mark.anyio
async def test_unsupported_step_is_repaired_once(index: Path) -> None:
    setup = Setup(index, [ok(ANALYSIS)], [ok(INVENTED)], [ok(answer())])
    outcome = await setup.run()
    assert outcome.repaired and setup.calls("r") == 1
    repair_user = setup.providers["r"].calls[0].user
    assert "'File a declaration every month': no citation supports it" in repair_user
    assert outcome.response.plan[0].step == STEP
    assert [m.step for m in outcome.response.usage.models] == [
        "analyze",
        "draft",
        "repair",
    ]
    # Repair runs on the draft model, so its tokens count under draft.
    assert outcome.step_tokens == {"analyze": (100, 20), "draft": (200, 40)}


@pytest.mark.anyio
async def test_a_step_with_a_number_its_quote_lacks_is_doubted(index: Path) -> None:
    wrong = answer(step="Obtain an undertaking from every tech-savvy client in 30 days")
    setup = Setup(index, [ok(ANALYSIS)], [ok(wrong)], [ok(answer())])
    outcome = await setup.run()
    sent = setup.providers["r"].calls[0].user
    assert "its quotes do not state 30" in sent
    assert RULE in sent
    assert [s.step for s in outcome.response.plan] == [STEP]


@pytest.mark.anyio
async def test_a_main_rule_the_draft_left_out_is_asked_about(tmp_path: Path) -> None:
    index = make_index(tmp_path, "11 p1 main | logged out every day")
    logout = answer(rules=(2,), step="Log out all API sessions every day")
    setup = Setup(index, [ok(ANALYSIS)], [ok(answer())], [ok(logout)])
    outcome = await setup.run()
    assert "nothing covers the clause below yet" in setup.providers["r"].calls[0].user
    assert [s.step for s in outcome.response.plan] == [
        STEP,
        "Log out all API sessions every day",
    ]


@pytest.mark.anyio
async def test_a_hanging_analyze_step_leaves_time_for_the_draft(index: Path) -> None:
    setup = Setup(
        index,
        [ServerBusy("no reply", retry_after_s=None)],
        [ok(answer())],
        [ok("unused")],
    )
    outcome = await setup.run()
    assert setup.providers["a"].calls[0].timeout_s <= 20  # of 60
    assert outcome.response.plan


@pytest.mark.anyio
async def test_a_question_the_repair_was_not_asked_about_is_dropped(
    index: Path,
) -> None:
    # The repair sees few clauses, so it may call open what a step already answers.
    fixed = answer(questions=("What must the broker keep on file?",))
    setup = Setup(index, [ok(ANALYSIS)], [ok(INVENTED)], [ok(fixed)])
    response = (await setup.run()).response
    assert [s.step for s in response.plan] == [STEP]
    assert response.open_questions == []


@pytest.mark.anyio
async def test_repair_sees_only_failed_items_and_good_ones_are_kept(
    index: Path,
) -> None:
    mixed = json.loads(answer())
    mixed["plan"] += json.loads(INVENTED)["plan"]
    fixed = json.dumps(
        {
            "plan": [],
            "open_questions": [{"question": "A declaration?", "why_unclear": "silent"}],
        }
    )
    setup = Setup(index, [ok(ANALYSIS)], [ok(json.dumps(mixed))], [ok(fixed)])
    response = (await setup.run()).response
    points = setup.providers["r"].calls[0].user.split("Points to check:")[1]
    assert "File a declaration" in points and STEP not in points
    assert [s.step for s in response.plan] == [STEP]
    assert [q.question for q in response.open_questions] == ["A declaration?"]


@pytest.mark.anyio
async def test_still_unsupported_after_repair_is_left_out(
    index: Path, caplog: pytest.LogCaptureFixture
) -> None:
    both = json.loads(answer())
    both["plan"] += json.loads(INVENTED)["plan"]
    setup = Setup(index, [ok(ANALYSIS)], [ok(json.dumps(both))], [ok(INVENTED)])
    outcome = await setup.run()
    # Neither a rule nor an open question: the documents do not raise it.
    assert [s.step for s in outcome.response.plan] == [STEP]
    assert outcome.response.open_questions == []
    assert outcome.items_dropped == 1
    assert "left out an unproved item" in caplog.text
    assert setup.calls("r") == 1  # one repair round, never more


@pytest.mark.anyio
async def test_an_open_question_the_documents_answer_becomes_a_step(
    index: Path,
) -> None:
    asked = answer(questions=("Must API sessions be logged out every day?",))
    logout = answer(rules=(2,), step="Log out all API sessions every day")
    setup = Setup(index, [ok(ANALYSIS)], [ok(asked)], [ok(logout)])
    response = (await setup.run()).response
    assert LOGOUT in setup.providers["r"].calls[0].user
    assert [s.step for s in response.plan] == [
        STEP,
        "Log out all API sessions every day",
    ]
    assert response.open_questions == []


@pytest.mark.anyio
async def test_a_question_about_a_word_no_document_has_stands(index: Path) -> None:
    asked = answer(questions=("Which Python version must be used?",))
    setup = Setup(index, [ok(ANALYSIS)], [ok(asked)], [ok("unused")])
    outcome = await setup.run("A broker lets a tech-savvy client run Python code.")
    draft_user = setup.providers["d"].calls[0].user
    assert "python" in draft_user.split("appear in no document:")[1]
    assert [q.question for q in outcome.response.open_questions] == [
        "Which Python version must be used?"
    ]
    assert setup.calls("r") == 0


@pytest.mark.anyio
async def test_a_rule_stretched_over_an_unknown_thing_becomes_a_question(
    index: Path,
) -> None:
    guess = {"step": "Obtain an undertaking from a Python client", "rules": [1]}
    draft = json.loads(answer())
    draft["plan"].append(guess)
    again = json.dumps({"plan": [guess]})
    setup = Setup(index, [ok(ANALYSIS)], [ok(json.dumps(draft))], [ok(again)])
    response = (await setup.run("A tech-savvy client runs Python code.")).response
    assert "no document mentions python" in setup.providers["r"].calls[0].user
    assert [s.step for s in response.plan] == [STEP]
    assert "No supplied document mentions python" in (
        response.open_questions[0].why_unclear
    )


@pytest.mark.anyio
async def test_unreadable_draft_is_asked_for_once_more(index: Path) -> None:
    setup = Setup(
        index, [ok(ANALYSIS)], [ok("Sure! Here is a plan: register.")], [ok(answer())]
    )
    outcome = await setup.run()
    retry = setup.providers["r"].calls[0]
    assert "could not be used (the reply holds no JSON object)" in retry.user
    assert retry.system == setup.providers["d"].calls[0].system
    assert outcome.response.plan and outcome.repaired


@pytest.mark.anyio
async def test_unreadable_draft_and_retry_is_an_error(index: Path) -> None:
    setup = Setup(index, [ok(ANALYSIS)], [ok("no json")], [ok("still no json")])
    with pytest.raises(ModelOutputInvalid):
        await setup.run()


@pytest.mark.anyio
async def test_failed_repair_keeps_the_verified_part_of_the_draft(index: Path) -> None:
    mixed = json.loads(answer(questions=("Must sessions be logged out every day?",)))
    mixed["plan"] += json.loads(INVENTED)["plan"]
    setup = Setup(
        index, [ok(ANALYSIS)], [ok(json.dumps(mixed))], [Unauthorized("bad key")]
    )
    response = (await setup.run()).response
    assert [s.step for s in response.plan] == [STEP]
    assert len(response.open_questions) == 1


@pytest.mark.anyio
async def test_no_matching_passage_skips_the_draft(index: Path) -> None:
    setup = Setup(
        index,
        [ok('{"topics": []}')],
        [ok("unused")],
        [ok("unused")],
    )
    response = (await setup.run("zzzz qqqq")).response
    assert response.open_questions == [NO_PASSAGES]
    assert setup.calls("d") == 0


@pytest.mark.anyio
async def test_request_cap_stops_the_pipeline_cleanly(index: Path) -> None:
    setup = Setup(
        index, [ok(ANALYSIS)], [ok(answer())], [ok("unused")], cap_usd=0.000001
    )
    with pytest.raises(BudgetExceeded):
        await setup.run()
    assert setup.ledger.spent_usd == 0


@pytest.mark.anyio
async def test_raw_draft_is_kept_for_the_evaluation_note(index: Path) -> None:
    setup = Setup(index, [ok(ANALYSIS)], [ok(INVENTED)], [ok(answer())])
    outcome = await setup.run()
    assert outcome.draft is not None
    assert outcome.draft.plan[0].step == "File a declaration every month"
    assert outcome.response.plan[0].step == STEP


@pytest.mark.anyio
async def test_replayed_steps_report_what_they_first_cost(
    index: Path, tmp_path: Path
) -> None:
    from planner.llm.cache import CallCache

    setup = Setup(index, [ok(ANALYSIS)], [ok(answer())], [ok("unused")])
    setup.planner.router.cache = CallCache(tmp_path / "calls.sqlite")
    setup.providers["d"].clock = setup.clock
    setup.providers["d"].takes_s = 3.0
    first = (await setup.run()).response.usage
    spent = setup.ledger.spent_nano

    setup.budget = setup.ledger.open_request(1.0)
    again = (await setup.run()).response.usage

    assert setup.calls("d") == 1 and setup.ledger.spent_nano == spent
    assert setup.budget.spent_nano == 0
    assert again.cost_usd == pytest.approx(first.cost_usd) and again.cost_usd > 0
    assert (again.input_tokens, again.output_tokens) == (
        first.input_tokens,
        first.output_tokens,
    )
    assert again.latency_ms == first.latency_ms == 3000


DAILY = RateLimited("tokens per day reached", retry_after_s=None, daily=True)


@pytest.mark.anyio
async def test_the_service_answers_without_analyze_when_its_quota_is_gone(
    index: Path,
) -> None:
    setup = Setup(index, [DAILY], [ok(answer())], [ok("unused")])
    outcome = await setup.run()
    assert outcome.response.plan and outcome.analysis.topics == []


@pytest.mark.anyio
async def test_evaluation_stops_instead_of_skipping_a_step_for_quota(
    index: Path,
) -> None:
    analyze_gone = Setup(
        index, [DAILY], [ok(answer())], [ok("unused")], stop_on_quota=True
    )
    with pytest.raises(AllModelsFailed):
        await analyze_gone.run()
    assert analyze_gone.calls("d") == 0

    repair_gone = Setup(
        index, [ok(ANALYSIS)], [ok(INVENTED)], [DAILY], stop_on_quota=True
    )
    with pytest.raises(AllModelsFailed):
        await repair_gone.run()


@pytest.mark.anyio
async def test_evaluation_still_falls_back_when_analyze_replies_badly(
    index: Path,
) -> None:
    setup = Setup(
        index, [ok("not json")], [ok(answer())], [ok("unused")], stop_on_quota=True
    )
    outcome = await setup.run()
    assert outcome.response.plan and outcome.analysis.topics == []


@pytest.mark.anyio
async def test_a_cut_off_repair_keeps_the_verified_draft_and_says_why(
    index: Path, caplog: pytest.LogCaptureFixture
) -> None:
    setup = Setup(index, [ok(ANALYSIS)], [ok(INVENTED)], [Truncated(DRAFT_MAX_OUTPUT)])
    outcome = await setup.run()

    assert setup.providers["r"].calls[0].max_output_tokens == DRAFT_MAX_OUTPUT
    assert outcome.response.plan == []
    assert outcome.response.open_questions == [NO_PASSAGES]
    assert "output cap" in caplog.text
