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

from planner.api.schemas import Answer, Citation, PlanStep
from planner.core.pipeline import (
    NO_PASSAGES,
    ModelOutputInvalid,
    Planner,
    fit_repair_prompt,
)
from planner.core.steps import DRAFT_MAX_OUTPUT, Prompts
from planner.docs.ingest import build_index
from planner.docs.retrieve import Passage, Retriever
from planner.llm.base import RateLimited, Truncated, Unauthorized
from planner.llm.ledger import BudgetExceeded, Ledger
from planner.llm.limiter import Limiter
from planner.llm.router import AllModelsFailed, Router, estimate_tokens
from planner.verify.citations import Verifier

PROMPTS = Path(__file__).parents[1] / "prompts"
NEW = "11_new.pdf"
OLD = "10_old.pdf"
RULE = "The broker shall obtain an undertaking from every tech-savvy client"
OLD_RULE = "Brokers shall file a quarterly report of all algo orders"
SCENARIO = "A broker wants to give static IP access to a tech-savvy client."


@pytest.fixture
def index(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    write_pdf(
        raw / NEW,
        [
            f"This circular replaces the old one.\n{RULE}\nbefore giving static IP access."
        ],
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
    path = tmp_path / "corpus.sqlite"
    build_index(raw, registry, path, "", FakeEmbedder)
    return path


def answer(
    *, quote: str = RULE, document: str = NEW, step: str = "Take the undertaking"
) -> str:
    return json.dumps(
        {
            "plan": [
                {
                    "step": step,
                    "why": f"{document} requires it",
                    "citations": [{"document": document, "page": 1, "quote": quote}],
                }
            ],
            "not_allowed": [],
            "open_questions": [
                {"question": "Which Python version?", "why_unclear": "not covered"}
            ],
        }
    )


ANALYSIS = json.dumps(
    {"search_terms": ["tech-savvy client undertaking"], "about_change": False}
)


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
    setup = Setup(
        index, [ok(ANALYSIS)], [ok(answer(quote=RULE.lower()))], [ok("unused")]
    )
    outcome = await setup.run()
    response = outcome.response
    assert response.plan[0].citations[0].quote == RULE  # the page's own words
    assert response.open_questions[0].question == "Which Python version?"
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
    assert outcome.analysis.search_terms == ["tech-savvy client undertaking"]
    draft_user = setup.providers["d"].calls[0].user
    assert f"<scenario>\n{SCENARIO}\n</scenario>" in draft_user
    assert f"[{NEW} p1 | dated 2026-01-01 | in force]" in draft_user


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
    assert outcome.analysis.search_terms == []


@pytest.mark.anyio
async def test_invented_quote_is_repaired_once(index: Path) -> None:
    setup = Setup(
        index,
        [ok(ANALYSIS)],
        [ok(answer(quote="the broker must file a declaration every single month"))],
        [ok(answer())],
    )
    outcome = await setup.run()
    assert outcome.repaired and setup.calls("r") == 1
    repair_user = setup.providers["r"].calls[0].user
    assert "plan step 'Take the undertaking': no citation supports it" in repair_user
    assert outcome.response.plan[0].step == "Take the undertaking"
    assert [m.step for m in outcome.response.usage.models] == [
        "analyze",
        "draft",
        "repair",
    ]
    assert (outcome.citations_checked, outcome.citations_failed) == (2, 1)
    # Repair runs on the draft model, so its tokens count under draft.
    assert outcome.step_tokens == {"analyze": (100, 20), "draft": (200, 40)}


@pytest.mark.anyio
async def test_repair_sees_only_failed_items_and_good_ones_are_kept(
    index: Path,
) -> None:
    mixed = json.loads(answer())
    mixed["plan"].append(
        {
            "step": "Invented step",
            "why": "w",
            "citations": [
                {
                    "document": NEW,
                    "page": 1,
                    "quote": "words that the page does not contain anywhere",
                }
            ],
        }
    )
    fixed = json.dumps(
        {
            "plan": [],
            "not_allowed": [],
            "open_questions": [
                {"question": "Invented step?", "why_unclear": "not in the passages"}
            ],
        }
    )
    setup = Setup(index, [ok(ANALYSIS)], [ok(json.dumps(mixed))], [ok(fixed)])
    response = (await setup.run()).response
    failed_items = setup.providers["r"].calls[0].user.split("Failed items:")[1]
    assert (
        "Invented step" in failed_items and "Take the undertaking" not in failed_items
    )
    assert [s.step for s in response.plan] == ["Take the undertaking"]
    assert [q.question for q in response.open_questions] == [
        "Which Python version?",
        "Invented step?",
    ]


@pytest.mark.anyio
async def test_still_unsupported_after_repair_becomes_an_open_question(
    index: Path,
) -> None:
    bad = ok(answer(quote="the broker must file a declaration every single month"))
    setup = Setup(index, [ok(ANALYSIS)], [bad], [bad])
    outcome = await setup.run()
    assert outcome.response.plan == []
    moved = outcome.response.open_questions[-1]
    assert moved.question == "Take the undertaking"
    assert moved.why_unclear.startswith("Not stated as a rule")
    assert outcome.moved_to_open_questions == 1
    assert setup.calls("r") == 1  # one repair round, never more


@pytest.mark.anyio
async def test_step_resting_only_on_a_superseded_document_is_repaired(
    index: Path,
) -> None:
    setup = Setup(
        index,
        [ok(ANALYSIS)],
        [ok(answer(quote=OLD_RULE, document=OLD))],
        [ok(answer())],
    )
    outcome = await setup.run()
    assert "it cites only superseded documents" in setup.providers["r"].calls[0].user
    assert outcome.response.plan[0].citations[0].document == NEW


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
    mixed = json.loads(answer())
    mixed["plan"].append(
        {
            "step": "Invented step",
            "why": "w",
            "citations": [
                {
                    "document": NEW,
                    "page": 1,
                    "quote": "words that the page does not contain anywhere",
                }
            ],
        }
    )
    setup = Setup(
        index, [ok(ANALYSIS)], [ok(json.dumps(mixed))], [Unauthorized("bad key")]
    )
    response = (await setup.run()).response
    assert [s.step for s in response.plan] == ["Take the undertaking"]
    assert response.open_questions[-1].question == "Invented step"


@pytest.mark.anyio
async def test_no_matching_passage_skips_the_draft(index: Path) -> None:
    setup = Setup(
        index,
        [ok('{"search_terms": [], "about_change": false}')],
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
    invented = "the broker must file a declaration every single month"
    setup = Setup(index, [ok(ANALYSIS)], [ok(answer(quote=invented))], [ok(answer())])
    outcome = await setup.run()
    assert outcome.draft is not None
    assert outcome.draft.plan[0].citations[0].quote == invented
    assert outcome.response.plan[0].citations[0].quote == RULE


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
    assert outcome.response.plan and outcome.analysis.search_terms == []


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

    invented = answer(quote="the broker must file a declaration every single month")
    repair_gone = Setup(
        index, [ok(ANALYSIS)], [ok(invented)], [DAILY], stop_on_quota=True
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
    assert outcome.response.plan and outcome.analysis.search_terms == []


@pytest.mark.anyio
async def test_a_cut_off_repair_keeps_the_verified_draft_and_says_why(
    index: Path, caplog: pytest.LogCaptureFixture
) -> None:
    setup = Setup(
        index,
        [ok(ANALYSIS)],
        [ok(answer(quote="the broker must file a declaration every single month"))],
        [Truncated(DRAFT_MAX_OUTPUT)],
    )
    outcome = await setup.run()

    # Repair gets the draft's room: it can rewrite most of a draft.
    assert setup.providers["r"].calls[0].max_output_tokens == DRAFT_MAX_OUTPUT
    assert outcome.response.plan == []
    assert "Take the undertaking" in outcome.response.open_questions[-1].question
    assert "output cap" in caplog.text


def ranked(n: int) -> list[Passage]:
    return [
        Passage(f"c{i}", f"doc{i}.pdf", 1, "", f"passage {i} " + "words " * 200, "x")
        for i in range(1, n + 1)
    ]


# The last-ranked passage is the one the failed item cites.
FAILED = Answer(
    plan=[
        PlanStep(
            step="Take the undertaking",
            why="needed",
            citations=[Citation(document="doc4.pdf", page=1, quote="not there")],
        )
    ]
)


def size(prompt) -> int:  # type: ignore[no-untyped-def]
    return estimate_tokens(prompt) + prompt.max_output_tokens


def test_a_repair_that_fits_keeps_every_passage() -> None:
    prompts = Prompts.load(PROMPTS)
    full = fit_repair_prompt(
        prompts, SCENARIO, ranked(4), FAILED, ["quote not on page"], room=10**6
    )

    assert all(f"passage {i} " in full.user for i in range(1, 5))


def test_a_repair_too_big_for_the_draft_room_drops_uncited_passages_first() -> None:
    prompts = Prompts.load(PROMPTS)
    full = fit_repair_prompt(
        prompts, SCENARIO, ranked(4), FAILED, ["quote not on page"], room=10**6
    )

    fitted = fit_repair_prompt(
        prompts, SCENARIO, ranked(4), FAILED, ["quote not on page"], room=size(full) - 1
    )

    assert size(fitted) <= size(full) - 1
    assert "passage 3 " not in fitted.user
    assert all(f"passage {i} " in fitted.user for i in (1, 2, 4))
