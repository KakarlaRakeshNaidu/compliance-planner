from __future__ import annotations

import pytest
from pydantic import ValidationError

from planner.api.schemas import (
    MAX_SCENARIO_CHARS,
    Answer,
    Citation,
    NotAllowed,
    OpenQuestion,
    PlanRequest,
    PlanStep,
)
from planner.verify.citations import Verifier
from planner.verify.normalize import source_words, words

NEW = "11_new.pdf"
OLD = "10_old.pdf"
PAGE_ONE = (
    "Annexure A\n"
    "The broker shall obtain an undertaking from every tech-savvy client\n"
    "before giving static IP access, and shall keep it for five years.\n"
    "Regis-\ntration of each algo with the exchange is mandatory."
)
PAGE_TWO = "Orders above the threshold need a unique algo ID from the exchange."
OLD_PAGE = "Brokers shall file a quarterly report of all algo orders with the exchange."
UNDERTAKING = "The broker shall obtain an undertaking from every tech-savvy client"


@pytest.fixture
def verifier() -> Verifier:
    return Verifier(
        {NEW: [PAGE_ONE, PAGE_TWO], OLD: [OLD_PAGE]},
        {NEW: "in_force", OLD: "superseded"},
    )


def cite(quote: str, page: int = 1, document: str = NEW) -> Citation:
    return Citation(document=document, page=page, quote=quote)


# --- schema -----------------------------------------------------------------


def test_request_rejects_empty_huge_and_non_positive_cost() -> None:
    assert PlanRequest(scenario="x").max_cost_usd is None
    for bad in (
        {"scenario": ""},
        {"scenario": "x" * (MAX_SCENARIO_CHARS + 1)},
        {"scenario": "x", "max_cost_usd": 0},
        {"scenario": "x", "max_cost_usd": -1},
        {"scenario": "x", "extra": 1},
    ):
        with pytest.raises(ValidationError):
            PlanRequest.model_validate(bad)


def test_answer_has_exactly_the_brief_fields() -> None:
    with pytest.raises(ValidationError):
        PlanStep.model_validate(
            {"step": "s", "why": "w", "citations": [], "confidence": 1}
        )
    with pytest.raises(ValidationError):
        Citation.model_validate({"document": NEW, "page": 0, "quote": "q"})
    assert Answer().model_dump() == {
        "plan": [],
        "not_allowed": [],
        "open_questions": [],
    }


# --- normalization ----------------------------------------------------------


def test_normalization_absorbs_retyping_but_not_rewording() -> None:
    assert words("Tech\u2011Savvy  ‘Algo’ ﬁle") == words("tech-savvy 'algo' file")
    assert words("API-key") == words("API- key") == words("APIkey")
    assert words("regis-\ntration") == ["registration"]
    assert words("soft\u00adhyphen") == ["softhyphen"]
    assert words("must not") != words("must")


def test_source_words_keep_the_page_spelling() -> None:
    assert source_words("Regis-\ntration  ‘Algo’.") == [
        ("Regis-tration", "registration"),
        ("‘Algo’.", "algo"),
    ]


# --- one citation -----------------------------------------------------------


def test_exact_quote_is_ok_and_returned_in_the_page_own_words(
    verifier: Verifier,
) -> None:
    check = verifier.check_citation(
        cite("the BROKER shall obtain an undertaking from every tech-savvy client")
    )
    assert check.status == "ok"
    assert check.citation.quote == UNDERTAKING


def test_quote_across_a_line_break_hyphen_is_found(verifier: Verifier) -> None:
    check = verifier.check_citation(
        cite("registration of each algo with the exchange is mandatory")
    )
    assert check.status == "ok"
    assert check.citation.quote.startswith("Regis-tration")


def test_nearly_exact_quote_is_replaced_by_the_page_text(verifier: Verifier) -> None:
    check = verifier.check_citation(
        cite("The broker shall obtain an undertakng from every tech-savvy client")
    )
    assert check.status == "fixed"
    assert check.citation.quote == UNDERTAKING


def test_reworded_quote_is_not_found(verifier: Verifier) -> None:
    check = verifier.check_citation(
        cite("The broker must collect a declaration from each tech-savvy client")
    )
    assert check.status == "not_found"


@pytest.mark.parametrize(
    ("page_text", "quote"),
    [
        (
            "such orders tagged as algos by the client wouldn't require registration",
            "such orders tagged as algos by the client would require registration",
        ),
        (
            "the client shall not be given static IP access by the broker",
            "the client shall be given static IP access by the broker",
        ),
        (
            "orders above 100 orders per second need a unique algo ID",
            "orders above 10 orders per second need a unique algo ID",
        ),
    ],
)
def test_near_match_never_flips_a_negation_or_a_number(
    page_text: str, quote: str
) -> None:
    verifier = Verifier({NEW: [page_text]}, {NEW: "in_force"})
    assert verifier.check_citation(cite(quote)).status == "not_found"


def test_quote_on_another_page_gets_the_right_page(verifier: Verifier) -> None:
    check = verifier.check_citation(
        cite("Orders above the threshold need a unique algo ID", page=1)
    )
    assert check.status == "wrong_page"
    assert check.citation.page == 2


@pytest.mark.parametrize(
    ("citation", "status"),
    [
        (cite("the broker shall obtain"), "too_short"),
        (cite(" ".join(["word"] * 41)), "too_long"),
        (cite(UNDERTAKING, document="99_missing.pdf"), "unknown_document"),
        (cite(UNDERTAKING, page=3), "no_such_page"),
    ],
)
def test_unusable_citations(
    verifier: Verifier, citation: Citation, status: str
) -> None:
    assert verifier.check_citation(citation).status == status


def test_exact_match_is_on_whole_words_and_near_match_restores_them(
    verifier: Verifier,
) -> None:
    # Inside the page text, but cut mid-word: not exact, close enough to repair.
    check = verifier.check_citation(cite("nnexure A The broker shall obtain an"))
    assert check.status == "fixed"
    assert check.citation.quote == "Annexure A The broker shall obtain an"


def test_split_word_is_repaired_without_taking_extra_words(verifier: Verifier) -> None:
    check = verifier.check_citation(
        cite("The broker shall obtain an undertaking from every tech savvy client")
    )
    assert check.status == "fixed"
    assert check.citation.quote == UNDERTAKING


def test_punctuation_at_word_edges_is_ignored() -> None:
    assert words("mandatory.") == words("mandatory") == ["mandatory"]
    assert words("(i) the broker - shall") == ["i", "the", "broker", "shall"]


# --- whole answers ----------------------------------------------------------


def step(*citations: Citation, text: str = "Get the undertaking") -> PlanStep:
    return PlanStep(step=text, why="required", citations=list(citations))


def test_supported_items_pass_with_bad_citations_removed(verifier: Verifier) -> None:
    answer = Answer(
        plan=[
            step(
                cite(UNDERTAKING),
                cite("an invented sentence that is in no document at all"),
            )
        ],
        not_allowed=[
            NotAllowed(
                what="Static IP for ordinary retail clients",
                alternative="Classify the client properly",
                citations=[cite("before giving static IP access, and shall keep it")],
            )
        ],
        open_questions=[
            OpenQuestion(question="Python version?", why_unclear="not covered")
        ],
    )
    verdict = verifier.check(answer)
    assert verdict.ok
    assert [c.quote for c in verdict.answer.plan[0].citations] == [UNDERTAKING]
    assert len(verdict.answer.not_allowed) == 1
    assert verdict.answer.open_questions == answer.open_questions
    assert (verdict.citations_checked, verdict.citations_failed) == (3, 1)


def test_unsupported_item_is_removed_and_reported(verifier: Verifier) -> None:
    verdict = verifier.check(
        Answer(plan=[step(cite("a sentence the documents never say anywhere"))])
    )
    assert verdict.answer.plan == []
    (problem,) = verdict.problems
    assert problem.section == "plan" and problem.text == "Get the undertaking"
    assert problem.reasons == (
        "no citation supports it",
        f"citation {NEW} p1: not found",
    )


def test_item_without_citations_is_unsupported(verifier: Verifier) -> None:
    verdict = verifier.check(Answer(plan=[step()]))
    assert verdict.problems[0].reasons == ("no citation supports it",)


def test_step_resting_only_on_a_superseded_document_goes_to_repair(
    verifier: Verifier,
) -> None:
    old_only = step(
        cite("Brokers shall file a quarterly report of all algo orders", document=OLD)
    )
    verdict = verifier.check(Answer(plan=[old_only]))
    assert verdict.answer.plan == []
    assert verdict.problems[0].reasons == ("it cites only superseded documents",)
    both = step(
        cite(UNDERTAKING),
        cite("Brokers shall file a quarterly report of all algo orders", document=OLD),
    )
    assert verifier.check(Answer(plan=[both])).ok


def test_duplicate_citations_collapse(verifier: Verifier) -> None:
    verdict = verifier.check(
        Answer(plan=[step(cite(UNDERTAKING), cite(UNDERTAKING.lower()))])
    )
    assert len(verdict.answer.plan[0].citations) == 1
