from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fakes import write_pdf

from planner.docs.ingest import build_index
from planner.docs.registry import load_registry
from planner.evaluation.gold import (
    GoldChecker,
    GoldError,
    Scenario,
    load_scenarios,
    mix_problems,
)
from planner.verify.citations import MAX_QUOTE_WORDS, MIN_QUOTE_WORDS
from planner.verify.normalize import words

ROOT = Path(__file__).parents[1]
EVAL = ROOT / "eval" / "scenarios.jsonl"
BRIEF_EXAMPLES = {
    "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?",
    "A research analyst wants to sell a strategy whose logic is hidden from subscribers and that places orders for them automatically, through several brokers. How can this be done compliantly?",
    "A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared API key. Is this possible, and if not, what is the nearest compliant setup?",
}


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    return load_scenarios(EVAL)


def test_the_set_has_the_required_mix(scenarios: list[Scenario]) -> None:
    assert mix_problems(scenarios) == []


def test_the_brief_examples_are_included_word_for_word(
    scenarios: list[Scenario],
) -> None:
    assert {s.scenario for s in scenarios if s.kind == "brief"} == BRIEF_EXAMPLES


def test_gold_cites_only_registered_documents_and_never_superseded_rules(
    scenarios: list[Scenario],
) -> None:
    registry = load_registry(ROOT / "config" / "documents.yaml")
    for scenario in scenarios:
        for point in scenario.key_points:
            for citation in point.citations:
                document = registry.documents[citation.document]
                if point.section != "open_questions":
                    assert document.status != "superseded", scenario.id


def test_gold_quotes_have_a_usable_length(scenarios: list[Scenario]) -> None:
    for scenario in scenarios:
        for point in scenario.key_points:
            for citation in point.citations:
                count = len(words(citation.quote))
                assert MIN_QUOTE_WORDS <= count <= MAX_QUOTE_WORDS, scenario.id


def test_every_kind_has_points_in_the_section_it_tests(
    scenarios: list[Scenario],
) -> None:
    for scenario in scenarios:
        sections = {p.section for p in scenario.key_points}
        if scenario.kind == "not_allowed":
            assert "not_allowed" in sections, scenario.id
        if scenario.kind == "not_settled":
            assert "open_questions" in sections, scenario.id


def line(**changes: object) -> str:
    item: dict[str, object] = {
        "id": "x1",
        "kind": "plan",
        "scenario": "A broker question.",
        "key_points": [
            {
                "section": "plan",
                "point": "do it",
                "citations": [{"document": "a.pdf", "page": 1, "quote": "q"}],
            }
        ],
    }
    item.update(changes)
    return json.dumps(item)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("{not json", "line 1"),
        (line() + "\n" + line(), "repeats id"),
        (
            line(key_points=[{"section": "plan", "point": "unsupported"}]),
            "needs a citation",
        ),
        (
            line(
                key_points=[
                    {
                        "section": "plan",
                        "point": "p",
                        "citations": [{"document": "a", "page": 1, "quote": "q"}],
                        "absent": ["x"],
                    }
                ]
            ),
            "only an open question",
        ),
        (line(kind="other"), "kind"),
        (line(extra=1), "extra"),
    ],
)
def test_unusable_gold_is_rejected_with_a_reason(
    tmp_path: Path, text: str, reason: str
) -> None:
    path = tmp_path / "scenarios.jsonl"
    path.write_text(text + "\n", encoding="utf-8")
    with pytest.raises(GoldError, match=reason):
        load_scenarios(path)


def test_a_thin_set_reports_what_it_lacks(tmp_path: Path) -> None:
    path = tmp_path / "scenarios.jsonl"
    path.write_text(line(screening=True) + "\n", encoding="utf-8")
    problems = mix_problems(load_scenarios(path))
    assert "1 scenarios, need 25" in problems
    assert "0 brief scenarios, need 3" in problems


NEW = "11_new.pdf"
OLD = "10_old.pdf"
RULE = "Every broker shall keep the audit trail for five years"


@pytest.fixture(scope="module")
def checker(tmp_path_factory: pytest.TempPathFactory) -> GoldChecker:
    root = tmp_path_factory.mktemp("gold")
    raw = root / "raw"
    raw.mkdir()
    write_pdf(raw / NEW, ["This circular replaces the old one.", RULE])
    write_pdf(raw / OLD, [f"{RULE} and file it monthly."])
    registry = root / "documents.yaml"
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
    index = root / "corpus.sqlite"
    build_index(raw, registry, index, "", lambda name: None)
    return GoldChecker.from_index(index)


def gold(
    section: str, *, page: int = 2, quote: str = RULE, **extra: object
) -> Scenario:
    citations = [{"document": extra.pop("document", NEW), "page": page, "quote": quote}]
    point: dict[str, object] = {"section": section, "point": "p", **extra}
    if not point.get("absent"):
        point["citations"] = citations
    return Scenario.model_validate(
        {"id": "g", "kind": "plan", "scenario": "s", "key_points": [point]}
    )


def test_a_verbatim_quote_on_its_page_passes(checker: GoldChecker) -> None:
    assert checker.problems([gold("plan")]) == []


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        (gold("plan", page=1), "quote wrong_page"),
        (
            gold("plan", quote="Every broker must retain audit trails for five years"),
            "quote not_found",
        ),
        (
            gold(
                "plan", quote="Every broker shall keep the audit trial for five years"
            ),
            "quote fixed",
        ),
        (gold("plan", document=OLD, page=1), "superseded"),
        (
            gold("open_questions", absent=["audit trail"]),
            "'audit trail' appears on 10_old.pdf p1",
        ),
    ],
)
def test_gold_that_the_pages_do_not_back_is_reported(
    checker: GoldChecker, scenario: Scenario, message: str
) -> None:
    problems = checker.problems([scenario])
    assert any(message in problem for problem in problems), problems


def test_absence_is_checked_on_whole_words(checker: GoldChecker) -> None:
    # "trail" is on the page; "rail" is only inside it.
    assert checker.problems([gold("open_questions", absent=["rail", "python"])]) == []


def test_an_open_question_may_cite_the_superseded_side_of_a_change(
    checker: GoldChecker,
) -> None:
    scenario = gold("open_questions", document=OLD, page=1)
    assert checker.problems([scenario]) == []


def test_a_run_that_stops_early_writes_beside_the_last_report() -> None:
    from planner.evaluation.report import report_path

    out = Path("reports/evaluate.json")
    assert report_path(out, complete=True) == out
    assert report_path(out, complete=False) == Path("reports/evaluate.partial.json")
    assert (
        report_path(Path("reports/optimize.csv"), False).name == "optimize.partial.csv"
    )


def test_a_stopped_evaluation_prints_no_scores_and_keeps_the_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from planner.evaluation import cli
    from planner.evaluation.runner import EvalRun

    async def stopped(*_: object) -> EvalRun:
        return EvalRun(stopped_because="daily limit")

    monkeypatch.setattr(cli, "evaluate", stopped)
    code = cli.main(["--eval", "eval/scenarios.jsonl", "--out", "reports/x.json"])
    printed = capsys.readouterr()
    assert code == cli.INCOMPLETE
    assert printed.out == ""
    assert "stopped early: daily limit" in printed.err
    assert (
        "reports/x.partial.json" in printed.err
        and "reports/x.json was left" in printed.err
    )
