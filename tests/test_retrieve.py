from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fakes import FakeEmbedder, write_pdf

from planner.docs.ingest import build_index
from planner.docs.retrieve import IndexMissing, Passage, Retriever, fuse, match_query

OLD = "a_2025.pdf"  # replaced by NEW
NEW = "b_2026.pdf"
BASE = "c_2025.pdf"  # partly amended by FIX
FIX = "d_2026.pdf"

SHARED = (
    "Every algo order must carry the exchange algo identifier\n"
    "and the broker must keep an audit trail of each order\n"
    "for at least five years after the order was placed."
)
OLD_ONLY = "The legacy fax confirmation rule applies to every order."


def entry(file: str, status: str, **extra: object) -> dict[str, object]:
    return {
        "file": file,
        "issuer": "NSE",
        "title": file,
        "dated": "2026-01-01",
        "status": status,
        **extra,
    }


def link(kind: str, target: str, quote: str) -> dict[str, object]:
    return {"kind": kind, "target": target, "page": 1, "quote": quote}


@pytest.fixture
def index(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    # The old edition's first page has one extra line the new edition dropped.
    write_pdf(raw / OLD, [f"{SHARED}\nsent by facsimile", OLD_ONLY])
    write_pdf(raw / NEW, [f"This circular replaces a.\n{SHARED}"])
    write_pdf(
        raw / BASE,
        [
            "Static IP whitelisting is required for API orders.",
            "The provider shall complete its ISO certificate within six months.",
        ],
    )
    write_pdf(
        raw / FIX,
        [
            "The following sections shall stand revised.\n1.\n"
            "The provider shall complete its ISO certificate within three months."
        ],
    )
    registry = tmp_path / "documents.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "documents": [
                    entry(OLD, "superseded"),
                    entry(
                        NEW,
                        "in_force",
                        changes=[link("supersedes", OLD, "replaces a.")],
                    ),
                    entry(BASE, "partly_amended"),
                    entry(
                        FIX,
                        "in_force",
                        changes=[link("amends", BASE, "shall stand revised")],
                    ),
                ],
                "conflicts": [
                    {
                        "document": BASE,
                        "page": 1,
                        "words": "Static IP whitelisting",
                        "note": "two readings",
                    }
                ],
                "replacements": [
                    {
                        "document": BASE,
                        "page": 2,
                        "words": "certificate within six months",
                        "by": "d p1 | certificate within three months",
                    }
                ],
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
                        "id": "access",
                        "about": "API access",
                        "rules": ["c p1 | Static IP whitelisting"],
                    },
                    {
                        "id": "certificates",
                        "about": "ISO certificates",
                        "rules": ["c p2 | certificate within six months"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    path = tmp_path / "corpus.sqlite"
    build_index(raw, registry, path, "fake-v1", FakeEmbedder, topics_path=topics)
    return path


def ids(passages: list[Passage]) -> list[str]:
    return [p.chunk_id for p in passages]


def test_fusion_puts_ids_both_rankings_like_first() -> None:
    assert list(fuse([["a", "b", "c"], ["c", "a"]])) == ["a", "c", "b"]
    assert fuse([]) == {}


def test_query_words_are_quoted_so_user_text_is_never_fts_syntax() -> None:
    assert (
        match_query('What does "AND" NEAR( the API-key* do?')
        == '"near" OR "api" OR "key"'
    )
    assert match_query("?? the of !!") == ""


def test_current_question_gets_the_replacing_text_not_the_replaced(index: Path) -> None:
    passages = Retriever(index, FakeEmbedder("fake-v1")).search(
        ["audit trail years"], max_tokens=2000
    )
    assert f"{NEW}#p1c1" in ids(passages)
    assert all(p.document != OLD for p in passages)


def test_a_hit_on_replaced_text_is_swapped_for_the_same_text_in_the_new_edition(
    index: Path,
) -> None:
    # Only the old page says "facsimile", but the rest of it is the new page.
    passages = Retriever(index, None).search(["facsimile"], max_tokens=2000)
    assert ids(passages) == [f"{NEW}#p1c1"]


def test_text_the_new_edition_dropped_is_not_shown(index: Path) -> None:
    passages = Retriever(index, None).search(
        ["legacy fax confirmation"], max_tokens=2000
    )
    assert all(p.document != OLD for p in passages)


def test_a_picked_topic_brings_its_rules_before_any_search_hit(index: Path) -> None:
    passages = Retriever(index, None).search(
        ["audit trail"], max_tokens=2000, topics=["access"]
    )
    assert [p.topic for p in passages][:1] == ["access"]
    assert passages[0].text.startswith("Static IP whitelisting")
    assert any(p.document == NEW and p.topic == "" for p in passages)


def test_a_replaced_clause_is_shown_as_its_replacement(index: Path) -> None:
    """The register still points at the old wording; the newest rule must win."""
    passages = Retriever(index, None).search(
        ["unrelated"], max_tokens=2000, topics=["certificates"]
    )
    rule = passages[0]
    assert rule.document == FIX and "three months" in rule.text
    assert rule.replaced is not None and "six months" in rule.replaced.text
    assert "REPLACES c p2" in rule.render()
    assert all("six months" not in p.text for p in passages)


def test_without_a_topic_the_best_scoring_ones_are_used(index: Path) -> None:
    passages = Retriever(index, None).search(
        ["static IP whitelisting"], max_tokens=2000
    )
    assert passages[0].topic == "access"


def test_labels_show_document_date_status_and_conflicts(index: Path) -> None:
    retriever = Retriever(index, None)
    base = retriever.search(["x"], max_tokens=2000, topics=["access"])[0]
    assert base.label == (f"{BASE} (NSE, 2026-01-01), in force, amended by {FIX}")
    assert base.disputed == "two readings"
    assert base.render() == (
        "[c p1] Static IP whitelisting is required for API orders."
    )
    current = next(
        p
        for p in retriever.search(["audit trail"], max_tokens=2000)
        if p.document == NEW
    )
    assert current.label == f"{NEW} (NSE, 2026-01-01), in force, replaces {OLD}"
    assert current.disputed == ""


def test_words_no_document_has_are_found_in_any_form(index: Path) -> None:
    retriever = Retriever(index, None)
    assert retriever.unknown_words("Static-IP orders for Python copy-trading") == [
        "python",
        "copy-trading",
    ]
    # "registers" and "required" appear in other forms, or not at all needed.
    assert retriever.unknown_words("The provider requires certificates") == []
    # A name in front of a known word is not a new thing.
    assert retriever.unknown_words("an IP-required order") == []


def test_results_fit_the_context_budget(index: Path) -> None:
    retriever = Retriever(index, None)
    everything = retriever.search(["order audit static IP"], max_tokens=10_000)
    assert len(everything) >= 2
    budget = everything[0].tokens() + 1
    cut = retriever.search(["order audit static IP"], max_tokens=budget)
    assert cut and sum(p.tokens() for p in cut) <= budget
    assert retriever.search(["order audit static IP"], max_tokens=0) == []


def test_vectors_find_passages_keywords_miss(index: Path) -> None:
    query = "zzzz qqqq"  # no keyword in any document
    assert Retriever(index, None).search([query], max_tokens=2000) == []
    with_vectors = Retriever(index, FakeEmbedder("fake-v1"))
    assert not with_vectors.keyword_only
    assert with_vectors.search([query], max_tokens=2000)


def test_keyword_only_when_the_embedding_model_differs_from_the_index(
    index: Path,
) -> None:
    retriever = Retriever(index, FakeEmbedder("other-model"))
    assert retriever.keyword_only
    assert retriever.search(["static IP"], max_tokens=2000)


def test_keyword_only_index_ignores_a_loaded_model(tmp_path: Path, index: Path) -> None:
    raw, registry = tmp_path / "raw", tmp_path / "documents.yaml"
    plain = tmp_path / "plain.sqlite"
    build_index(raw, registry, plain, "", FakeEmbedder)
    assert Retriever(plain, FakeEmbedder("fake-v1")).keyword_only


def test_punctuation_only_query_returns_nothing(index: Path) -> None:
    assert Retriever(index, None).search(["?!"], max_tokens=2000) == []


def test_missing_index_says_to_run_ingest(tmp_path: Path) -> None:
    with pytest.raises(IndexMissing, match="run ingest"):
        Retriever(tmp_path / "absent.sqlite", None)


def test_several_queries_are_fused_into_one_list(index: Path) -> None:
    retriever = Retriever(index, None)
    both = retriever.search(["static IP whitelisting", "audit trail"], max_tokens=2000)
    assert {p.document for p in both} == {BASE, NEW}
    assert retriever.search([], max_tokens=2000) == []
