"""Check every citation against the page it names. Plain code, no model.

This is the main guard against invented answers: a plan step or a "not
allowed" item stays in the answer only if at least one of its quotes is really
on the cited page of a supplied document.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Generic, Literal, TypeVar

from planner.api.schemas import Answer, Citation, NotAllowed, PlanStep
from planner.docs.index import connect
from planner.verify.normalize import source_words, words

# Shorter quotes ("the broker shall") match almost anywhere; longer ones stop
# being quotes and start being copies.
MIN_QUOTE_WORDS = 6
MAX_QUOTE_WORDS = 40
# A retyped quote this close to the page is the page; it is replaced by the
# page's own words so returned quotes are always verbatim.
FUZZY_MIN = 0.95
# A near match may fix spelling, never meaning: "would" for "wouldn't" or "10"
# for "100" is a few characters but the opposite rule.
NEGATIONS = frozenset({"not", "no", "never", "nor", "neither", "cannot", "without"})

Status = Literal[
    "ok",
    "fixed",
    "wrong_page",
    "too_short",
    "too_long",
    "unknown_document",
    "no_such_page",
    "not_found",
]
USABLE: frozenset[Status] = frozenset({"ok", "fixed", "wrong_page"})


@dataclass(frozen=True)
class CitationCheck:
    status: Status
    # The citation to keep: the page's exact words, and the right page number
    # when the quote was found on another page of the same document.
    citation: Citation

    @property
    def usable(self) -> bool:
        return self.status in USABLE


@dataclass(frozen=True)
class Problem:
    section: Literal["plan", "not_allowed"]
    text: str
    reasons: tuple[str, ...]
    # The item as the model wrote it, so a repair can be shown exactly what failed.
    item: PlanStep | NotAllowed


@dataclass(frozen=True)
class Verdict:
    # Only the items that passed, with their citations corrected.
    answer: Answer
    problems: tuple[Problem, ...]
    citations_checked: int
    citations_failed: int

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass(frozen=True)
class _Page:
    pairs: list[tuple[str, str]]
    # " w1 w2 ... " so a quote matches whole words only.
    padded: str


class Verifier:
    def __init__(self, pages: dict[str, list[str]], statuses: dict[str, str]) -> None:
        self._pages = {
            document: [_page(text) for text in texts]
            for document, texts in pages.items()
        }
        self._statuses = statuses

    @classmethod
    def from_index(cls, index_path: Path) -> Verifier:
        pages: dict[str, list[str]] = {}
        with contextlib.closing(connect(index_path)) as db:
            for document, text in db.execute(
                "SELECT document, text FROM pages ORDER BY document, number"
            ):
                pages.setdefault(document, []).append(text)
            statuses = dict(db.execute("SELECT file, status FROM documents"))
        return cls(pages, statuses)

    def check_citation(self, citation: Citation) -> CitationCheck:
        quote = words(citation.quote)
        if len(quote) < MIN_QUOTE_WORDS:
            return CitationCheck("too_short", citation)
        if len(quote) > MAX_QUOTE_WORDS:
            return CitationCheck("too_long", citation)
        pages = self._pages.get(citation.document)
        if pages is None:
            return CitationCheck("unknown_document", citation)
        if not 1 <= citation.page <= len(pages):
            return CitationCheck("no_such_page", citation)

        page = pages[citation.page - 1]
        if (exact := _exact(page, quote)) is not None:
            return CitationCheck("ok", citation.model_copy(update={"quote": exact}))
        if (close := _fuzzy(page, quote)) is not None:
            return CitationCheck("fixed", citation.model_copy(update={"quote": close}))
        for number, other in enumerate(pages, start=1):
            if number != citation.page and (exact := _exact(other, quote)) is not None:
                fixed = citation.model_copy(update={"page": number, "quote": exact})
                return CitationCheck("wrong_page", fixed)
        return CitationCheck("not_found", citation)

    def check(self, answer: Answer) -> Verdict:
        steps = [self._check_item("plan", item, item.step) for item in answer.plan]
        refusals = [
            self._check_item("not_allowed", item, item.what)
            for item in answer.not_allowed
        ]
        results: list[_Checked[PlanStep] | _Checked[NotAllowed]] = [*steps, *refusals]
        verified = Answer(
            plan=[r.item for r in steps if r.item is not None],
            not_allowed=[r.item for r in refusals if r.item is not None],
            open_questions=answer.open_questions,
        )
        return Verdict(
            verified,
            tuple(r.problem for r in results if r.problem is not None),
            sum(r.checked for r in results),
            sum(r.failed for r in results),
        )

    def _check_item(
        self, section: Literal["plan", "not_allowed"], item: Item, text: str
    ) -> _Checked[Item]:
        checks = [self.check_citation(c) for c in item.citations]
        kept = _unique([c.citation for c in checks if c.usable])
        reasons = [
            f"citation {c.citation.document} p{c.citation.page}: {c.status.replace('_', ' ')}"
            for c in checks
            if not c.usable
        ]
        failed = len(reasons)
        if not kept:
            reasons.insert(0, "no citation supports it")
        elif all(self._statuses.get(c.document) == "superseded" for c in kept):
            reasons.insert(0, "it cites only superseded documents")
        else:
            fixed = item.model_copy(update={"citations": kept})
            return _Checked(fixed, None, len(checks), failed)
        return _Checked(
            None, Problem(section, text, tuple(reasons), item), len(checks), failed
        )


Item = TypeVar("Item", PlanStep, NotAllowed)


@dataclass(frozen=True)
class _Checked(Generic[Item]):
    item: Item | None
    problem: Problem | None
    checked: int
    failed: int


def _page(text: str) -> _Page:
    pairs = source_words(text)
    return _Page(pairs, " " + " ".join(normal for _, normal in pairs) + " ")


def _exact(page: _Page, quote: list[str]) -> str | None:
    position = page.padded.find(" " + " ".join(quote) + " ")
    if position < 0:
        return None
    start = page.padded.count(" ", 0, position + 1) - 1
    return " ".join(original for original, _ in page.pairs[start : start + len(quote)])


def _fuzzy(page: _Page, quote: list[str]) -> str | None:
    """The page's words for the closest window, if it is close enough and
    says the same thing.

    Windows one word shorter and longer are tried too, because a retyped quote
    can split or join a word ("tech savvy" for "tech-savvy").
    """
    target = " ".join(quote)
    meaning = _meaning(quote)
    best, best_span = 0.0, (0, 0)
    for size in (len(quote) - 1, len(quote), len(quote) + 1):
        for start in range(len(page.pairs) - size + 1):
            window = [normal for _, normal in page.pairs[start : start + size]]
            matcher = SequenceMatcher(None, target, " ".join(window), autojunk=False)
            if (
                matcher.real_quick_ratio() < FUZZY_MIN
                or matcher.quick_ratio() < FUZZY_MIN
            ):
                continue
            ratio = matcher.ratio()
            if ratio > best and _meaning(window) == meaning:
                best, best_span = ratio, (start, start + size)
    if best < FUZZY_MIN:
        return None
    return " ".join(original for original, _ in page.pairs[best_span[0] : best_span[1]])


def _meaning(normal_words: list[str]) -> tuple[list[str], list[str]]:
    """The words a near match must not change: negations and numbers, in order."""
    negations = [w for w in normal_words if w in NEGATIONS or w.endswith("n't")]
    numbers = [w for w in normal_words if any(ch.isdigit() for ch in w)]
    return negations, numbers


def _unique(citations: list[Citation]) -> list[Citation]:
    seen: dict[tuple[str, int, str], Citation] = {}
    for citation in citations:
        seen.setdefault((citation.document, citation.page, citation.quote), citation)
    return list(seen.values())
