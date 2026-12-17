"""The four measures the assignment asks for, and the code half of each check.

accuracy: share of expected key points the judge finds in an item of the
    right section, counted only if that item cites an expected document or
    another document in force whose quote supports it (open questions carry no
    citations, so they are exempt). The stricter share, expected documents
    only, is reported next to it.
hallucination rate: share of plan and not_allowed items with no citation,
    with no quote found on its cited page, or whose quotes the judge says do
    not support the item.
cost per answer: notional pipeline cost divided by the number of answers;
    the judge's cost is kept apart.
latency: p50 is the typical answer time, p95 the time 95 of 100 answers beat.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from planner.api.schemas import Answer, Citation
from planner.evaluation.gold import KeyPoint, Section
from planner.verify.citations import Verifier

ClaimStatus = Literal["supported", "no_citation", "not_on_page", "unsupported"]


@dataclass(frozen=True)
class Item:
    """One answer item as the judge sees it: P1.. plan, N1.. not_allowed, Q1.. open."""

    id: str
    section: Section
    text: str
    # Citations whose quote is on the cited page, checked by code.
    on_page: tuple[Citation, ...] = ()
    cited: bool = False

    @property
    def is_claim(self) -> bool:
        return self.section != "open_questions"

    @property
    def documents(self) -> set[str]:
        return {citation.document for citation in self.on_page}


def answer_items(answer: Answer, verifier: Verifier) -> list[Item]:
    def on_page(citations: list[Citation]) -> tuple[Citation, ...]:
        checks = [verifier.check_citation(c) for c in citations]
        # "ok" only: a near match or a quote from another page is not on the cited page.
        return tuple(check.citation for check in checks if check.status == "ok")

    items = [
        Item(
            f"P{n}",
            "plan",
            # Not `why`: code writes it from the document registry.
            s.step,
            on_page(s.citations),
            bool(s.citations),
        )
        for n, s in enumerate(answer.plan, 1)
    ]
    items += [
        Item(
            f"N{n}",
            "not_allowed",
            f"{r.what} Alternative: {r.alternative}",
            on_page(r.citations),
            bool(r.citations),
        )
        for n, r in enumerate(answer.not_allowed, 1)
    ]
    items += [
        Item(f"Q{n}", "open_questions", f"{q.question} Why unclear: {q.why_unclear}")
        for n, q in enumerate(answer.open_questions, 1)
    ]
    return items


def code_status(item: Item) -> ClaimStatus | None:
    """A claim's fault found by code alone, or None if the judge must decide."""
    if not item.cited:
        return "no_citation"
    if not item.on_page:
        return "not_on_page"
    return None


def raw_draft_flags(draft: Answer, verifier: Verifier) -> tuple[int, int]:
    """(claims, claims failing the code check) in the draft before verify.

    A note for the write-up on what verify catches, not a reported measure.
    """
    claims = [item for item in answer_items(draft, verifier) if item.is_claim]
    return len(claims), sum(code_status(item) is not None for item in claims)


@dataclass(frozen=True)
class PointResult:
    section: Section
    point: str
    covered: bool
    covered_by: tuple[str, ...]
    note: str = ""
    # Covered by an item citing one of the documents the key point lists.
    expected_document: bool = False


def point_result(
    point: KeyPoint,
    items: Sequence[Item],
    covered_by: Sequence[str],
    note: str = "",
    *,
    claims: Mapping[str, ClaimStatus] | None = None,
    current: frozenset[str] = frozenset(),
) -> PointResult:
    """The judge says which items carry the point; code checks section and source.

    Circulars repeat each other, so the expected documents cannot list every
    page that states a rule. An item counts if it cites one of them, or any
    document in force whose quote the judge found to support it.
    """
    by_id = {item.id: item for item in items}
    named = [
        item
        for i in covered_by
        if (item := by_id.get(i)) is not None and item.section == point.section
    ]
    expected = [
        item
        for item in named
        if point.section == "open_questions" or item.documents & point.documents
    ]
    elsewhere = [
        item
        for item in named
        if (claims or {}).get(item.id) == "supported" and item.documents & current
    ]
    return PointResult(
        point.section,
        point.point,
        bool(expected or elsewhere),
        tuple(covered_by),
        note,
        expected_document=bool(expected),
    )


@dataclass(frozen=True)
class Scored:
    """One answer's results. judged is False when the judge gave no usable reply."""

    points: list[PointResult] = field(default_factory=list)
    claims: dict[str, ClaimStatus] = field(default_factory=dict)
    judged: bool = True


@dataclass(frozen=True)
class AnswerRecord:
    scored: Scored
    cost_usd: float
    # Answer time without waiting for the model's per-minute window.
    latency_ms: int


@dataclass(frozen=True)
class Summary:
    accuracy: float
    # The same share counting only items that cite an expected document.
    strict_accuracy: float
    hallucination_rate: float
    cost_per_answer_usd: float
    p50_latency_ms: int
    p95_latency_ms: int
    answers: int
    key_points: int
    claims: int
    not_judged: int


def summarize(records: Sequence[AnswerRecord]) -> Summary:
    judged = [r.scored for r in records if r.scored.judged]
    points = [p for s in judged for p in s.points]
    claims = [status for s in judged for status in s.claims.values()]
    latencies = [r.latency_ms for r in records]
    return Summary(
        accuracy=_share(sum(p.covered for p in points), len(points)),
        strict_accuracy=_share(sum(p.expected_document for p in points), len(points)),
        hallucination_rate=_share(sum(c != "supported" for c in claims), len(claims)),
        cost_per_answer_usd=_share(sum(r.cost_usd for r in records), len(records)),
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        answers=len(records),
        key_points=len(points),
        claims=len(claims),
        not_judged=len(records) - len(judged),
    )


def percentile(values: Sequence[int], q: float) -> int:
    """Nearest rank: the smallest value that q percent of the values do not exceed."""
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[max(math.ceil(q / 100 * len(ordered)), 1) - 1]


def _share(part: float, whole: int) -> float:
    return part / whole if whole else 0.0
