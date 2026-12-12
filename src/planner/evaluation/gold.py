"""The evaluation set: scenarios and the key points a good answer must cover.

Each key point says which answer section it belongs in and which document
supports it, with the page and a verbatim quote. A key point that is an open
question may instead list words found nowhere in the documents: that is how
"the documents do not say" is checked rather than assumed.
"""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from planner.api.schemas import MAX_SCENARIO_CHARS, Citation
from planner.docs.index import connect
from planner.verify.citations import Verifier
from planner.verify.normalize import words

Kind = Literal["brief", "not_allowed", "not_settled", "amended", "plan"]
Section = Literal["plan", "not_allowed", "open_questions"]

# The smallest set the assignment accepts.
MIN_SCENARIOS = 25
MIN_PER_KIND: dict[str, int] = {
    "brief": 3,
    "not_allowed": 4,
    "not_settled": 4,
    "amended": 3,
}


class GoldError(Exception):
    """The evaluation file cannot be used, with the line and reason."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KeyPoint(_Strict):
    section: Section
    point: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    # Words or phrases that must not appear in any document.
    absent: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _supported(self) -> KeyPoint:
        if self.section != "open_questions" and not self.citations:
            raise ValueError("a plan or not_allowed point needs a citation")
        if self.absent and self.section != "open_questions":
            raise ValueError("only an open question can claim the documents are silent")
        return self

    @property
    def documents(self) -> set[str]:
        return {citation.document for citation in self.citations}


class Scenario(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_-]{1,32}$")
    kind: Kind
    # The small subset the optimizer screens with first; part of the full set.
    screening: bool = False
    scenario: str = Field(min_length=1, max_length=MAX_SCENARIO_CHARS)
    key_points: list[KeyPoint] = Field(min_length=1)


def load_scenarios(path: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            scenario = Scenario.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as error:
            raise GoldError(f"{path} line {number}: {error}") from error
        if scenario.id in seen:
            raise GoldError(f"{path} line {number}: repeats id {scenario.id!r}")
        seen.add(scenario.id)
        scenarios.append(scenario)
    if not scenarios:
        raise GoldError(f"{path} has no scenarios")
    return scenarios


def mix_problems(scenarios: list[Scenario]) -> list[str]:
    """What the set lacks against the assignment's minimum mix."""
    problems = []
    if len(scenarios) < MIN_SCENARIOS:
        problems.append(f"{len(scenarios)} scenarios, need {MIN_SCENARIOS}")
    kinds = Counter(s.kind for s in scenarios)
    for kind, least in MIN_PER_KIND.items():
        if kinds[kind] < least:
            problems.append(f"{kinds[kind]} {kind} scenarios, need {least}")
    screened = {s.kind for s in scenarios if s.screening}
    for kind in sorted(set(kinds) - screened):
        problems.append(f"no {kind} scenario in the screening subset")
    return problems


class GoldChecker:
    """Checks gold labels against the indexed page text, by code."""

    def __init__(
        self,
        verifier: Verifier,
        statuses: dict[str, str],
        pages: dict[str, list[str]],
    ) -> None:
        self.verifier = verifier
        self.statuses = statuses
        # Each page as one line of normalized words, padded so a phrase only
        # matches whole words.
        self._pages = {
            document: [f" {' '.join(words(text))} " for text in texts]
            for document, texts in pages.items()
        }

    @classmethod
    def from_index(cls, index_path: Path) -> GoldChecker:
        pages: dict[str, list[str]] = {}
        with contextlib.closing(connect(index_path)) as db:
            for document, text in db.execute(
                "SELECT document, text FROM pages ORDER BY document, number"
            ):
                pages.setdefault(document, []).append(text)
            statuses = dict(db.execute("SELECT file, status FROM documents"))
        return cls(Verifier(pages, statuses), statuses, pages)

    def problems(self, scenarios: list[Scenario]) -> list[str]:
        found: list[str] = []
        for scenario in scenarios:
            for number, point in enumerate(scenario.key_points, 1):
                where = f"{scenario.id} point {number}"
                found += self._citation_problems(where, point)
                found += self._absence_problems(where, point)
        return found

    def _citation_problems(self, where: str, point: KeyPoint) -> list[str]:
        found = []
        for citation in point.citations:
            label = f"{where}: {citation.document} p{citation.page}"
            # Gold must be the page's own words: a near match is not good enough.
            status = self.verifier.check_citation(citation).status
            if status != "ok":
                found.append(f"{label}: quote {status}")
            if (
                point.section != "open_questions"
                and self.statuses.get(citation.document) == "superseded"
            ):
                found.append(f"{label}: cites a superseded document")
        return found

    def _absence_problems(self, where: str, point: KeyPoint) -> list[str]:
        found = []
        for term in point.absent:
            phrase = f" {' '.join(words(term))} "
            hits = [
                f"{document} p{number}"
                for document, texts in self._pages.items()
                for number, text in enumerate(texts, 1)
                if phrase in text
            ]
            if hits:
                found.append(f"{where}: {term!r} appears on {', '.join(hits[:5])}")
        return found
