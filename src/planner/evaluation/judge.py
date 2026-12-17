"""One judge call per answer: which items cover each key point, and whether
each claim's quotes support it.

Everything code can decide is decided before the call (sections, documents,
whether a quote is on its page), so the judge only answers what needs reading.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from planner.core.steps import (
    StepOutputError,
    Template,
    as_data,
    load_template,
    parse_json,
)
from planner.evaluation.gold import KeyPoint
from planner.evaluation.measures import (
    ClaimStatus,
    Item,
    Scored,
    code_status,
    point_result,
)
from planner.llm.base import StepPrompt
from planner.llm.ledger import RequestBudget
from planner.llm.router import Router
from planner.verify.citations import Verifier

JUDGE_STEP = "judge"
# The cap leaves room for a judge that thinks first; the reply itself is about
# 30 short verdicts.
JUDGE_MAX_OUTPUT = 4000
JUDGE_REPLY_TOKENS = 800


class JudgeFailed(Exception):
    """The judge's reply and its retry were both unusable."""


class _PointVerdict(BaseModel):
    id: str
    covered_by: list[str] = Field(default_factory=list)
    note: str = ""


class _ClaimVerdict(BaseModel):
    id: str
    supported: bool
    note: str = ""


class _Reply(BaseModel):
    key_points: list[_PointVerdict] = Field(default_factory=list)
    claims: list[_ClaimVerdict] = Field(default_factory=list)


@dataclass(frozen=True)
class Judgement:
    covered_by: dict[str, list[str]]
    notes: dict[str, str]
    supported: dict[str, bool]


def render_items(items: Sequence[Item]) -> str:
    lines = []
    for item in items:
        lines.append(f"{item.id} [{item.section}] {item.text}")
        lines += [
            f'    quote ({c.document} p{c.page}): "{c.quote}"' for c in item.on_page
        ]
    return "\n".join(lines) or "(the answer is empty)"


def judge_prompt(
    template: Template,
    scenario: str,
    items: Sequence[Item],
    points: Sequence[KeyPoint],
    claim_ids: Sequence[str],
) -> StepPrompt:
    return template.render(
        JUDGE_MAX_OUTPUT,
        scenario=as_data(scenario),
        answer=render_items(items),
        key_points="\n".join(f"K{n} {p.point}" for n, p in enumerate(points, 1)),
        claims=", ".join(claim_ids) or "none",
    )


def parse_judgement(
    text: str, point_ids: Sequence[str], claim_ids: Sequence[str]
) -> Judgement:
    try:
        reply = _Reply.model_validate(parse_json(text))
    except ValueError as error:
        raise StepOutputError(
            f"judge reply does not fit the schema: {error}"
        ) from error
    covered = {v.id: v.covered_by for v in reply.key_points}
    supported = {v.id: v.supported for v in reply.claims}
    missing = [i for i in point_ids if i not in covered] + [
        i for i in claim_ids if i not in supported
    ]
    if missing:
        raise StepOutputError(f"judge gave no verdict for {', '.join(missing)}")
    notes = {v.id: v.note for v in [*reply.key_points, *reply.claims]}
    return Judgement(covered, notes, supported)


class Judge:
    def __init__(
        self,
        router: Router,
        template: Template,
        current: frozenset[str] = frozenset(),
    ) -> None:
        # Documents in force: any of them may prove a point.
        self.current = current
        self.router = router
        self.template = template
        # What every judge reply cost, replays included; kept out of cost per answer.
        self.spent_usd = 0.0
        # Tokens over every judge reply, so the optimizer can estimate its next run.
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @classmethod
    def load(cls, router: Router, prompts_path: Path, verifier: Verifier) -> Judge:
        return cls(router, load_template(prompts_path / "judge.md"), verifier.in_force)

    async def score(
        self,
        scenario: str,
        items: Sequence[Item],
        points: Sequence[KeyPoint],
        budget: RequestBudget,
        deadline: float,
    ) -> Scored:
        """Score one answer. Raises JudgeFailed if no usable verdict came back."""
        claims = {item.id: code_status(item) for item in items if item.is_claim}
        to_judge = [item_id for item_id, status in claims.items() if status is None]
        point_ids = [f"K{n}" for n in range(1, len(points) + 1)]

        if items:
            judgement = await self._ask(
                scenario, items, points, to_judge, budget, deadline
            )
        else:
            # Nothing to read: every point is missed and there are no claims.
            judgement = Judgement({i: [] for i in point_ids}, {}, {})

        statuses: dict[str, ClaimStatus] = {
            item_id: status
            or ("supported" if judgement.supported[item_id] else "unsupported")
            for item_id, status in claims.items()
        }
        results = [
            point_result(
                point,
                items,
                judgement.covered_by[pid],
                judgement.notes.get(pid, ""),
                claims=statuses,
                current=self.current,
            )
            for pid, point in zip(point_ids, points, strict=True)
        ]
        return Scored(points=results, claims=statuses)

    async def _ask(
        self,
        scenario: str,
        items: Sequence[Item],
        points: Sequence[KeyPoint],
        claim_ids: list[str],
        budget: RequestBudget,
        deadline: float,
    ) -> Judgement:
        point_ids = [f"K{n}" for n in range(1, len(points) + 1)]
        prompt = judge_prompt(self.template, scenario, items, points, claim_ids)
        reason = ""
        for _ in range(2):
            asked = prompt
            if reason:
                note = f"\n\nYour earlier reply could not be used ({reason}). Reply with only the JSON object."
                asked = StepPrompt(
                    prompt.system, prompt.user + note, prompt.max_output_tokens
                )
            result = await self.router.call(JUDGE_STEP, asked, budget, deadline)
            self.spent_usd += result.cost_usd
            self.calls += 1
            self.input_tokens += result.input_tokens
            self.output_tokens += result.output_tokens
            try:
                return parse_judgement(result.text, point_ids, claim_ids)
            except StepOutputError as error:
                reason = str(error)
        raise JudgeFailed(reason)
