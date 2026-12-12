"""One planning request: analyze, retrieve, draft, verify, and repair at most once.

    analyze (model)  -> search terms, and whether the question is about a change
    retrieve (code)  -> labelled passages within the context budget
    draft (model)    -> plan, not_allowed, open_questions as JSON
    verify (code)    -> keep only items whose quotes are on the cited pages
    repair (model)   -> one round, only if verify found problems: the failed
                        items are asked for again, or the whole draft if its
                        JSON was unusable

Whatever still fails after that round becomes an open question, so an
unsupported claim is never returned as a rule.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from planner.api.schemas import (
    Answer,
    ModelUsed,
    NotAllowed,
    OpenQuestion,
    PlanResponse,
    PlanStep,
    Usage,
)
from planner.core.steps import (
    Analysis,
    Prompts,
    StepOutputError,
    analyze_prompt,
    draft_prompt,
    parse_analysis,
    parse_answer,
    repair_prompt,
    retry_prompt,
)
from planner.docs.retrieve import Passage, Retriever
from planner.llm.ledger import BudgetExceeded, RequestBudget
from planner.llm.router import AllModelsFailed, DeadlineExceeded, Router
from planner.verify.citations import Problem, Verdict, Verifier

log = logging.getLogger(__name__)

NO_PASSAGES = OpenQuestion(
    question="Which of the supplied rules apply to this scenario?",
    why_unclear="No passage in the supplied documents matched the scenario.",
)


# Used when the analyze step fails: search with the scenario's own words.
NO_ANALYSIS = Analysis(search_terms=[], about_change=False)


class ModelOutputInvalid(Exception):
    """Neither the draft nor its retry gave a usable JSON answer."""


@dataclass(frozen=True)
class PlanOutcome:
    response: PlanResponse
    # What the search used, so a wrong answer can be traced to retrieval.
    analysis: Analysis
    passages: list[Passage]
    repaired: bool
    # Counts across the draft and the repair, for the hallucination measure.
    citations_checked: int
    citations_failed: int
    moved_to_open_questions: int


@dataclass
class _Run:
    """What one request has done so far."""

    started: float
    models: list[ModelUsed]
    analysis: Analysis
    passages: list[Passage]
    repaired: bool = False


class Planner:
    def __init__(
        self,
        router: Router,
        retriever: Retriever,
        verifier: Verifier,
        prompts: Prompts,
        *,
        context_tokens: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.router = router
        self.retriever = retriever
        self.verifier = verifier
        self.prompts = prompts
        self.context_tokens = context_tokens
        self.clock = clock

    async def plan(
        self, scenario: str, budget: RequestBudget, deadline: float
    ) -> PlanOutcome:
        run = _Run(started=self.clock(), models=[], analysis=NO_ANALYSIS, passages=[])
        run.analysis = await self._analyze(scenario, budget, deadline, run)
        run.passages = self.retriever.search(
            [scenario, *run.analysis.search_terms],
            max_tokens=self.context_tokens,
            history=run.analysis.about_change,
        )
        if not run.passages:
            empty = Verdict(Answer(open_questions=[NO_PASSAGES]), (), 0, 0)
            return self._outcome(empty, budget, run)

        prompt = draft_prompt(self.prompts, scenario, run.passages)
        draft = await self.router.call("draft", prompt, budget, deadline)
        run.models.append(ModelUsed(step="draft", model=draft.model_id))
        try:
            verdict = self.verifier.check(parse_answer(draft.text))
        except StepOutputError as error:
            verdict = await self._retry(scenario, str(error), budget, deadline, run)
        else:
            if not verdict.ok:
                verdict = await self._repair(scenario, verdict, budget, deadline, run)
        return self._outcome(verdict, budget, run)

    async def _analyze(
        self, scenario: str, budget: RequestBudget, deadline: float, run: _Run
    ) -> Analysis:
        """Search terms from the model, or the raw scenario alone if that fails."""
        try:
            result = await self.router.call(
                "analyze", analyze_prompt(self.prompts, scenario), budget, deadline
            )
            analysis = parse_analysis(result.text)
        except (AllModelsFailed, StepOutputError) as error:
            log.warning(
                "analyze failed, searching with the scenario alone: %s", _why(error)
            )
            return NO_ANALYSIS
        run.models.append(ModelUsed(step="analyze", model=result.model_id))
        return analysis

    async def _repair(
        self,
        scenario: str,
        first: Verdict,
        budget: RequestBudget,
        deadline: float,
        run: _Run,
    ) -> Verdict:
        """Ask once more for the failed items and add what now verifies.

        If the repair cannot run or its reply is unusable, the draft's verified
        items stand and the failed ones become open questions.
        """
        failed = Answer(
            plan=[p.item for p in first.problems if isinstance(p.item, PlanStep)],
            not_allowed=[
                p.item for p in first.problems if isinstance(p.item, NotAllowed)
            ],
        )
        problems = [_describe(problem) for problem in first.problems]
        prompt = repair_prompt(self.prompts, scenario, run.passages, failed, problems)
        try:
            result = await self.router.call("repair", prompt, budget, deadline)
        except (AllModelsFailed, BudgetExceeded, DeadlineExceeded) as error:
            log.warning("repair skipped, keeping the verified draft: %s", _why(error))
            return first
        run.models.append(ModelUsed(step="repair", model=result.model_id))
        run.repaired = True
        try:
            fixed = self.verifier.check(parse_answer(result.text))
        except StepOutputError as error:
            log.warning("repair reply unusable, keeping the verified draft: %s", error)
            return first
        merged = Answer(
            plan=[*first.answer.plan, *fixed.answer.plan],
            not_allowed=[*first.answer.not_allowed, *fixed.answer.not_allowed],
            open_questions=[*first.answer.open_questions, *fixed.answer.open_questions],
        )
        return Verdict(
            merged,
            fixed.problems,
            first.citations_checked + fixed.citations_checked,
            first.citations_failed + fixed.citations_failed,
        )

    async def _retry(
        self,
        scenario: str,
        reason: str,
        budget: RequestBudget,
        deadline: float,
        run: _Run,
    ) -> Verdict:
        """The draft's JSON was unusable: ask for the whole answer once more."""
        prompt = retry_prompt(self.prompts, scenario, run.passages, reason)
        result = await self.router.call("repair", prompt, budget, deadline)
        run.models.append(ModelUsed(step="repair", model=result.model_id))
        run.repaired = True
        try:
            return self.verifier.check(parse_answer(result.text))
        except StepOutputError as error:
            raise ModelOutputInvalid(
                f"draft and retry replies were unusable: {error}"
            ) from error

    def _outcome(
        self, verdict: Verdict, budget: RequestBudget, run: _Run
    ) -> PlanOutcome:
        answer = _move_to_open_questions(verdict.answer, verdict.problems)
        usage = Usage(
            cost_usd=budget.spent_usd,
            input_tokens=budget.input_tokens,
            output_tokens=budget.output_tokens,
            latency_ms=round((self.clock() - run.started) * 1000),
            models=run.models,
        )
        return PlanOutcome(
            response=PlanResponse(**answer.model_dump(), usage=usage),
            analysis=run.analysis,
            passages=run.passages,
            repaired=run.repaired,
            citations_checked=verdict.citations_checked,
            citations_failed=verdict.citations_failed,
            moved_to_open_questions=len(verdict.problems),
        )


def _describe(problem: Problem) -> str:
    label = "plan step" if problem.section == "plan" else "not_allowed item"
    return f"{label} {problem.text!r}: {'; '.join(problem.reasons)}"


def _why(error: Exception) -> str:
    """The error, with each model's own reason when every model failed."""
    if isinstance(error, AllModelsFailed):
        return f"{error} [{'; '.join(str(e) for e in error.errors)}]"
    return str(error)


def _move_to_open_questions(answer: Answer, problems: tuple[Problem, ...]) -> Answer:
    moved = [
        OpenQuestion(
            question=problem.text,
            why_unclear=(
                "Not stated as a rule: the supplied documents were not found to support it ("
                + "; ".join(problem.reasons)
                + ")."
            ),
        )
        for problem in problems
    ]
    return answer.model_copy(
        update={"open_questions": [*answer.open_questions, *moved]}
    )
