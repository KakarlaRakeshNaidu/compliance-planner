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
from dataclasses import dataclass, field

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
from planner.llm.base import StepPrompt, StepResult
from planner.llm.ledger import NANO, BudgetExceeded, RequestBudget
from planner.llm.router import (
    AllModelsFailed,
    DeadlineExceeded,
    Router,
    estimate_tokens,
)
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
    # The first readable draft before verify, so evaluation can show what
    # verify caught. None when no draft could be read.
    draft: Answer | None = None
    # Time the steps waited for a model's per-minute window (see StepResult).
    queued_ms: int = 0
    # Tokens (input, output) per searched step; repair counts under "draft"
    # because it uses the draft model. The optimizer estimates runs from these.
    step_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class _Run:
    """What one request has done so far."""

    started: float
    models: list[ModelUsed]
    analysis: Analysis
    passages: list[Passage]
    repaired: bool = False
    draft: Answer | None = None
    queued_ms: int = 0
    # A step replayed from the evaluation cache costs the budget nothing and
    # takes no time, so its recorded numbers are added back for the report.
    replayed_ms: int = 0
    replayed_nano: int = 0
    replayed_input: int = 0
    replayed_output: int = 0
    step_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)

    def took(self, step: str, result: StepResult) -> None:
        self.models.append(ModelUsed(step=step, model=result.model_id))
        self.queued_ms += result.queued_ms
        key = "draft" if step == "repair" else step
        seen_in, seen_out = self.step_tokens.get(key, (0, 0))
        self.step_tokens[key] = (
            seen_in + result.input_tokens,
            seen_out + result.output_tokens,
        )
        if result.cached:
            self.replayed_ms += result.latency_ms
            self.replayed_nano += round(result.cost_usd * NANO)
            self.replayed_input += result.input_tokens
            self.replayed_output += result.output_tokens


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
        stop_on_quota: bool = False,
    ) -> None:
        self.router = router
        self.retriever = retriever
        self.verifier = verifier
        self.prompts = prompts
        self.context_tokens = context_tokens
        self.clock = clock
        # The service answers with what it has when analyze or repair cannot
        # run. Evaluation sets this instead: a step skipped only because a
        # quota or the total budget ran out would score an answer the model
        # never gave, so the error goes up and the run stops and resumes later.
        self.stop_on_quota = stop_on_quota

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
        run.took("draft", draft)
        try:
            run.draft = parse_answer(draft.text)
            verdict = self.verifier.check(run.draft)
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
            if self.stop_on_quota and out_of_quota(error):
                raise
            log.warning(
                "analyze failed, searching with the scenario alone: %s", _why(error)
            )
            return NO_ANALYSIS
        run.took("analyze", result)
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
        draft = draft_prompt(self.prompts, scenario, run.passages)
        prompt = fit_repair_prompt(
            self.prompts,
            scenario,
            run.passages,
            failed,
            problems,
            room=estimate_tokens(draft) + draft.max_output_tokens,
        )
        try:
            result = await self.router.call("repair", prompt, budget, deadline)
        except (AllModelsFailed, BudgetExceeded, DeadlineExceeded) as error:
            if self.stop_on_quota and out_of_quota(error):
                raise
            log.warning("repair skipped, keeping the verified draft: %s", _why(error))
            return first
        run.took("repair", result)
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
        run.took("repair", result)
        run.repaired = True
        try:
            run.draft = parse_answer(result.text)
            return self.verifier.check(run.draft)
        except StepOutputError as error:
            raise ModelOutputInvalid(
                f"draft and retry replies were unusable: {error}"
            ) from error

    def _outcome(
        self, verdict: Verdict, budget: RequestBudget, run: _Run
    ) -> PlanOutcome:
        answer = _move_to_open_questions(verdict.answer, verdict.problems)
        usage = Usage(
            cost_usd=(budget.spent_nano + run.replayed_nano) / NANO,
            input_tokens=budget.input_tokens + run.replayed_input,
            output_tokens=budget.output_tokens + run.replayed_output,
            latency_ms=round((self.clock() - run.started) * 1000) + run.replayed_ms,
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
            draft=run.draft,
            queued_ms=run.queued_ms,
            step_tokens=run.step_tokens,
        )


def fit_repair_prompt(
    prompts: Prompts,
    scenario: str,
    passages: list[Passage],
    failed: Answer,
    problems: list[str],
    *,
    room: int,
) -> StepPrompt:
    """The repair prompt, its input estimate plus output cap within `room` tokens.

    `room` is the size of the draft call, which the context budget keeps inside
    a model's per-minute token window. Repair also carries the failed items, so
    with every passage it can outgrow every window and never run at all. The
    lowest-ranked passages go first; those a failed item cites go last, since a
    fix most likely quotes the page it already pointed at.
    """
    cited = {
        (citation.document, citation.page)
        for item in [*failed.plan, *failed.not_allowed]
        for citation in item.citations
    }
    kept = list(passages)
    while True:
        prompt = repair_prompt(prompts, scenario, kept, failed, problems)
        if not kept or estimate_tokens(prompt) + prompt.max_output_tokens <= room:
            return prompt
        uncited = [p for p in kept if (p.document, p.page) not in cited]
        kept.remove(uncited[-1] if uncited else kept[-1])


def _describe(problem: Problem) -> str:
    label = "plan step" if problem.section == "plan" else "not_allowed item"
    return f"{label} {problem.text!r}: {'; '.join(problem.reasons)}"


def out_of_quota(error: Exception) -> bool:
    """Every model was rate limited, or the total budget is spent."""
    if isinstance(error, BudgetExceeded):
        return error.scope == "total"
    return isinstance(error, AllModelsFailed) and error.rate_limited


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
