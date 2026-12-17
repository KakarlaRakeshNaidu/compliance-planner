"""One planning request: analyze, retrieve, draft, verify, and repair at most once.

    analyze (model)  -> the register topics the scenario touches
    retrieve (code)  -> numbered clauses within the context budget
    draft (model)    -> plan, not_allowed, open_questions, citing clause numbers
    verify (code)    -> quotes are on their pages and back the item's wording;
                        open questions are searched for once more
    repair (model)   -> one round, only for what verify doubts and for main
                        rules the draft left out: those points and their
                        clauses, or the whole draft if its JSON was
                        unusable

A plan step that still fails after that round is left out and logged. It is
not turned into an open question: those are for what the documents do not say.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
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
)
from planner.verify.citations import Problem, Verdict, Verifier
from planner.verify.normalize import stem, words

log = logging.getLogger(__name__)

NO_PASSAGES = OpenQuestion(
    question="Which of the supplied rules apply to this scenario?",
    why_unclear="No clause in the supplied documents was found to answer it.",
)


# How much of the request's time the analyze step may use.
ANALYZE_SHARE = 1 / 3

# Used when the analyze step fails: search picks the topics and the clauses.
NO_ANALYSIS = Analysis()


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
    items_dropped: int
    # The first readable draft before verify, so evaluation can show what
    # verify caught. None when no draft could be read.
    draft: Answer | None = None
    # Time the steps waited for a model's per-minute window (see StepResult).
    queued_ms: int = 0
    # Tokens (input, output) per searched step; repair counts under "draft"
    # because it uses the draft model. The optimizer estimates runs from these.
    step_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class _Doubtful:
    points: list[str] = field(default_factory=list)
    numbers: set[int] = field(default_factory=set)
    # Items that stand if the repair fails and give way to its reply if it runs.
    steps: list[PlanStep] = field(default_factory=list)
    questions: list[OpenQuestion] = field(default_factory=list)

    def add(self, point: str, numbers: Iterable[int]) -> None:
        listed = sorted(numbers)
        self.points.append(f"{point} Clauses: {', '.join(map(str, listed)) or 'none'}")
        self.numbers.update(listed)


@dataclass
class _Run:
    """What one request has done so far."""

    started: float
    models: list[ModelUsed]
    analysis: Analysis
    passages: list[Passage]
    # Scenario words found in no document.
    unknown: list[str] = field(default_factory=list)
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
            [scenario],
            topics=run.analysis.topics,
            max_tokens=self.context_tokens,
        )
        if not run.passages:
            empty = Verdict(Answer(open_questions=[NO_PASSAGES]), (), 0, 0)
            return self._outcome(empty, budget, run)

        run.unknown = self.retriever.unknown_words(scenario)
        prompt = draft_prompt(self.prompts, scenario, run.passages, run.unknown)
        draft = await self.router.call("draft", prompt, budget, deadline)
        run.took("draft", draft)
        try:
            run.draft = parse_answer(draft.text, run.passages)
            verdict = self.verifier.check(run.draft, scenario)
        except StepOutputError as error:
            verdict = await self._retry(
                scenario, retry_prompt(prompt, str(error)), budget, deadline, run
            )
        else:
            doubtful = self._doubtful(verdict, run)
            if doubtful.points:
                verdict = await self._repair(
                    scenario, verdict, doubtful, budget, deadline, run
                )
        return self._outcome(verdict, budget, run)

    async def _analyze(
        self, scenario: str, budget: RequestBudget, deadline: float, run: _Run
    ) -> Analysis:
        """Topics from the model, or none if that fails or takes too long.

        The service can answer without this step, so it gets a third of the
        time; the draft needs the rest. Evaluation waits for it as long as the
        quota takes.
        """
        if not self.stop_on_quota:
            deadline = self.clock() + (deadline - self.clock()) * ANALYZE_SHARE
        try:
            result = await self.router.call(
                "analyze",
                analyze_prompt(self.prompts, scenario, self.retriever.topics),
                budget,
                deadline,
            )
            analysis = parse_analysis(result.text)
        except (AllModelsFailed, DeadlineExceeded, StepOutputError) as error:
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
        doubtful: _Doubtful,
        budget: RequestBudget,
        deadline: float,
        run: _Run,
    ) -> Verdict:
        """Ask once more about the doubtful points only.

        If the repair cannot run or its reply is unusable, the draft's verified
        items and its questions stand.
        """
        prompt = repair_prompt(
            self.prompts, scenario, run.passages, doubtful.numbers, doubtful.points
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
            fixed = self.verifier.check(
                parse_answer(result.text, run.passages), scenario
            )
        except StepOutputError as error:
            log.warning("repair reply unusable, keeping the verified draft: %s", error)
            return first
        fixed_answer = _without_guesses(fixed.answer, first.answer, run.unknown)
        # The repair sees a few clauses only, so it cannot tell that the
        # documents are silent on anything it was not asked about.
        asked = [
            *(q.question for q in doubtful.questions),
            *(s.step for s in doubtful.steps),
            *(p.text for p in first.problems),
        ]
        questions = [
            q
            for q in fixed_answer.open_questions
            if any(_same_matter(q.question, text) for text in asked)
        ]
        merged = Answer(
            plan=[
                *(s for s in first.answer.plan if s not in doubtful.steps),
                *fixed_answer.plan,
            ],
            not_allowed=[*first.answer.not_allowed, *fixed_answer.not_allowed],
            open_questions=[
                *(
                    q
                    for q in first.answer.open_questions
                    if q not in doubtful.questions
                ),
                *questions,
            ],
        )
        return Verdict(
            merged,
            fixed.problems,
            first.citations_checked + fixed.citations_checked,
            first.citations_failed + fixed.citations_failed,
        )

    def _well_founded(self, question: OpenQuestion, run: _Run) -> bool:
        """Code can tell: it is about a word no document has, or a known conflict."""
        conflicts = {p.disputed for p in run.passages}
        text = f"{question.question} {question.why_unclear}"
        return question.why_unclear in conflicts or bool(_mentions(text, run.unknown))

    def _closest(self, text: str, run: _Run) -> list[int]:
        """The numbers of the clauses nearest to `text`, new ones added to the run."""
        numbers = []
        for passage in self.retriever.lookup(text):
            ids = [p.chunk_id for p in run.passages]
            if passage.chunk_id not in ids:
                run.passages.append(passage)
                ids.append(passage.chunk_id)
            numbers.append(ids.index(passage.chunk_id) + 1)
        return numbers

    def _left_out(self, verdict: Verdict, run: _Run) -> list[int]:
        """The main rules of the scenario's topics that no item cites."""
        answer = verdict.answer
        items = [*answer.plan, *answer.not_allowed, *(p.item for p in verdict.problems)]
        cited = {(c.document, *words(c.quote)) for i in items for c in i.citations}
        return [
            number
            for number, passage in enumerate(run.passages, start=1)
            if passage.main and (passage.document, *words(passage.text)) not in cited
        ]

    def _doubtful(self, verdict: Verdict, run: _Run) -> _Doubtful:
        """What the repair should look at, and the clauses to judge it by."""
        found = _Doubtful()
        for problem in verdict.problems:
            # It may have cited the wrong clause for a true rule, so show the
            # closest ones too.
            found.add(
                _describe(problem),
                {
                    *_numbers(problem.item, run.passages),
                    *self._closest(problem.text, run),
                },
            )
        for number in self._left_out(verdict, run):
            found.add(
                "nothing covers the clause below yet. If it binds a party in this "
                "scenario, return it as a plan step; if not, leave it out.",
                [number],
            )
        for step in verdict.answer.plan:
            # A rule cannot speak of what no document mentions; the step may be
            # settling a point that is open.
            if new := _mentions(step.step, run.unknown):
                found.steps.append(step)
                found.add(
                    f"plan step {step.step!r}: no document mentions {', '.join(new)}",
                    _numbers(step, run.passages),
                )
        for question in verdict.answer.open_questions:
            if self._well_founded(question, run):
                continue
            # The draft calls something open that the documents do mention, so
            # show the closest clauses, also those the draft never saw.
            numbers = self._closest(question.question, run)
            found.questions.append(question)
            found.add(
                f"open question {question.question!r} ({question.why_unclear})", numbers
            )
        return found

    async def _retry(
        self,
        scenario: str,
        prompt: StepPrompt,
        budget: RequestBudget,
        deadline: float,
        run: _Run,
    ) -> Verdict:
        """The draft's JSON was unusable: ask for the whole answer once more."""
        result = await self.router.call("repair", prompt, budget, deadline)
        run.took("repair", result)
        run.repaired = True
        try:
            run.draft = parse_answer(result.text, run.passages)
            return self.verifier.check(run.draft, scenario)
        except StepOutputError as error:
            raise ModelOutputInvalid(
                f"draft and retry replies were unusable: {error}"
            ) from error

    def _outcome(
        self, verdict: Verdict, budget: RequestBudget, run: _Run
    ) -> PlanOutcome:
        answer = verdict.answer
        for problem in verdict.problems:
            # Reasons only: logs never carry scenario or document text.
            log.warning("left out an unproved item: %s", "; ".join(problem.reasons))
        if not (answer.plan or answer.not_allowed or answer.open_questions):
            answer = Answer(open_questions=[NO_PASSAGES])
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
            items_dropped=len(verdict.problems),
            draft=run.draft,
            queued_ms=run.queued_ms,
            step_tokens=run.step_tokens,
        )


def _numbers(item: PlanStep | NotAllowed, passages: list[Passage]) -> list[int]:
    """The numbers of the clauses an item cites."""
    cited = {(c.document, c.quote) for c in item.citations}
    return [n for n, p in enumerate(passages, start=1) if (p.document, p.text) in cited]


def _mentions(text: str, unknown: list[str]) -> list[str]:
    """Which of these scenario words the text uses, in any form."""
    used = {stem(word) for word in words(text)}
    return [w for w in unknown if stem("".join(words(w))) in used]


def _same_matter(question: str, text: str) -> bool:
    """Most of the question's own words are in the text."""
    asked = {stem(w) for w in words(question) if len(w) > 3}
    return len(asked & {stem(w) for w in words(text)}) * 2 > len(asked)


def _without_guesses(fixed: Answer, first: Answer, unknown: list[str]) -> Answer:
    """Turn a rule stretched over something no document mentions into a question.

    Asked once already, the model still says how a rule applies to, say,
    retraining. If another step states that rule as it stands, the stretch adds
    only a guess, and whether the rule reaches that far is the open point.
    """
    steps, questions = [], []
    stated = {
        (c.document, c.quote)
        for step in [*first.plan, *fixed.plan]
        if not _mentions(step.step, unknown)
        for c in step.citations
    }
    for step in fixed.plan:
        new = _mentions(step.step, unknown)
        if new and all((c.document, c.quote) in stated for c in step.citations):
            questions.append(
                OpenQuestion(
                    question=f"Is this how the rule applies? {step.step}",
                    why_unclear=(
                        f"No supplied document mentions {' or '.join(new)}, so whether "
                        "the rule reaches this case is not addressed."
                    ),
                )
            )
        else:
            steps.append(step)
    return fixed.model_copy(
        update={"plan": steps, "open_questions": [*fixed.open_questions, *questions]}
    )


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
