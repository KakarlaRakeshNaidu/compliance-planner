"""Build each step's prompt from the prompt files and read the step's reply.

Prompt text lives in prompts/*.md, not in code, so a prompt can be edited and
re-evaluated without touching Python. Each file is the system message, then a
line "=== user ===", then the user message with {{placeholders}}.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from planner.api.schemas import (
    Answer,
    Citation,
    NotAllowed,
    OpenQuestion,
    PlanStep,
)
from planner.core.json_extract import JsonNotFound, extract_json
from planner.docs.retrieve import Passage, Topic
from planner.llm.base import StepPrompt
from planner.verify.citations import MAX_QUOTE_WORDS, MIN_QUOTE_WORDS
from planner.verify.normalize import words

USER_MARKER = "\n=== user ===\n"
# The most output each step may ask for. Generous, because a model that thinks
# spends part of it before the answer starts. The router asks for less where a
# model's own limits or the request's budget need it.
ANALYZE_MAX_OUTPUT = 4000
DRAFT_MAX_OUTPUT = 8000
REPAIR_MAX_OUTPUT = DRAFT_MAX_OUTPUT
MAX_TOPICS = 5
# A lead-in is quoted with a clause that needs it: the clause has no verb of its
# own ("Register as a Research Analyst"), or the lead-in turns it round ("The
# advertisement shall not contain:").
_DUTY = re.compile(r"\b(shall|must|required|following)\b", re.IGNORECASE)
_OWN_VERB = re.compile(r"\b(is|are|shall|must|should|will|may)\b", re.IGNORECASE)
# "(11 and 24)", "(clause 7)" or "Clause 7 says": the prompt's own numbering,
# which no reader has.
_CLAUSE_NUMBERS = re.compile(
    r" \((?:see )?(?:clauses? )?\d{1,2}(?:(?:, and |, | and | & )\d{1,2})*\)"
)
_CLAUSE_NUMBER = re.compile(
    r"\b(the |provided )?clause \d{1,2}\b(?! of)", re.IGNORECASE
)
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


class PromptError(Exception):
    """A prompt file is missing, malformed or does not fit its values."""


class StepOutputError(ValueError):
    """A step's reply could not be used; the message says why."""


@dataclass(frozen=True)
class Template:
    name: str
    system: str
    user: str

    def render(self, max_output_tokens: int, **values: str) -> StepPrompt:
        wanted = set(_PLACEHOLDER.findall(self.user))
        if wanted != set(values):
            raise PromptError(
                f"{self.name}: needs {sorted(wanted)}, got {sorted(values)}"
            )
        user = _PLACEHOLDER.sub(lambda m: values[m.group(1)], self.user)
        return StepPrompt(
            system=self.system, user=user, max_output_tokens=max_output_tokens
        )


@dataclass(frozen=True)
class Prompts:
    analyze: Template
    draft: Template
    repair: Template

    @classmethod
    def load(cls, folder: Path) -> Prompts:
        return cls(
            *(
                load_template(folder / f"{name}.md")
                for name in ("analyze", "draft", "repair")
            )
        )


@dataclass(frozen=True)
class Analysis:
    topics: list[str] = field(default_factory=list)


class _AnalysisReply(BaseModel):
    topics: list[str] = Field(default_factory=list)


class _Step(BaseModel):
    step: str
    rules: list[int] = Field(default_factory=list)


class _Refusal(BaseModel):
    what: str
    alternative: str = ""
    rules: list[int] = Field(default_factory=list)


class _Reply(BaseModel):
    """A draft as the model writes it: rules cited by clause number."""

    plan: list[_Step] = Field(default_factory=list)
    not_allowed: list[_Refusal] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)


def analyze_prompt(
    prompts: Prompts, scenario: str, topics: Sequence[Topic]
) -> StepPrompt:
    prompt = prompts.analyze.render(ANALYZE_MAX_OUTPUT, scenario=as_data(scenario))
    listed = "\n".join(f"- {topic.id}: {topic.about}" for topic in topics)
    return replace(prompt, system=prompt.system.replace("{{topics}}", listed))


def parse_analysis(text: str) -> Analysis:
    reply = _validated(_AnalysisReply, parse_json(text))
    return Analysis(topics=reply.topics[:MAX_TOPICS])


def draft_prompt(
    prompts: Prompts,
    scenario: str,
    passages: list[Passage],
    unknown: Sequence[str] = (),
) -> StepPrompt:
    return prompts.draft.render(
        DRAFT_MAX_OUTPUT,
        scenario=as_data(scenario),
        documents=render_documents(passages),
        clauses=render_clauses(passages),
        unknown=", ".join(unknown) or "none",
    )


def repair_prompt(
    prompts: Prompts,
    scenario: str,
    passages: list[Passage],
    numbers: Sequence[int],
    points: Sequence[str],
) -> StepPrompt:
    """Only the doubtful points and the clauses each is judged against."""
    return prompts.repair.render(
        REPAIR_MAX_OUTPUT,
        scenario=as_data(scenario),
        clauses="\n".join(f"{n}. {passages[n - 1].render()}" for n in sorted(numbers)),
        points="\n".join(f"- {point}" for point in points),
    )


def retry_prompt(prompt: StepPrompt, reason: str) -> StepPrompt:
    """The draft prompt again, with why the first reply could not be used."""
    note = f"\n\nYour earlier reply could not be used ({reason}). Reply with only the JSON object."
    return replace(prompt, user=prompt.user + note)


def parse_answer(text: str, passages: Sequence[Passage]) -> Answer:
    """A draft or repair reply as an Answer, its clause numbers turned into quotes.

    The model never writes a quote: code copies the clause, so a citation is
    always the document's own words. A number that names no clause is dropped.
    """
    plain = _CLAUSE_NUMBERS.sub("", json.dumps(parse_json(text)))
    data = json.loads(_CLAUSE_NUMBER.sub(lambda m: f"{m[1] or 'the '}clause", plain))
    reply = _validated(_Reply, data)

    def cited(numbers: list[int]) -> list[Passage]:
        wanted = dict.fromkeys(n for n in numbers if 1 <= n <= len(passages))
        return [passages[n - 1] for n in wanted]

    return Answer(
        plan=[
            PlanStep(step=s.step, why=reason(rules), citations=citations(rules))
            for s in reply.plan
            for rules in [cited(s.rules)]
        ],
        not_allowed=[
            NotAllowed(
                what=r.what, alternative=r.alternative, citations=citations(rules)
            )
            for r in reply.not_allowed
            for rules in [cited(r.rules)]
        ],
        open_questions=[
            *_contradictions(
                rule
                for item in [*reply.plan, *reply.not_allowed]
                for rule in cited(item.rules)
            ),
            *reply.open_questions,
        ],
    )


def _contradictions(rules: Iterable[Passage]) -> list[OpenQuestion]:
    """A question for each known contradiction between documents the answer rests on.

    Written by code, from the registry, so it never depends on the model
    noticing that two clauses disagree.
    """
    return [
        OpenQuestion(
            question="Two rules in force disagree on a point this answer depends on. Which one applies?",
            why_unclear=note,
        )
        for note in dict.fromkeys(rule.disputed for rule in rules if rule.disputed)
    ]


def reason(rules: Sequence[Passage]) -> str:
    """Which document requires it, whether it is in force, and what it replaced."""
    parts = []
    for rule in {(r.document, r.page): r for r in rules}.values():
        text = f"Stated in {rule.label}: {rule.document}, page {rule.page}."
        if rule.replaced is not None:
            text += (
                f" This is the newer rule; it replaces the wording in "
                f"{rule.replaced.document}, page {rule.replaced.page}."
            )
        parts.append(text)
    return " ".join(parts)


def citations(rules: Sequence[Passage]) -> list[Citation]:
    """Each clause, then the older document in force that says the same, if any."""
    found = []
    for rule in rules:
        if _needs_lead_in(rule):
            found.append((rule.document, rule.page, rule.heading))
        found.append((rule.document, rule.page, rule.text))
        if rule.origin is not None:
            found.append((rule.origin.document, rule.origin.page, rule.origin.text))
    return [
        Citation(document=document, page=page, quote=quote)
        for document, page, quote in dict.fromkeys(found)
    ]


def _needs_lead_in(rule: Passage) -> bool:
    lead = words(rule.heading)
    return (
        MIN_QUOTE_WORDS <= len(lead) <= MAX_QUOTE_WORDS
        and _DUTY.search(rule.heading) is not None
        and (_OWN_VERB.search(rule.text) is None or "not" in lead)
    )


def render_documents(passages: Sequence[Passage]) -> str:
    labels = {p.document: p.label for p in passages}
    return "\n".join(f"{doc.split('_')[0]}: {labels[doc]}" for doc in sorted(labels))


def render_clauses(passages: Sequence[Passage]) -> str:
    """Numbered clauses under the register topic each came from."""
    lines = []
    heading = None
    for number, passage in enumerate(passages, start=1):
        topic = passage.topic.replace("_", " ") or "other clauses found by search"
        if topic != heading:
            lines.append(f"## {topic}")
            heading = topic
        lines.append(f"{number}. {passage.render()}")
    return "\n".join(lines)


def as_data(scenario: str) -> str:
    """Keep the scenario inside its tags even if it contains a closing tag."""
    return re.sub(r"</\s*scenario\s*>", "</ scenario>", scenario, flags=re.IGNORECASE)


def parse_json(text: str) -> dict[str, Any]:
    try:
        return extract_json(text)
    except JsonNotFound as error:
        raise StepOutputError(str(error)) from error


def _validated[M: BaseModel](model: type[M], data: dict[str, Any]) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "reply"
        raise StepOutputError(
            f"reply does not fit the schema ({error.error_count()} errors; "
            f"first at {where}: {first['msg']})"
        ) from error


def load_template(path: Path) -> Template:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise PromptError(f"cannot read prompt {path}: {error}") from error
    if text.count(USER_MARKER) != 1:
        raise PromptError(
            f"{path}: expected one line '=== user ===' between the two messages"
        )
    system, user = text.split(USER_MARKER)
    return Template(path.stem, system.strip(), user.strip())
