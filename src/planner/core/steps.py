"""Build each step's prompt from the prompt files and read the step's reply.

Prompt text lives in prompts/*.md, not in code, so a prompt can be edited and
re-evaluated without touching Python. Each file is the system message, then a
line "=== user ===", then the user message with {{placeholders}}.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from planner.api.schemas import Answer
from planner.core.json_extract import JsonNotFound, extract_json
from planner.docs.retrieve import Passage
from planner.llm.base import StepPrompt

USER_MARKER = "\n=== user ===\n"
# Output caps per step. Reasoning models spend part of the cap thinking, so
# the draft cap leaves room for that plus a full answer. Repair gets the same
# cap: when most of a draft fails its check, the repair rewrites most of it, and
# 1,500 tokens cut off real repairs mid-reply. The limiter reserves prompt + cap
# against the model's tokens per minute, so these also decide whether a call fits.
ANALYZE_MAX_OUTPUT = 400
DRAFT_MAX_OUTPUT = 2500
REPAIR_MAX_OUTPUT = DRAFT_MAX_OUTPUT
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
    search_terms: list[str]
    about_change: bool


class _AnalysisReply(BaseModel):
    search_terms: list[str] = Field(default_factory=list, max_length=8)
    about_change: bool = False


def analyze_prompt(prompts: Prompts, scenario: str) -> StepPrompt:
    return prompts.analyze.render(ANALYZE_MAX_OUTPUT, scenario=as_data(scenario))


def parse_analysis(text: str) -> Analysis:
    reply = _validated(_AnalysisReply, parse_json(text))
    terms = [term.strip() for term in reply.search_terms if term.strip()]
    return Analysis(search_terms=terms, about_change=reply.about_change)


def draft_prompt(
    prompts: Prompts, scenario: str, passages: list[Passage]
) -> StepPrompt:
    return prompts.draft.render(
        DRAFT_MAX_OUTPUT,
        scenario=as_data(scenario),
        passages=render_passages(passages),
    )


def repair_prompt(
    prompts: Prompts,
    scenario: str,
    passages: list[Passage],
    failed: Answer,
    problems: list[str],
) -> StepPrompt:
    """Ask again for the failed items only, so the prompt stays about the size
    of the draft's instead of carrying the whole earlier answer."""
    return prompts.repair.render(
        REPAIR_MAX_OUTPUT,
        scenario=as_data(scenario),
        passages=render_passages(passages),
        items=failed.model_dump_json(indent=1, exclude={"open_questions"}),
        problems="\n".join(f"- {problem}" for problem in problems),
    )


def retry_prompt(
    prompts: Prompts, scenario: str, passages: list[Passage], reason: str
) -> StepPrompt:
    """The draft prompt again, with why the first reply could not be used."""
    prompt = draft_prompt(prompts, scenario, passages)
    note = f"\n\nYour earlier reply could not be used ({reason}). Reply with only the JSON object."
    return StepPrompt(prompt.system, prompt.user + note, prompt.max_output_tokens)


def parse_answer(text: str) -> Answer:
    """The draft or repair reply as an Answer. Keys the schema lacks are dropped,
    so a model adding a stray field does not cost a repair round."""
    return _validated(Answer, _known_keys(parse_json(text)))


def render_passages(passages: list[Passage]) -> str:
    return "\n\n".join(
        f'<passage n="{n}">\n{passage.render()}\n</passage>'
        for n, passage in enumerate(passages, start=1)
    )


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


_CITATION_KEYS = ("document", "page", "quote")
_SECTION_KEYS = {
    "plan": ("step", "why", "citations"),
    "not_allowed": ("what", "alternative", "citations"),
    "open_questions": ("question", "why_unclear"),
}


def _known_keys(data: dict[str, Any]) -> dict[str, Any]:
    trimmed: dict[str, Any] = {}
    for section, keys in _SECTION_KEYS.items():
        items = data.get(section, [])
        if not isinstance(items, list):
            trimmed[section] = items  # let validation report it
            continue
        trimmed[section] = [_pick(item, keys) for item in items]
    return trimmed


def _pick(item: Any, keys: tuple[str, ...]) -> Any:
    if not isinstance(item, dict):
        return item
    picked = {key: item[key] for key in keys if key in item}
    if isinstance(picked.get("citations"), list):
        picked["citations"] = [_pick(c, _CITATION_KEYS) for c in picked["citations"]]
    return picked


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
