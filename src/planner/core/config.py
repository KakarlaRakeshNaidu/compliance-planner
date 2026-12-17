"""Model configuration: what the service may call, and which model each step uses.

Everything here comes from config files, so adding or swapping a model never
needs a code change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

#: Pipeline steps that can each have their own model. "judge" is only used by
#: evaluation and the optimizer, never by a served request.
STEPS = ("analyze", "draft", "repair")


class ConfigError(Exception):
    """Configuration that cannot be used, reported with a readable reason."""


class NoUsableModel(ConfigError):
    """Every model in the file is missing its key."""


class Price(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input: float = Field(ge=0)
    output: float = Field(ge=0)


class Limits(BaseModel):
    model_config = ConfigDict(extra="ignore")

    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)
    # Free tiers also cap the day. Absent means the day is not capped.
    requests_per_day: int | None = Field(default=None, gt=0)
    tokens_per_day: int | None = Field(default=None, gt=0)
    # Some providers also cap output tokens per minute and refuse any single
    # call whose max_tokens is above it.
    output_tokens_per_minute: int | None = Field(default=None, gt=0)


class ModelEntry(BaseModel):
    """One model as the assignment describes it, plus optional extras.

    Unknown fields are ignored so a reviewer's own config file still loads.
    """

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    api: Literal["openai", "anthropic"]
    base_url: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)
    model: str = Field(min_length=1)
    price_per_million_tokens: Price
    limits: Limits

    provider: str | None = None
    free_tier: bool | None = None
    json_mode: bool = False
    # The most output to ask this model for in one call. Without it each step's
    # own cap applies, cut to what the limits above and the budget allow.
    max_output_tokens: int | None = Field(default=None, gt=0)
    # Models sharing one key's quota are paced together.
    quota_group: str | None = None
    # Extra request fields sent as-is, e.g. a lower reasoning effort that
    # cuts hidden reasoning tokens. They can never replace the call's own fields.
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def provider_name(self) -> str:
        """Who serves this model, used to prefer a different provider on failure."""
        return self.provider or urlparse(self.base_url).hostname or self.base_url

    @property
    def group(self) -> str:
        return self.quota_group or self.id

    def fits_output(self, tokens: int) -> bool:
        """Whether one call may ask for this many output tokens at all."""
        limit = self.limits.output_tokens_per_minute
        return limit is None or tokens <= limit

    def output_cap(self, asked: int, input_tokens: int) -> int:
        """The most output one call may ask for, given the step's cap and prompt."""
        per_minute = self.limits.tokens_per_minute - input_tokens
        options = [
            asked,
            per_minute,
            self.max_output_tokens,
            self.limits.output_tokens_per_minute,
        ]
        return min(n for n in options if n is not None)

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        price = self.price_per_million_tokens
        return (input_tokens * price.input + output_tokens * price.output) / 1_000_000


class StepRoute(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    fallbacks: list[str] = Field(default_factory=list)


class Selection(BaseModel):
    """config/selected.yaml, written by optimize."""

    model_config = ConfigDict(extra="ignore")

    steps: dict[str, StepRoute] = Field(default_factory=dict)


@dataclass
class Routing:
    """The models this process may call and the route each step takes."""

    usable: list[ModelEntry]
    routes: dict[str, StepRoute]
    warnings: list[str] = field(default_factory=list)

    def entry(self, model_id: str) -> ModelEntry:
        for model in self.usable:
            if model.id == model_id:
                return model
        raise ConfigError(f"model {model_id!r} is not configured or has no key")

    def chain(self, step: str) -> list[ModelEntry]:
        """The models to try for a step, in order."""
        route = self.routes[step]
        return [self.entry(route.model)] + [
            self.entry(name) for name in route.fallbacks
        ]

    def judge_id(self, requested: str | None = None) -> str:
        """The judge: asked for by name, else the dearest model we can call.

        Price stands in for capability, so no model name is written in code.
        """
        if requested is not None:
            self.entry(requested)
            return requested
        dearest = max(self.usable, key=_price_rank)
        return dearest.id


def _price_rank(model: ModelEntry) -> tuple[float, float, str]:
    price = model.price_per_million_tokens
    return (price.output, price.input, model.id)


def load_models(path: Path) -> list[ModelEntry]:
    """Read models.yaml and reject anything the service could not call."""
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"no model config at {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid yaml: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        raise ConfigError(f"{path} must hold a list under 'models'")

    models: list[ModelEntry] = []
    for position, item in enumerate(raw["models"], start=1):
        try:
            models.append(ModelEntry.model_validate(item))
        except ValidationError as exc:
            raise ConfigError(f"model #{position} in {path}: {exc}") from exc

    if not models:
        raise ConfigError(f"{path} lists no models")

    seen = {model.id for model in models}
    if len(seen) != len(models):
        raise ConfigError(f"{path} repeats a model id")
    return models


def load_selection(path: Path) -> Selection | None:
    """Read selected.yaml. Missing is normal before optimize has ever run."""
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError:
        return None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid yaml: {exc}") from exc
    try:
        return Selection.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def order_fallbacks(primary: ModelEntry, others: list[ModelEntry]) -> list[str]:
    """Other providers first: a shared key or outage usually takes one provider."""
    elsewhere = [m.id for m in others if m.provider_name != primary.provider_name]
    alongside = [m.id for m in others if m.provider_name == primary.provider_name]
    return elsewhere + alongside


def load_routes(models_path: Path, selected_path: Path, env: dict[str, str]) -> Routing:
    """Work out which model answers each step, and say so when guessing."""
    models = load_models(models_path)
    warnings: list[str] = []

    usable: list[ModelEntry] = []
    for model in models:
        if env.get(model.api_key_env):
            usable.append(model)
        else:
            warnings.append(
                f"skipping model {model.id!r}: {model.api_key_env} is not set"
            )
    if not usable:
        raise NoUsableModel(
            "no usable model, because none has its key set: "
            f"{', '.join(dict.fromkeys(m.api_key_env for m in models))}"
        )

    known = {model.id for model in usable}
    selection = load_selection(selected_path)
    if selection is None or not selection.steps:
        warnings.append(
            f"no model selection at {selected_path}; using {usable[0].id!r} "
            "for every step. run optimize to choose models"
        )

    default = usable[0]
    default_route = StepRoute(
        model=default.id,
        fallbacks=order_fallbacks(default, [m for m in usable if m is not default]),
    )

    routes: dict[str, StepRoute] = {}
    for step in STEPS:
        chosen = (selection.steps.get(step) if selection else None) or None
        if chosen is None:
            routes[step] = default_route.model_copy()
            continue
        if chosen.model not in known:
            warnings.append(
                f"step {step!r} selects unknown model {chosen.model!r}; "
                f"using {default.id!r}"
            )
            routes[step] = default_route.model_copy()
            continue
        dropped = [name for name in chosen.fallbacks if name not in known]
        for name in dropped:
            warnings.append(f"step {step!r} drops unknown fallback {name!r}")
        routes[step] = StepRoute(
            model=chosen.model,
            fallbacks=[name for name in chosen.fallbacks if name in known],
        )

    return Routing(usable=usable, routes=routes, warnings=warnings)
