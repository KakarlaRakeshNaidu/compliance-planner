from __future__ import annotations

from pathlib import Path

import pytest

from planner.core.config import (
    STEPS,
    ConfigError,
    load_models,
    load_routes,
)
from planner.core.settings import Settings

BRIEF_ONLY = """
models:
  - id: small-fast
    api: openai
    base_url: https://host-a.example/v1
    api_key_env: KEY_A
    model: vendor-small
    price_per_million_tokens: {input: 0.15, output: 0.60}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
  - id: big-slow
    api: anthropic
    base_url: https://host-b.example
    api_key_env: KEY_B
    model: vendor-big
    price_per_million_tokens: {input: 3.0, output: 15.0}
    limits: {requests_per_minute: 10, tokens_per_minute: 20000}
"""

EXTRA_FIELDS = """
models:
  - id: cheap
    api: openai
    base_url: https://host-a.example/v1
    api_key_env: KEY_A
    model: vendor-small
    provider: host-a
    free_tier: true
    json_mode: true
    quota_group: team-key
    unknown_future_field: ignored
    price_per_million_tokens: {input: 0.17, output: 0.36}
    limits:
      requests_per_minute: 30
      tokens_per_minute: 8000
      requests_per_day: 1000
      tokens_per_day: 200000
  - id: dear
    api: openai
    base_url: https://host-a.example/v1
    api_key_env: KEY_A
    model: vendor-big
    quota_group: team-key
    price_per_million_tokens: {input: 0.80, output: 4.00}
    limits: {requests_per_minute: 30, tokens_per_minute: 8000}
"""


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_brief_only_fields_are_enough(tmp_path: Path) -> None:
    models = load_models(write(tmp_path, "models.yaml", BRIEF_ONLY))

    assert [m.id for m in models] == ["small-fast", "big-slow"]
    small = models[0]
    assert small.api == "openai"
    assert small.limits.requests_per_day is None
    assert small.quota_group is None
    # No provider field, so the base_url host identifies the provider.
    assert small.provider_name == "host-a.example"
    assert models[1].provider_name == "host-b.example"


def test_optional_fields_are_read(tmp_path: Path) -> None:
    models = load_models(write(tmp_path, "models.yaml", EXTRA_FIELDS))

    cheap = models[0]
    assert cheap.provider_name == "host-a"
    assert cheap.json_mode is True
    assert cheap.quota_group == "team-key"
    assert cheap.limits.requests_per_day == 1000
    assert cheap.limits.tokens_per_day == 200000


def test_price_is_notional_cost_per_call(tmp_path: Path) -> None:
    models = load_models(write(tmp_path, "models.yaml", EXTRA_FIELDS))

    assert models[0].cost_usd(1_000_000, 0) == pytest.approx(0.17)
    assert models[0].cost_usd(0, 500_000) == pytest.approx(0.18)


@pytest.mark.parametrize(
    "text",
    [
        "models: []",
        "models:\n  - id: a\n    api: openai\n",
        BRIEF_ONLY.replace("api: openai", "api: grpc"),
        BRIEF_ONLY.replace("id: big-slow", "id: small-fast"),
    ],
)
def test_unusable_model_file_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_models(write(tmp_path, "models.yaml", text))


def test_model_without_its_key_is_skipped(tmp_path: Path) -> None:
    models_path = write(tmp_path, "models.yaml", BRIEF_ONLY)

    routes = load_routes(models_path, tmp_path / "missing.yaml", {"KEY_B": "x"})

    assert [m.id for m in routes.usable] == ["big-slow"]
    assert routes.routes["draft"].model == "big-slow"
    assert any("KEY_A" in w for w in routes.warnings)


def test_no_usable_model_is_rejected(tmp_path: Path) -> None:
    models_path = write(tmp_path, "models.yaml", BRIEF_ONLY)

    with pytest.raises(ConfigError):
        load_routes(models_path, tmp_path / "missing.yaml", {})


def test_missing_selection_falls_back_to_the_first_model(tmp_path: Path) -> None:
    models_path = write(tmp_path, "models.yaml", BRIEF_ONLY)
    env = {"KEY_A": "x", "KEY_B": "y"}

    routes = load_routes(models_path, tmp_path / "missing.yaml", env)

    assert sorted(routes.routes) == sorted(STEPS)
    for step in STEPS:
        assert routes.routes[step].model == "small-fast"
        # Another provider is tried first when the chosen model fails.
        assert routes.routes[step].fallbacks == ["big-slow"]
    assert any("optimize" in w for w in routes.warnings)


def test_stale_selection_falls_back_and_warns(tmp_path: Path) -> None:
    models_path = write(tmp_path, "models.yaml", BRIEF_ONLY)
    selected_path = write(
        tmp_path,
        "selected.yaml",
        """
steps:
  analyze: {model: gone-from-config, fallbacks: [big-slow]}
  draft: {model: big-slow, fallbacks: [also-gone, small-fast]}
""",
    )
    env = {"KEY_A": "x", "KEY_B": "y"}

    routes = load_routes(models_path, selected_path, env)

    assert routes.routes["analyze"].model == "small-fast"
    assert routes.routes["draft"].model == "big-slow"
    assert routes.routes["draft"].fallbacks == ["small-fast"]
    assert routes.routes["repair"].model == "small-fast"
    assert any("gone-from-config" in w for w in routes.warnings)
    assert any("also-gone" in w for w in routes.warnings)


def test_selected_empty_fallbacks_stay_empty(tmp_path: Path) -> None:
    models_path = write(tmp_path, "models.yaml", BRIEF_ONLY)
    selected_path = write(
        tmp_path,
        "selected.yaml",
        "steps:\n  draft: {model: small-fast, fallbacks: []}\n",
    )

    routes = load_routes(models_path, selected_path, {"KEY_A": "x", "KEY_B": "y"})

    assert routes.routes["draft"].fallbacks == []


THREE_MODELS = """
models:
{entries}
"""


def entry(model_id: str, provider: str) -> str:
    return f"""  - id: {model_id}
    api: openai
    base_url: https://example.test/v1
    api_key_env: KEY
    model: vendor-{model_id}
    provider: {provider}
    price_per_million_tokens: {{input: 1, output: 1}}
    limits: {{requests_per_minute: 10, tokens_per_minute: 1000}}
"""


def test_default_fallbacks_prefer_another_provider(tmp_path: Path) -> None:
    entries = entry("a1", "one") + entry("a2", "one") + entry("b1", "two")
    models_path = write(tmp_path, "models.yaml", THREE_MODELS.format(entries=entries))

    routes = load_routes(models_path, tmp_path / "missing.yaml", {"KEY": "x"})

    # a1's provider is "one", so the "two" model comes before a1's sibling.
    assert routes.routes["draft"].model == "a1"
    assert routes.routes["draft"].fallbacks == ["b1", "a2"]


def test_judge_defaults_to_the_most_expensive_usable_model(tmp_path: Path) -> None:
    models_path = write(tmp_path, "models.yaml", BRIEF_ONLY)

    routes = load_routes(
        models_path, tmp_path / "missing.yaml", {"KEY_A": "x", "KEY_B": "y"}
    )

    assert routes.judge_id() == "big-slow"
    assert routes.judge_id("small-fast") == "small-fast"
    with pytest.raises(ConfigError):
        routes.judge_id("not-configured")


def test_shipped_config_loads_cheapest_first() -> None:
    models = load_models(Path("config/models.yaml"))

    assert len(models) >= 2
    prices = [m.price_per_million_tokens.output for m in models]
    assert prices == sorted(prices), "list models cheapest first: it is the default"
    assert all(m.limits.tokens_per_day for m in models), "free tiers cap the day"


def test_settings_read_from_the_environment() -> None:
    settings = Settings.from_env(
        {
            "PER_REQUEST_MAX_USD": "0.02",
            "TOTAL_BUDGET_USD": "1.5",
            "REQUEST_TIMEOUT_S": "30",
            "CALL_TIMEOUT_S": "12",
            "LOG_LEVEL": "debug",
            "DRAFT_CONTEXT_TOKENS": "1200",
            "MODELS_PATH": "custom/models.yaml",
            "HOST": "0.0.0.0",
            "PORT": "9000",
        }
    )

    assert settings.per_request_max_usd == pytest.approx(0.02)
    assert settings.total_budget_usd == pytest.approx(1.5)
    assert settings.request_timeout_s == pytest.approx(30)
    assert settings.call_timeout_s == pytest.approx(12)
    assert settings.log_level == "DEBUG"
    assert settings.draft_context_tokens == 1200
    assert settings.models_path == Path("custom/models.yaml")
    assert settings.selected_path == Path("config/selected.yaml")
    assert (settings.host, settings.port) == ("0.0.0.0", 9000)


def test_settings_reject_unusable_values() -> None:
    with pytest.raises(ConfigError):
        Settings.from_env({"TOTAL_BUDGET_USD": "-1"})
    with pytest.raises(ConfigError):
        Settings.from_env({"PER_REQUEST_MAX_USD": "cheap"})
    for port in ("0", "70000", "http"):
        with pytest.raises(ConfigError):
            Settings.from_env({"PORT": port})


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, 0.05), (0.01, 0.01), (0.5, 0.05)],
)
def test_request_cap_never_exceeds_the_environment_cap(
    requested: float | None, expected: float
) -> None:
    settings = Settings.from_env({"PER_REQUEST_MAX_USD": "0.05"})

    assert settings.request_cap_usd(requested) == pytest.approx(expected)
