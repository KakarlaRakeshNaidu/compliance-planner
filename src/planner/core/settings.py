"""Runtime settings, all from environment variables (see .env.example)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from planner.core.config import ConfigError

LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True)
class Settings:
    # Room for three calls at full length on a $3 / $15 model; a typical answer
    # on the configured models costs well under a cent.
    per_request_max_usd: float = 0.50
    total_budget_usd: float = 5.0
    request_timeout_s: float = 180.0
    # The longest one provider call may take. A step with fallbacks gives each
    # model less than this, so the next one still has time to answer.
    call_timeout_s: float = 90.0
    log_level: str = "INFO"
    # Local runs listen on this machine only; the container sets HOST=0.0.0.0.
    host: str = "127.0.0.1"
    port: int = 8000
    draft_context_tokens: int = 4000
    models_path: Path = Path("config/models.yaml")
    selected_path: Path = Path("config/selected.yaml")
    prompts_path: Path = Path("prompts")
    raw_path: Path = Path("data/raw")
    documents_path: Path = Path("config/documents.yaml")
    topics_path: Path = Path("config/topics.yaml")
    index_path: Path = Path("data/index/corpus.sqlite")
    state_path: Path = Path("data/state/spend.json")
    cache_path: Path = Path(".cache/calls.sqlite")
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_cache_path: Path = Path(".cache/embed")

    @classmethod
    def from_env(cls, env: dict[str, str]) -> Settings:
        level = env.get("LOG_LEVEL", cls.log_level).upper()
        if level not in LOG_LEVELS:
            raise ConfigError(f"LOG_LEVEL must be one of {sorted(LOG_LEVELS)}")
        return cls(
            per_request_max_usd=_positive_float(
                env, "PER_REQUEST_MAX_USD", cls.per_request_max_usd
            ),
            total_budget_usd=_positive_float(
                env, "TOTAL_BUDGET_USD", cls.total_budget_usd
            ),
            request_timeout_s=_positive_float(
                env, "REQUEST_TIMEOUT_S", cls.request_timeout_s
            ),
            call_timeout_s=_positive_float(env, "CALL_TIMEOUT_S", cls.call_timeout_s),
            log_level=level,
            host=env.get("HOST") or cls.host,
            port=_port(env, "PORT", cls.port),
            draft_context_tokens=int(
                _positive_float(env, "DRAFT_CONTEXT_TOKENS", cls.draft_context_tokens)
            ),
            models_path=_path(env, "MODELS_PATH", cls.models_path),
            selected_path=_path(env, "SELECTED_PATH", cls.selected_path),
            prompts_path=_path(env, "PROMPTS_PATH", cls.prompts_path),
            raw_path=_path(env, "RAW_PATH", cls.raw_path),
            documents_path=_path(env, "DOCUMENTS_PATH", cls.documents_path),
            topics_path=_path(env, "TOPICS_PATH", cls.topics_path),
            index_path=_path(env, "INDEX_PATH", cls.index_path),
            state_path=_path(env, "STATE_PATH", cls.state_path),
            cache_path=_path(env, "CACHE_PATH", cls.cache_path),
            embed_model=env.get("EMBED_MODEL") or cls.embed_model,
            embed_cache_path=_path(env, "EMBED_CACHE_PATH", cls.embed_cache_path),
        )

    def request_cap_usd(self, requested: float | None) -> float:
        """A request may ask for less than the environment cap, never for more."""
        if requested is None:
            return self.per_request_max_usd
        return min(requested, self.per_request_max_usd)


def _positive_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be greater than zero, got {value}")
    return value


def _path(env: dict[str, str], name: str, default: Path) -> Path:
    raw = env.get(name)
    return Path(raw) if raw else default


def _port(env: dict[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        raise ConfigError(f"{name} must be a port number, got {raw!r}")
    return int(raw)
