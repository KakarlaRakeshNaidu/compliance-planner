"""Remember model answers during evaluation and optimization.

A rerun after a quota stop, or a second combination that shares a step, then
costs nothing new. The replay keeps the original tokens, cost and latency, so
reports still show what the call really took. The live service never uses it.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from planner.core.config import ModelEntry
from planner.llm.base import StepPrompt, StepResult


def cache_key(entry: ModelEntry, prompt: StepPrompt) -> str:
    """Hash everything that changes the answer, so editing a prompt misses.

    The output cap is left out: only finished replies are kept, and those do
    not depend on it.
    """
    payload = {
        "api": entry.api,
        "base_url": entry.base_url,
        "model": entry.model,
        "params": entry.params,
        "json_mode": entry.json_mode,
        "system": prompt.system,
        "user": prompt.user,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


class CallCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS calls ("
            " key TEXT PRIMARY KEY, model_id TEXT, provider_model TEXT, text TEXT,"
            " input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,"
            " latency_ms INTEGER, queued_ms INTEGER)"
        )
        self.hits = 0

    def get(self, key: str) -> StepResult | None:
        row = self._db.execute(
            "SELECT model_id, provider_model, text, input_tokens, output_tokens,"
            " cost_usd, latency_ms, queued_ms FROM calls WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        self.hits += 1
        return StepResult(
            model_id=row[0],
            provider_model=row[1],
            text=row[2],
            input_tokens=row[3],
            output_tokens=row[4],
            cost_usd=row[5],
            latency_ms=row[6],
            queued_ms=row[7],
            cached=True,
        )

    def put(self, key: str, result: StepResult) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                result.model_id,
                result.provider_model,
                result.text,
                result.input_tokens,
                result.output_tokens,
                result.cost_usd,
                result.latency_ms,
                result.queued_ms,
            ),
        )
        # Commit each answer: a quota stop or crash must not lose paid-for work.
        self._db.commit()

    def close(self) -> None:
        self._db.close()
