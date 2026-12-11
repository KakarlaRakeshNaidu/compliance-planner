"""Local text embeddings for passage search. Runs on the CPU; no API calls."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """One unit-length float32 row per text."""
        ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    def __init__(self, name: str, cache_dir: Path) -> None:
        # Imported here so code that never embeds does not load the runtime.
        from fastembed import TextEmbedding

        self.name = name
        self._model = TextEmbedding(name, cache_dir=str(cache_dir))

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        rows = list(self._model.passage_embed(list(texts), batch_size=64))
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), -1)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model.query_embed([text]))), dtype=np.float32)


def load_embedder(name: str, cache_dir: Path) -> Embedder | None:
    """The embedding model, or None when it cannot be loaded.

    Search then runs on keywords alone; that is worse but still answers.
    """
    try:
        return FastEmbedder(name, cache_dir)
    except Exception as error:
        # Any failure (no download, bad cache, missing runtime) means keyword-only search.
        log.warning(
            "embedding model %s unavailable, keyword search only: %s", name, error
        )
        return None
