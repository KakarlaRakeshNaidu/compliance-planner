"""Find the passages a plan is drafted from.

Two rankings, keyword (BM25) and meaning (local embeddings), are merged by
reciprocal rank fusion. Passages from a replaced document then give way to the
same text in the document that replaced it, unless the question is about what
changed. Every passage carries a label with its document, page, date and
status, and the list is cut to fit the draft's context budget.
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from planner.docs.embed import Embedder
from planner.docs.index import connect, read_meta
from planner.llm.router import CHARS_PER_TOKEN

log = logging.getLogger(__name__)

# 60 is the constant from the original fusion paper; it keeps one ranking's
# top hit from outweighing a passage that both rankings place fairly high.
RRF_K = 60
CANDIDATES = 40
# Share of an old chunk's three-word phrases that must reappear in two
# neighbouring chunks of the replacing document for the two to count as the
# same text. Page breaks differ between editions, hence two neighbours.
DUPLICATE_SHARE = 0.8
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have if in is it its may "
    "must not of on or our shall should so such that the their them then there "
    "these they this to under was we were what when where which who will with "
    "would you your".split()
)


class IndexMissing(Exception):
    """No index has been built yet; run `ingest`."""


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    document: str
    page: int
    heading: str
    text: str
    label: str
    conflict: str = ""

    def render(self) -> str:
        """The passage as the model sees it: label line, then the text."""
        heading = f"{self.heading}\n" if self.heading else ""
        return f"[{self.label}]\n{heading}{self.text}"

    def tokens(self) -> int:
        return math.ceil(len(self.render()) / CHARS_PER_TOKEN)


@dataclass(frozen=True)
class _Chunk:
    chunk_id: str
    document: str
    page: int
    heading: str
    text: str


def fuse(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to every id it holds."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


def match_query(text: str) -> str:
    """An FTS5 query from free text: content words, quoted, joined by OR.

    Quoting every word means the user's text can never be read as FTS syntax.
    """
    words = dict.fromkeys(
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) > 1 and word not in STOPWORDS
    )
    return " OR ".join(f'"{word}"' for word in words)


class Retriever:
    def __init__(self, index_path: Path, embedder: Embedder | None) -> None:
        meta = read_meta(index_path)
        if not meta:
            raise IndexMissing(f"no index at {index_path}; run ingest")
        self._path = index_path
        with contextlib.closing(connect(index_path)) as db:
            self._chunks = {
                row[0]: _Chunk(*row)
                for row in db.execute(
                    "SELECT chunk_id, document, page, heading, text FROM chunks ORDER BY id"
                )
            }
            self._labels = _document_labels(db)
            self._conflicts = {
                (doc, page): note
                for doc, page, note in db.execute(
                    "SELECT document, page, note FROM conflicts"
                )
            }
            replaced_by = dict(
                db.execute("SELECT target, source FROM links WHERE kind = 'supersedes'")
            )
            self._ids, self._matrix = _vectors(db, meta, embedder)
        self._embedder = embedder if self._matrix is not None else None
        if self._embedder is None:
            log.warning("passage search is keyword only")
        self._replacement = self._find_replacements(replaced_by)

    @property
    def keyword_only(self) -> bool:
        return self._embedder is None

    def search(
        self, queries: Sequence[str], *, max_tokens: int, history: bool = False
    ) -> list[Passage]:
        """Best passages for `queries` within `max_tokens`.

        Each query is ranked both ways and every ranking goes into one fusion,
        so the scenario's own words and the analyze step's search terms
        (written in the documents' language) can each pull in passages.

        history=True keeps replaced text next to its replacement, for questions
        about what changed; otherwise replaced text is swapped for the current
        version or dropped when the current version no longer says it.
        """
        rankings: list[list[str]] = []
        for query in queries:
            rankings.append(self._keyword_ranking(query))
            if self._embedder is not None and query.strip():
                rankings.append(self._vector_ranking(query))
        chosen: list[Passage] = []
        used = 0
        for chunk_id in self._resolve(fuse(rankings), history):
            passage = self._passage(self._chunks[chunk_id])
            cost = passage.tokens()
            if used + cost <= max_tokens:
                chosen.append(passage)
                used += cost
        return chosen

    def _keyword_ranking(self, query: str) -> list[str]:
        expression = match_query(query)
        if not expression:
            return []
        with contextlib.closing(connect(self._path)) as db:
            rows = db.execute(
                "SELECT c.chunk_id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid"
                " WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (expression, CANDIDATES),
            ).fetchall()
        return [row[0] for row in rows]

    def _vector_ranking(self, query: str) -> list[str]:
        assert self._embedder is not None and self._matrix is not None
        scores = self._matrix @ self._embedder.embed_query(query)
        top = np.argsort(-scores)[:CANDIDATES]
        return [self._ids[i] for i in top]

    def _resolve(self, ranked: list[str], history: bool) -> list[str]:
        seen: dict[str, None] = {}
        for chunk_id in ranked:
            if chunk_id not in self._replacement:
                seen.setdefault(chunk_id)
                continue
            newer = self._replacement[chunk_id]
            if history:
                seen.setdefault(chunk_id)
            if newer is not None:
                seen.setdefault(newer)
        return list(seen)

    def _passage(self, chunk: _Chunk) -> Passage:
        conflict = self._conflicts.get((chunk.document, chunk.page), "")
        label = f"{chunk.document} p{chunk.page} | {self._labels[chunk.document]}"
        if conflict:
            label += f" | conflict: {conflict}"
        return Passage(
            chunk.chunk_id,
            chunk.document,
            chunk.page,
            chunk.heading,
            chunk.text,
            label,
            conflict,
        )

    def _find_replacements(self, replaced_by: dict[str, str]) -> dict[str, str | None]:
        """Each chunk of a replaced document -> the same text in its replacement, or None."""
        by_document: dict[str, list[_Chunk]] = {}
        for chunk in self._chunks.values():
            by_document.setdefault(chunk.document, []).append(chunk)
        found: dict[str, str | None] = {}
        for old_doc, new_doc in replaced_by.items():
            newer = by_document.get(new_doc, [])
            newer_phrases = [_phrases(chunk.text) for chunk in newer]
            for chunk in by_document.get(old_doc, []):
                found[chunk.chunk_id] = _same_text(
                    _phrases(chunk.text), newer, newer_phrases
                )
        return found


def _same_text(
    phrases: set[tuple[str, ...]],
    newer: list[_Chunk],
    newer_phrases: list[set[tuple[str, ...]]],
) -> str | None:
    """The newer chunk holding most of `phrases`, if two neighbours hold enough of them."""
    if not phrases or not newer:
        return None
    pairs = [
        newer_phrases[i] | (newer_phrases[i + 1] if i + 1 < len(newer) else set())
        for i in range(len(newer))
    ]
    if max(len(phrases & pair) for pair in pairs) / len(phrases) < DUPLICATE_SHARE:
        return None
    best = max(range(len(newer)), key=lambda i: len(phrases & newer_phrases[i]))
    return newer[best].chunk_id


def _phrases(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + 3]) for i in range(max(1, len(words) - 2))}


def _document_labels(db: sqlite3.Connection) -> dict[str, str]:
    """'dated 2026-04-30 | in force', '... | superseded by 11_...pdf', and so on."""
    changed_by: dict[tuple[str, str], list[str]] = {}
    for source, kind, target in db.execute("SELECT source, kind, target FROM links"):
        changed_by.setdefault((target, kind), []).append(source)
    labels = {}
    for file, dated, status in db.execute("SELECT file, dated, status FROM documents"):
        if status == "superseded":
            state = "superseded by " + ", ".join(changed_by[(file, "supersedes")])
        elif status == "partly_amended":
            state = "in force, partly amended by " + ", ".join(
                changed_by[(file, "amends")]
            )
        else:
            state = "in force"
        labels[file] = f"{'dated ' + dated if dated else 'undated'} | {state}"
    return labels


def _vectors(
    db: sqlite3.Connection, meta: dict[str, str], embedder: Embedder | None
) -> tuple[list[str], np.ndarray | None]:
    """Chunk ids and their vectors, or no vectors when they cannot be compared."""
    if embedder is None or not meta.get("embed_model"):
        return [], None
    if meta["embed_model"] != embedder.name:
        log.warning(
            "index embedded with %s, not %s", meta["embed_model"], embedder.name
        )
        return [], None
    rows = db.execute("SELECT chunk_id, embedding FROM chunks ORDER BY id").fetchall()
    if any(blob is None for _, blob in rows):
        return [], None
    ids = [chunk_id for chunk_id, _ in rows]
    matrix = np.stack([np.frombuffer(blob, dtype=np.float32) for _, blob in rows])
    return ids, matrix
