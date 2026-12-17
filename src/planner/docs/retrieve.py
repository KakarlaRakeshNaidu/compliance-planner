"""Find the clauses a plan is drafted from.

Two sources, in this order:

1. The obligation register (config/topics.yaml): the analyze step names the
   topics a scenario touches, and each topic brings the clauses that decide it.
2. Search, for whatever the register does not hold: keyword (BM25) and meaning
   (local embeddings) rankings merged by reciprocal rank fusion.

Whatever the source, a clause from a replaced document, or one a later document
rewrote, gives way to the clause in force. Circulars also repeat each other word
for word; a repeated clause is shown once, from the newest document that says it.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from planner.docs.embed import Embedder
from planner.docs.index import connect, read_meta
from planner.llm.router import CHARS_PER_TOKEN
from planner.verify.normalize import meaning, stem, words

log = logging.getLogger(__name__)

# 60 is the constant from the original fusion paper; it keeps one ranking's
# top hit from outweighing a passage that both rankings place fairly high.
RRF_K = 60
CANDIDATES = 60
# Share of a clause's three-word phrases that must reappear for two clauses to
# count as the same text.
DUPLICATE_SHARE = 0.8
# The register may take this share of the context; search gets at least the rest.
REGISTER_SHARE = 0.8
# Topics used when no model picked any, best search score first.
GUESSED_TOPICS = 4
# A clause answers a lookup when both rankings place it about this high.
LOOKUP_RANK = 6
# Content words a clause shares with a contradiction beside it to be part of it.
SAME_POINT = 4
# How much of a clause's lead-in is shown with it.
LEAD_CHARS = 110
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have if in is it its may "
    "must not of on or our shall should so such that the their them then there "
    "these they this to under was we were what when where which who will with "
    "would you your".split()
)


class IndexMissing(Exception):
    """No index has been built yet; run `ingest`."""


@dataclass(frozen=True)
class Topic:
    id: str
    about: str


@dataclass(frozen=True)
class Source:
    """One clause of one document, quoted word for word."""

    document: str
    page: int
    text: str


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    document: str
    page: int
    # The clause's lead-in, e.g. "For Blackbox Algos, the algo provider shall".
    heading: str
    text: str
    # The document's title, date and standing, for the prompt and the answer.
    label: str
    # A known contradiction on this point: this clause or its near neighbour
    # disagrees with another document.
    disputed: str = ""
    # The register topic it came from, or "" for a search hit.
    topic: str = ""
    # Marked in the register as a rule no plan on its topic may leave out.
    main: bool = False
    # An older document in force that says the same, e.g. the SEBI circular an
    # NSE circular repeats.
    origin: Source | None = None
    # The earlier wording this clause replaced, if any.
    replaced: Source | None = None

    def render(self) -> str:
        """The clause as the model sees it, after its number."""
        lead = f"({self.heading[-LEAD_CHARS:].strip()}) " if self.heading else ""
        text = f"[{self.document.split('_')[0]} p{self.page}] {lead}{self.text}"
        if self.replaced is not None:
            text += (
                f" <REPLACES {self.replaced.document.split('_')[0]} "
                f'p{self.replaced.page}: "{self.replaced.text[:160]}">'
            )
        return text

    def tokens(self) -> int:
        return math.ceil(len(self.render()) / CHARS_PER_TOKEN) + 2


@dataclass(frozen=True)
class _Chunk:
    chunk_id: str
    document: str
    page: int
    heading: str
    text: str


def fuse(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) to every id it holds."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: -pair[1]))


def match_query(text: str) -> str:
    """An FTS5 query from free text: content words, quoted, joined by OR.

    Quoting every word means the user's text can never be read as FTS syntax.
    """
    found = dict.fromkeys(
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) > 1 and word not in STOPWORDS
    )
    return " OR ".join(f'"{word}"' for word in found)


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
            self._vocabulary = _vocabulary(
                text for (text,) in db.execute("SELECT text FROM pages")
            )
            self._dates = {
                file: dated or ""
                for file, dated in db.execute("SELECT file, dated FROM documents")
            }
            self._disputed = _neighbours(
                list(self._chunks.values()),
                dict(db.execute("SELECT chunk_id, note FROM conflicts")),
            )
            superseded = dict(
                db.execute("SELECT target, source FROM links WHERE kind = 'supersedes'")
            )
            rewritten = dict(
                db.execute("SELECT chunk_id, by_chunk_id FROM replacements")
            )
            self.topics = [
                Topic(*row)
                for row in db.execute("SELECT id, about FROM topics ORDER BY position")
            ]
            self._rules: dict[str, list[str]] = {}
            self._main: dict[str, set[str]] = {}
            for topic, chunk_id, main in db.execute(
                "SELECT topic, chunk_id, main FROM topic_rules ORDER BY position"
            ):
                self._rules.setdefault(topic, []).append(chunk_id)
                if main:
                    self._main.setdefault(topic, set()).add(chunk_id)
            self._ids, self._matrix = _vectors(db, meta, embedder)
        self._embedder = embedder if self._matrix is not None else None
        if self._embedder is None:
            log.warning("passage search is keyword only")
        twins = _Twins(self._chunks, self._dates)
        # Old clause -> the clause in force, or None when nothing replaced it.
        self._newer: dict[str, str | None] = {
            chunk.chunk_id: twins.newer(chunk, within=superseded[chunk.document])
            for chunk in self._chunks.values()
            if chunk.document in superseded
        } | dict(rewritten)
        # Repeated clause -> the newest document's copy, and back to the oldest.
        self._repeats = {
            chunk.chunk_id: newer
            for chunk in self._chunks.values()
            if chunk.document not in superseded
            and chunk.chunk_id not in self._newer
            and (newer := twins.newer(chunk, same_meaning=True)) is not None
            and self._chunks[newer].document not in superseded
        }
        self._origins: dict[str, str] = {}
        for old, new in self._repeats.items():
            best = self._origins.get(new)
            if best is None or self._date(old) < self._date(best):
                self._origins[new] = old
        self._replaced = {new: old for old, new in rewritten.items()}

    @property
    def keyword_only(self) -> bool:
        return self._embedder is None

    def search(
        self,
        queries: Sequence[str],
        *,
        max_tokens: int,
        topics: Sequence[str] = (),
    ) -> list[Passage]:
        """Clauses for a scenario within `max_tokens`: register first, then search.

        With no topics given (the analyze step failed), the topics whose clauses
        score best in the search are used.
        """
        scores = self._scores(queries)
        chosen: dict[str, Passage] = {}
        used = 0

        def take(chunk_id: str, topic: str, limit: float) -> None:
            nonlocal used
            if chunk_id in chosen:
                return
            passage = self._passage(chunk_id, topic, main=chunk_id in main)
            cost = passage.tokens()
            if used + cost <= limit:
                chosen[chunk_id] = passage
                used += cost

        # Register order, not the model's: the same topics give the same prompt.
        picked = [t for t in self._rules if t in topics] or self._guess_topics(scores)
        main = {self._in_force(c) for t in picked for c in self._main.get(t, ())}
        for topic, chunk_id in self._register(picked):
            take(chunk_id, topic, max_tokens * REGISTER_SHARE)
        for chunk_id in scores:
            take(chunk_id, "", max_tokens)
        return list(chosen.values())

    def unknown_words(self, scenario: str) -> list[str]:
        """Words of the scenario that appear in no document, in any form.

        What the documents never mention they cannot settle, so these are where
        a real open question starts.
        """
        found = []
        for written in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", scenario):
            word = written.lower()
            # "glide-path" is known if a document has "glide path" or "glidepath".
            parts = [stem(part) for part in word.split("-")]
            forms = {" ".join(parts), stem(word.replace("-", ""))}
            # In "NSE-empanelled" a name only says whose; the parts decide.
            named = any(p.isupper() and len(p) > 1 for p in written.split("-"))
            if named and set(parts) <= self._vocabulary:
                continue
            if len(word) > 3 and not forms & self._vocabulary:
                found.append(word)
        return list(dict.fromkeys(found))

    def lookup(self, text: str, limit: int = 3) -> list[Passage]:
        """Clauses that both rankings place near the top for one sentence.

        Used to test a claim that the documents say nothing about something, so
        a weak match is left out.
        """
        found = self._scores([text])
        bar = (1 if self._embedder is None else 2) / (RRF_K + LOOKUP_RANK)
        strong = [chunk_id for chunk_id, score in found.items() if score >= bar]
        return [self._passage(chunk_id, "") for chunk_id in strong[:limit]]

    def _register(self, topics: Sequence[str]) -> Iterable[tuple[str, str]]:
        """Each topic's clauses in turn, so a tight budget still gives every
        topic its first rules."""
        rules = {
            t: list(dict.fromkeys(self._in_force(c) for c in self._rules[t]))
            for t in dict.fromkeys(topics)
        }
        for place in range(max((len(r) for r in rules.values()), default=0)):
            for topic, ids in rules.items():
                if place < len(ids) and (chunk_id := ids[place]) is not None:
                    yield topic, chunk_id

    def _guess_topics(self, scores: dict[str, float]) -> list[str]:
        strength = {
            topic: sum(scores.get(self._in_force(c) or "", 0.0) for c in rules)
            / math.sqrt(len(rules))
            for topic, rules in self._rules.items()
        }
        best = sorted(strength, key=lambda t: -strength[t])[:GUESSED_TOPICS]
        return [topic for topic in best if strength[topic] > 0]

    def _in_force(self, chunk_id: str) -> str | None:
        """The clause to show instead: its replacement, then its newest copy."""
        current: str | None = chunk_id
        if chunk_id in self._newer:
            current = self._newer[chunk_id]
        return None if current is None else self._repeats.get(current, current)

    def _scores(self, queries: Sequence[str]) -> dict[str, float]:
        rankings: list[list[str]] = []
        for query in queries:
            rankings.append(self._resolve(self._keyword_ranking(query)))
            if self._embedder is not None and query.strip():
                rankings.append(self._resolve(self._vector_ranking(query)))
        return fuse(rankings)

    def _resolve(self, ranked: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for chunk_id in ranked:
            current = self._in_force(chunk_id)
            if current is not None:
                seen.setdefault(current)
        return list(seen)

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

    def _passage(self, chunk_id: str, topic: str, main: bool = False) -> Passage:
        chunk = self._chunks[chunk_id]
        return Passage(
            chunk_id,
            chunk.document,
            chunk.page,
            chunk.heading,
            chunk.text,
            self._labels[chunk.document],
            self._disputed.get(chunk_id, ""),
            topic,
            main,
            self._source(self._origins.get(chunk_id)),
            self._source(self._replaced.get(chunk_id)),
        )

    def _source(self, chunk_id: str | None) -> Source | None:
        if chunk_id is None:
            return None
        chunk = self._chunks[chunk_id]
        return Source(chunk.document, chunk.page, chunk.text)

    def _date(self, chunk_id: str) -> str:
        return self._dates[self._chunks[chunk_id].document] or "9999"


class _Twins:
    """Finds the newest clause that says the same as an older one."""

    def __init__(self, chunks: dict[str, _Chunk], dates: dict[str, str]) -> None:
        self._chunks = chunks
        self._dates = dates
        self._phrases = {c.chunk_id: _phrases(c.text) for c in chunks.values()}
        self._holders: dict[tuple[str, ...], list[str]] = {}
        for chunk_id, phrases in self._phrases.items():
            for phrase in phrases:
                self._holders.setdefault(phrase, []).append(chunk_id)

    def newer(
        self, chunk: _Chunk, *, within: str | None = None, same_meaning: bool = False
    ) -> str | None:
        """The best copy in a later document, or in the document `within`.

        same_meaning also requires the same negations and numbers: circulars
        that differ only by "would" and "wouldn't" contradict each other.
        """
        phrases = self._phrases[chunk.chunk_id]
        shared: Counter[str] = Counter()
        for phrase in phrases:
            holders = self._holders[phrase]
            if len(holders) > 200:  # boilerplate says nothing about sameness
                continue
            shared.update(
                h for h in holders if self._is_later(chunk.document, h, within)
            )
        fits = [
            other
            for other, count in shared.items()
            if count / len(phrases) >= DUPLICATE_SHARE
            and (not same_meaning or _agree(chunk.text, self._chunks[other].text))
        ]
        if not fits:
            return None
        return max(
            fits,
            key=lambda o: (self._dates[self._chunks[o].document], shared[o]),
        )

    def _is_later(self, document: str, other: str, within: str | None) -> bool:
        other_document = self._chunks[other].document
        if within is not None:
            return other_document == within
        return bool(self._dates[document]) and (
            self._dates[other_document] > self._dates[document]
        )


def _neighbours(chunks: list[_Chunk], notes: dict[str, str]) -> dict[str, str]:
    """Each contradiction's note, also for the clauses beside it on the same point."""
    found: dict[str, str] = {}
    for place, chunk in enumerate(chunks):
        if chunk.chunk_id in notes:
            for other in chunks[max(place - 2, 0) : place + 3]:
                same_page = (other.document, other.page) == (chunk.document, chunk.page)
                shared = _content(other.text) & _content(notes[chunk.chunk_id])
                if other is chunk or (same_page and len(shared) >= SAME_POINT):
                    found[other.chunk_id] = notes[chunk.chunk_id]
    return found


def _content(text: str) -> set[str]:
    return {stem(w) for w in words(text) if w.isalpha() and len(w) > 3}


def _vocabulary(texts: Iterable[str]) -> set[str]:
    """Every word and pair of neighbouring words in the documents, as stems."""
    known: set[str] = set()
    for text in texts:
        stems = [stem(w) for w in re.findall(r"[a-z]+", " ".join(words(text)))]
        known.update(stems)
        known.update(f"{a} {b}" for a, b in itertools.pairwise(stems))
    return known


def _agree(old: str, new: str) -> bool:
    old_negations, old_numbers = meaning(words(old))
    new_negations, new_numbers = meaning(words(new))
    return set(old_negations) == set(new_negations) and set(old_numbers) <= set(
        new_numbers
    )


def _phrases(text: str) -> set[tuple[str, ...]]:
    found = re.findall(r"\w+", text.lower())
    return {tuple(found[i : i + 3]) for i in range(max(1, len(found) - 2))}


def _document_labels(db: sqlite3.Connection) -> dict[str, str]:
    """'Retail algo FAQ (NSE, 2025-11-03), in force', naming what it changed."""
    links = db.execute("SELECT DISTINCT source, kind, target FROM links").fetchall()
    labels = {}
    for file, issuer, title, dated, status in db.execute(
        "SELECT file, issuer, title, dated, status FROM documents"
    ):
        state = "superseded" if status == "superseded" else "in force"
        for passive, kind in (
            ("superseded by", "supersedes"),
            ("amended by", "amends"),
        ):
            by = [source for source, k, target in links if target == file and k == kind]
            if by:
                state += f", {passive} {' and '.join(by)}"
        for active, kind in (("replaces", "supersedes"), ("amends", "amends")):
            of = [target for source, k, target in links if source == file and k == kind]
            if of:
                state += f", {active} {' and '.join(of)}"
        labels[file] = f"{title} ({issuer}, {dated or 'undated'}), {state}"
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
