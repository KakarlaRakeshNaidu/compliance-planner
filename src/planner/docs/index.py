"""The passage index: one SQLite file with pages, chunks, keyword search and vectors.

It is written to a temporary file next to the target and then renamed over it,
so a reader never sees a half-built index and a failed build leaves the old one.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from planner.docs.model import Chunk, Page
from planner.docs.registry import Registry

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents (
    file TEXT PRIMARY KEY, issuer TEXT NOT NULL, title TEXT NOT NULL,
    dated TEXT, effective TEXT, status TEXT NOT NULL, note TEXT NOT NULL
);
CREATE TABLE links (
    source TEXT NOT NULL, kind TEXT NOT NULL, target TEXT NOT NULL,
    page INTEGER NOT NULL, quote TEXT NOT NULL
);
CREATE TABLE conflicts (document TEXT NOT NULL, page INTEGER NOT NULL, note TEXT NOT NULL);
CREATE TABLE pages (
    document TEXT NOT NULL, number INTEGER NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (document, number)
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, document TEXT NOT NULL,
    page INTEGER NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    heading, text, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
"""


def read_meta(path: Path) -> dict[str, str]:
    """The index's meta table, or {} when there is no readable index."""
    if not path.exists():
        return {}
    try:
        with contextlib.closing(connect(path)) as db:
            return dict(db.execute("SELECT key, value FROM meta").fetchall())
    except sqlite3.Error:
        return {}


def connect(path: Path) -> sqlite3.Connection:
    """Read-only connection; the service never writes to the index."""
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)


def write_index(
    path: Path,
    *,
    fingerprint: str,
    registry: Registry,
    pages: list[Page],
    chunks: list[Chunk],
    vectors: np.ndarray | None,
    embed_model: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        with contextlib.closing(sqlite3.connect(tmp)) as db:
            db.executescript(SCHEMA)
            _fill(db, registry, pages, chunks, vectors)
            meta = {
                "fingerprint": fingerprint,
                "embed_model": embed_model if vectors is not None else "",
                "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "pages": str(len(pages)),
                "chunks": str(len(chunks)),
            }
            db.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
            db.commit()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _fill(
    db: sqlite3.Connection,
    registry: Registry,
    pages: list[Page],
    chunks: list[Chunk],
    vectors: np.ndarray | None,
) -> None:
    for doc in registry.documents.values():
        db.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                doc.file,
                doc.issuer,
                doc.title,
                doc.dated.isoformat() if doc.dated else None,
                doc.effective.isoformat() if doc.effective else None,
                doc.status,
                doc.note,
            ),
        )
        db.executemany(
            "INSERT INTO links VALUES (?, ?, ?, ?, ?)",
            [(doc.file, c.kind, c.target, c.page, c.quote) for c in doc.changes],
        )
    db.executemany(
        "INSERT INTO conflicts VALUES (?, ?, ?)",
        [(c.document, c.page, c.note) for c in registry.conflicts],
    )
    db.executemany(
        "INSERT INTO pages VALUES (?, ?, ?)",
        [(p.document, p.number, p.text) for p in pages],
    )
    db.executemany(
        "INSERT INTO chunks (chunk_id, document, page, heading, text, embedding)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                c.chunk_id,
                c.document,
                c.page,
                c.heading,
                c.text,
                None if vectors is None else vectors[i].astype(np.float32).tobytes(),
            )
            for i, c in enumerate(chunks)
        ],
    )
    db.execute(
        "INSERT INTO chunks_fts (rowid, heading, text) SELECT id, heading, text FROM chunks"
    )
