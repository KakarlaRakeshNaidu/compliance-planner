"""Build the passage index from data/raw. Run as `ingest`; safe to run on every start.

The index is rebuilt only when something it was made from changes: a source
file, the registry, the parsing code or the embedding model. Each of those goes
into a fingerprint stored in the index.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import find_dotenv, load_dotenv

from planner.core import logs
from planner.core.settings import Settings
from planner.docs import chunk, index, model, parse_docx, parse_pdf, registry
from planner.docs.embed import Embedder, load_embedder
from planner.docs.index import read_meta, stored_vectors, write_index
from planner.docs.model import Chunk, IngestError, Page
from planner.docs.registry import Registry, load_registry

log = logging.getLogger(__name__)

SOURCE_SUFFIXES = (".pdf", ".docx")
# Hashing the code that turns files into pages and chunks means a parser change
# rebuilds the index without anyone remembering to bump a version number.
INDEX_CODE = (chunk, index, model, parse_docx, parse_pdf, registry)

EmbedderLoader = Callable[[str], Embedder | None]


@dataclass(frozen=True)
class BuildResult:
    rebuilt: bool
    pages: int
    chunks: int
    embed_model: str


def source_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.is_dir():
        raise IngestError(f"no documents folder at {raw_dir}")
    return sorted(
        path
        for path in raw_dir.iterdir()
        if path.suffix.lower() in SOURCE_SUFFIXES and not path.name.startswith(".")
    )


def fingerprint(
    files: list[Path], registry_path: Path, embed_model: str, topics_path: Path | None
) -> str:
    digest = hashlib.sha256()
    for module in INDEX_CODE:
        digest.update(Path(module.__file__ or "").read_bytes())
    digest.update(registry_path.read_bytes())
    if topics_path is not None:
        digest.update(topics_path.read_bytes())
    for path in files:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(embed_model.encode())
    return digest.hexdigest()


def build_index(
    raw_dir: Path,
    registry_path: Path,
    index_path: Path,
    embed_model: str,
    open_embedder: EmbedderLoader,
    force: bool = False,
    topics_path: Path | None = None,
) -> BuildResult:
    """Rebuild the index if its inputs changed. embed_model "" means keywords only."""
    files = source_files(raw_dir)
    meta = read_meta(index_path)
    wanted = fingerprint(files, registry_path, embed_model, topics_path)
    if not force and meta.get("fingerprint") == wanted:
        log.info("index is up to date: %s", index_path)
        return BuildResult(
            False, int(meta["pages"]), int(meta["chunks"]), meta["embed_model"]
        )

    reg = load_registry(registry_path, topics_path)
    reg.check_files([path.name for path in files])
    pages_by_doc = {path.name: _read(path, reg) for path in files}
    reg.check_evidence(pages_by_doc)
    pages = [page for doc_pages in pages_by_doc.values() for page in doc_pages]
    chunks = [
        c for doc_pages in pages_by_doc.values() for c in chunk.make_chunks(doc_pages)
    ]

    embedder = open_embedder(embed_model) if embed_model else None
    used_model = embedder.name if embedder else ""
    vectors = None
    if embedder is not None:
        log.info("embedding %d chunks with %s", len(chunks), used_model)
        vectors = _embed(embedder, [_embed_text(c) for c in chunks], index_path)
    # Without the model the stored fingerprint differs from the wanted one, so
    # the next start tries the embeddings again.
    write_index(
        index_path,
        fingerprint=fingerprint(files, registry_path, used_model, topics_path),
        registry=reg,
        pages=pages,
        chunks=chunks,
        vectors=vectors,
        embed_model=used_model,
    )
    log.info(
        "index built: %d pages, %d chunks -> %s", len(pages), len(chunks), index_path
    )
    return BuildResult(True, len(pages), len(chunks), used_model)


def _read(path: Path, reg: Registry) -> list[Page]:
    if path.suffix.lower() == ".docx":
        return parse_docx.read_docx(path)
    return parse_pdf.read_pdf(path, reg.corrections_for(path.name))


def _embed(embedder: Embedder, texts: list[str], index_path: Path) -> np.ndarray:
    """Vectors for `texts`, reusing the old index's for text that did not change.

    Embedding is the slow part of a build, and an edit to the registry or the
    topics changes no text at all.
    """
    known = stored_vectors(index_path, embedder.name)
    # Similar lengths together: a batch is padded to its longest text.
    missing = sorted({t for t in texts if t not in known}, key=len)
    if missing:
        fresh = embedder.embed_passages(missing)
        known.update(zip(missing, fresh, strict=True))
    return np.stack([known[text] for text in texts])


def _embed_text(item: Chunk) -> str:
    return f"{item.heading}\n{item.text}" if item.heading else item.text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ingest", description="Build the passage index."
    )
    parser.add_argument(
        "--force", action="store_true", help="rebuild even if up to date"
    )
    parser.add_argument(
        "--no-embeddings", action="store_true", help="keyword search only"
    )
    args = parser.parse_args(argv)

    load_dotenv(find_dotenv(usecwd=True))
    settings = Settings.from_env(dict(os.environ))
    logs.configure(settings.log_level)
    try:
        result = build_index(
            settings.raw_path,
            settings.documents_path,
            settings.index_path,
            "" if args.no_embeddings else settings.embed_model,
            lambda name: load_embedder(name, settings.embed_cache_path),
            force=args.force,
            topics_path=settings.topics_path,
        )
    except IngestError as error:
        log.error("ingest failed: %s", error)
        return 1
    print(
        f"{'built' if result.rebuilt else 'up to date'}: {result.pages} pages, "
        f"{result.chunks} chunks, embeddings: {result.embed_model or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
