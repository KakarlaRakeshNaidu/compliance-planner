"""Split pages into small searchable chunks.

Chunks drop page furniture (letterheads, page numbers) so it does not crowd
out real matches in search. Quotes are still checked against the full page.
"""

from __future__ import annotations

import re
from collections import Counter

from planner.docs.model import Chunk, Page

DEFAULT_MAX_WORDS = 180
PAGE_NUMBER = re.compile(r"^(page\s+)?\d+(\s+of\s+\d+)?$", re.IGNORECASE)
# "8.3 Retail Algos", "B. Registration", "IV Definitions": a numbered title without a full stop.
HEADING = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z]\.|[IVX]+\.?)\s+[A-Z][^.]{2,80}$")


def furniture_lines(pages: list[Page]) -> set[str]:
    """Lines printed on at least half of a document's pages (three or more)."""
    if len(pages) < 3:
        return set()
    seen = Counter(
        line
        for page in pages
        for line in {line.strip() for line in page.text.splitlines() if line.strip()}
    )
    return {line for line, count in seen.items() if count >= max(3, len(pages) / 2)}


def make_chunks(pages: list[Page], max_words: int = DEFAULT_MAX_WORDS) -> list[Chunk]:
    """Chunks for one document's pages, in order."""
    furniture = furniture_lines(pages)
    heading = ""
    chunks: list[Chunk] = []
    for page in pages:
        words: list[str] = []
        chunk_heading = heading
        count = 0

        def flush() -> None:
            nonlocal words, count
            if words:
                count += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.document}#p{page.number}c{count}",
                        document=page.document,
                        page=page.number,
                        heading=chunk_heading,
                        text=" ".join(words),
                    )
                )
                words = []

        for raw in page.text.splitlines():
            line = raw.strip()
            if not line or line in furniture or PAGE_NUMBER.match(line):
                continue
            if HEADING.match(line):
                heading = line
                if not words:
                    chunk_heading = heading
            for word in line.split():
                if len(words) >= max_words:
                    flush()
                    chunk_heading = heading
                words.append(word)
        flush()
    return chunks
