"""The shapes documents take on their way into the index."""

from __future__ import annotations

from dataclasses import dataclass


class IngestError(Exception):
    """A document or its registry entry cannot be read as expected."""


@dataclass(frozen=True)
class Page:
    """One citable page: a physical PDF page or a Word pseudo-page.

    text is the full page text used to verify quotes.
    """

    document: str
    number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A searchable piece of one page. Never spans two pages."""

    chunk_id: str
    document: str
    page: int
    heading: str
    text: str


@dataclass(frozen=True)
class Correction:
    """Text a page shows but its text layer lacks, read by hand from the render.

    The text is inserted on its own line just before `before`, which must occur
    exactly once on that page.
    """

    document: str
    page: int
    before: str
    insert: str
