"""Read a Word file into pseudo-pages.

Word files have no fixed pages: page breaks depend on fonts and the printer.
So every 20 non-empty paragraphs (table cells included, in document order)
make one pseudo-page. Anyone can recount them without Word.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from planner.docs.model import Page

PARAGRAPHS_PER_PAGE = 20


def read_docx(path: Path) -> list[Page]:
    paragraphs = [text for text in _paragraph_texts(docx.Document(str(path))) if text]
    pages: list[Page] = []
    for start in range(0, len(paragraphs), PARAGRAPHS_PER_PAGE):
        block = paragraphs[start : start + PARAGRAPHS_PER_PAGE]
        pages.append(Page(path.name, len(pages) + 1, "\n".join(block)))
    return pages


def _paragraph_texts(document: docx.document.Document) -> Iterator[str]:
    """Paragraph texts in reading order, stepping into table cells."""
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            yield item.text.strip()
        elif isinstance(item, Table):
            yield from _table_texts(item)


def _table_texts(table: Table) -> Iterator[str]:
    for row in table.rows:
        seen: set[int] = set()
        for cell in row.cells:
            # Merged cells repeat across the row; read each one once.
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            for paragraph in cell.paragraphs:
                yield paragraph.text.strip()
            for inner in cell.tables:
                yield from _table_texts(inner)
