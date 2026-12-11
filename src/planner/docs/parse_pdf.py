"""Read a PDF into numbered pages, without struck-through (deleted) text.

Page numbers are physical: the first page in the file is 1, whatever number is
printed on it. Citations and evaluation labels use the same numbering.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from planner.docs.model import Correction, IngestError, Page

# A strike line crosses the middle of the letters; an underline sits below them.
STRIKE_BAND = (0.35, 0.75)
# Anything thicker than this is a box or a shaded cell, not a line of ink.
MAX_MARK_THICKNESS = 2.5


def read_pdf(path: Path, corrections: list[Correction]) -> list[Page]:
    with pymupdf.open(path) as pdf:
        pages = [
            Page(path.name, number, _page_text(page))
            for number, page in enumerate(pdf, start=1)
        ]
    return apply_corrections(pages, corrections)


def _page_text(page: pymupdf.Page) -> str:
    """The page's text, line by line, leaving out characters that are struck out."""
    marks = _horizontal_marks(page)
    lines: list[str] = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            chars = [
                char["c"]
                for span in line["spans"]
                for char in span["chars"]
                if not _struck(pymupdf.Rect(char["bbox"]), marks)
            ]
            text = "".join(chars).rstrip()
            if text.strip():
                lines.append(text)
    return "\n".join(lines)


def _horizontal_marks(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Thin horizontal lines and bars drawn on the page."""
    marks: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                start, end = item[1], item[2]
                if abs(start.y - end.y) < 1.0 and abs(end.x - start.x) > 2:
                    y = (start.y + end.y) / 2
                    marks.append(
                        pymupdf.Rect(min(start.x, end.x), y, max(start.x, end.x), y)
                    )
            elif item[0] == "re":
                rect = item[1]
                if rect.height < MAX_MARK_THICKNESS and rect.width > 2:
                    marks.append(rect)
    return marks


def _struck(char: pymupdf.Rect, marks: list[pymupdf.Rect]) -> bool:
    if not marks or char.height <= 0:
        return False
    centre_x = (char.x0 + char.x1) / 2
    top = char.y0 + char.height * STRIKE_BAND[0]
    bottom = char.y0 + char.height * STRIKE_BAND[1]
    for mark in marks:
        mark_y = (mark.y0 + mark.y1) / 2
        if mark.x0 <= centre_x <= mark.x1 and top <= mark_y <= bottom:
            return True
    return False


def apply_corrections(pages: list[Page], corrections: list[Correction]) -> list[Page]:
    """Insert hand-read lines that the text layer lacks.

    Fails loudly when an anchor no longer matches exactly once, so a changed
    document cannot silently skip a correction.
    """
    if not pages:
        return pages
    document = pages[0].document
    fixed = list(pages)
    for fix in corrections:
        if fix.document != document:
            continue
        if not 1 <= fix.page <= len(fixed):
            raise IngestError(f"correction for {document} p{fix.page}: no such page")
        page = fixed[fix.page - 1]
        count = page.text.count(fix.before)
        if count != 1:
            raise IngestError(
                f"correction for {document} p{fix.page}: anchor {fix.before!r} "
                f"found {count} times, expected once"
            )
        text = page.text.replace(fix.before, f"{fix.insert}\n{fix.before}")
        fixed[fix.page - 1] = Page(page.document, page.number, text)
    return fixed
