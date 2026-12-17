from __future__ import annotations

from pathlib import Path

import docx
import pymupdf
import pytest

from planner.docs.chunk import furniture_lines, make_chunks
from planner.docs.model import Correction, IngestError, Page
from planner.docs.parse_docx import PARAGRAPHS_PER_PAGE, read_docx
from planner.docs.parse_pdf import read_pdf


def make_pdf(
    path: Path,
    pages: list[list[str]],
    *,
    strike: str | None = None,
    underline: str | None = None,
) -> Path:
    """Write a PDF with one line of text per entry, optionally marking one word."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72.0
        for line in lines:
            page.insert_text((72, y), line, fontsize=11)
            for word, offset in ((strike, 0.35), (underline, -0.1)):
                if word and word in line:
                    hit = page.search_for(word)[-1]
                    # A strike runs through the middle of the letters, an
                    # underline sits just below them.
                    mark_y = (
                        hit.y1 - hit.height * offset if offset > 0 else hit.y1 + 0.5
                    )
                    page.draw_line(
                        (hit.x0, mark_y), (hit.x1, mark_y), color=(0.7, 0, 0.2)
                    )
            y += 16
    doc.save(path)
    return path


def test_pdf_pages_are_numbered_from_one(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "a.pdf", [["first page"], ["second page"], []])

    pages = read_pdf(pdf, corrections=[])

    assert [p.number for p in pages] == [1, 2, 3]
    assert all(p.document == "a.pdf" for p in pages)
    assert "second page" in pages[1].text
    # An empty page keeps its number so later citations still line up.
    assert pages[2].text.strip() == ""


def test_struck_through_words_are_dropped_and_underlined_words_kept(
    tmp_path: Path,
) -> None:
    pdf = make_pdf(
        tmp_path / "redline.pdf",
        [["use Socket Layer protocols", "new Firewalls rule"]],
        strike="Socket Layer",
        underline="Firewalls",
    )

    text = read_pdf(pdf, corrections=[])[0].text

    assert "Socket" not in text
    assert "Layer" not in text
    assert "use" in text and "protocols" in text
    assert "Firewalls" in text


def test_corrections_insert_hand_read_text_before_their_anchor(tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "c.pdf", [["orders below the threshold,", "require registration"]]
    )
    fix = Correction(
        document="c.pdf",
        page=1,
        before="require registration",
        insert="by the client would not",
    )

    text = read_pdf(pdf, corrections=[fix])[0].text

    assert "threshold,\nby the client would not\nrequire registration" in text


def test_a_correction_whose_anchor_is_not_unique_stops_ingest(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "c.pdf", [["same line", "same line"]])
    fix = Correction(document="c.pdf", page=1, before="same line", insert="x")

    with pytest.raises(IngestError):
        read_pdf(pdf, corrections=[fix])


def test_a_correction_for_a_missing_page_stops_ingest(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "c.pdf", [["only page"]])
    fix = Correction(document="c.pdf", page=4, before="only page", insert="x")

    with pytest.raises(IngestError):
        read_pdf(pdf, corrections=[fix])


def test_corrections_for_other_documents_are_ignored(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "c.pdf", [["only page"]])
    other = Correction(document="other.pdf", page=1, before="nope", insert="x")

    assert read_pdf(pdf, corrections=[other])[0].text.strip() == "only page"


def test_word_paragraphs_and_table_cells_are_read_in_order(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("intro")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "cell one"
    table.cell(0, 1).text = "cell two"
    document.add_paragraph("")
    document.add_paragraph("closing")
    path = tmp_path / "terms.docx"
    document.save(path)

    pages = read_docx(path)

    assert len(pages) == 1
    assert pages[0].document == "terms.docx"
    assert pages[0].text.split("\n") == ["intro", "cell one", "cell two", "closing"]


def test_word_files_get_a_pseudo_page_every_twenty_paragraphs(tmp_path: Path) -> None:
    document = docx.Document()
    for number in range(1, 46):
        document.add_paragraph(f"paragraph {number}")
    path = tmp_path / "long.docx"
    document.save(path)

    pages = read_docx(path)

    assert PARAGRAPHS_PER_PAGE == 20
    assert [p.number for p in pages] == [1, 2, 3]
    assert pages[1].text.split("\n")[0] == "paragraph 21"
    assert pages[2].text.split("\n")[-1] == "paragraph 45"


def test_lines_repeated_on_most_pages_are_furniture() -> None:
    pages = [
        Page("d.pdf", n, f"Exchange Limited\nbody text {n}\nPage {n} of 4")
        for n in range(1, 5)
    ]

    furniture = furniture_lines(pages)

    assert "Exchange Limited" in furniture
    assert "body text 1" not in furniture


def test_chunks_drop_furniture_and_never_cross_pages() -> None:
    body = " ".join(f"word{i}" for i in range(300))
    pages = [
        Page("d.pdf", 1, f"Exchange Limited\n{body}\n1"),
        Page("d.pdf", 2, "Exchange Limited\nshort second page\n2"),
        Page("d.pdf", 3, "Exchange Limited\n3"),
    ]

    chunks = make_chunks(pages, max_words=50)

    assert {c.page for c in chunks} == {1, 2}
    assert all("Exchange Limited" not in c.text for c in chunks)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    first_page_words = " ".join(c.text for c in chunks if c.page == 1).split()
    assert first_page_words == body.split()


def test_each_clause_is_a_chunk_that_carries_its_lead_in() -> None:
    pages = [
        Page(
            "d.pdf",
            1,
            "8.3 The broker shall ensure that:\n"
            "a) orders below\n10 orders per second are tagged;\n"
            "b) every key belongs to one client.",
        ),
        Page("d.pdf", 2, "c) sessions end daily."),
        Page("d.pdf", 3, "9. General provisions apply."),
    ]

    chunks = {c.text: c for c in make_chunks(pages)}

    # "10 orders per second" starts a line but is not a new item.
    assert "orders below 10 orders per second are tagged;" in chunks
    lead = "The broker shall ensure that:"
    assert chunks["every key belongs to one client."].heading == lead
    # A list runs on to the next page; a new section ends it.
    assert chunks["sessions end daily."].heading == lead
    assert chunks["General provisions apply."].heading == ""


def test_chunk_ids_are_stable() -> None:
    pages = [Page("d.pdf", 1, "one two three"), Page("d.pdf", 2, "four five")]

    first = [c.chunk_id for c in make_chunks(pages, max_words=50)]
    second = [c.chunk_id for c in make_chunks(pages, max_words=50)]

    assert first == second == ["d.pdf#p1c1", "d.pdf#p2c1"]
