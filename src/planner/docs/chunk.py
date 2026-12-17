"""Split pages into clauses: one rule each, small enough to quote whole.

Circulars are written as numbered clauses, so a clause is the natural unit to
search, to show a model and to cite. A draft cites a clause by its number and
code fills in the clause's own words, so a quote can never be mistyped.

Each clause keeps its lead-in ("For Blackbox Algos, the algo provider shall:")
as its heading, because "Register as a Research Analyst" means little without
it. Page furniture (letterheads, page numbers) is dropped. Quotes are still
checked against the full page.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from planner.docs.model import Chunk, Page

# A longer clause is split at sentence ends, then at semicolons or commas.
MAX_WORDS = 50
MIN_WORDS = 6
LEAD_WORDS = 30
PAGE_NUMBER = re.compile(
    r"^(page\s+)?\d+(\s+of\s+\d+)?$|^Page \d+ of \d+\s*$", re.IGNORECASE
)
# "8.4.8.2.", "3.", "(a)", "b)", "iv.", "H." or a bullet at the start of a line.
MARKER = re.compile(
    r"^(?:(?P<number>\d{1,2}(?:\.\d{1,2})*)[.)]?(?=\s|$)"
    r"|\(?(?P<roman>[ivx]{1,5}|[IVX]{2,5})[.)](?=\s|$)"
    r"|\(?(?P<letter>[A-Za-z])[.)](?=\s|$)"
    # The \\uf0.. characters are the bullets Word exports from its symbol fonts.
    r"|(?P<bullet>[•▪➢✓○o\uf0b7\uf0a7\uf0d8\uf02d])(?=\s|$))\s*"
)
# Not after "i.e.", "eg.", "No." and the like, which end no sentence.
SENTENCE_END = re.compile(
    r"(?<=[.;])(?<!\be\.g\.)(?<!\beg\.)(?<!\bi\.e\.)(?<!\b[Nn]o\.)(?<!\b[Nn]os\.)"
    r"(?<!\b[Rr]ef\.)(?<!\bRs\.)\s+(?=[A-Z“\"‘(])"
)
SOFT_BREAK = re.compile(r"(?<=[,;:])\s+")


@dataclass(frozen=True)
class _Lead:
    depth: int
    page: int
    text: str


@dataclass
class _Clause:
    depth: int
    lead: str
    words: list[str]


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


def make_chunks(pages: list[Page], max_words: int = MAX_WORDS) -> list[Chunk]:
    """The clauses of one document's pages, in order. None spans two pages."""
    furniture = furniture_lines(pages)
    chunks: list[Chunk] = []
    # Open lead-ins, outermost first.
    leads: list[_Lead] = []
    unfinished = ""
    for page in pages:
        count = 0
        # A list runs on to the next page at most; an older lead-in is stale.
        leads = [lead for lead in leads if lead.page >= page.number - 1]
        for clause in _clauses(page, furniture, leads, unfinished):
            for part in _split(clause.words, max_words):
                count += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.document}#p{page.number}c{count}",
                        document=page.document,
                        page=page.number,
                        heading=clause.lead,
                        text=part,
                    )
                )
            unfinished = _unfinished(clause.words)
    return chunks


def _clauses(
    page: Page, furniture: set[str], leads: list[_Lead], unfinished: str
) -> list[_Clause]:
    found: list[_Clause] = []
    # Text before the first marker continues the last clause of the page before.
    current = _Clause(_depth_of_lead(leads) + 1, unfinished or _lead(leads), [])

    def close() -> None:
        if not current.words:
            return
        found.append(current)
        if _opens_list(current.words):
            while leads and leads[-1].depth >= current.depth:
                leads.pop()
            leads.append(
                _Lead(current.depth, page.number, " ".join(current.words[-LEAD_WORDS:]))
            )

    for raw in page.text.splitlines():
        line = raw.strip()
        if not line or line in furniture or PAGE_NUMBER.match(line):
            continue
        marker = MARKER.match(line)
        if marker and _starts_clause(marker, line, current.words):
            close()
            depth = _depth(marker)
            while leads and leads[-1].depth >= depth:
                leads.pop()
            current = _Clause(depth, _lead(leads), [])
            line = line[marker.end() :]
        current.words.extend(line.split())
    close()
    return found


def _starts_clause(marker: re.Match[str], line: str, before: list[str]) -> bool:
    """A number that merely begins a wrapped line ("10 orders per second") is text."""
    rest = line[marker.end() :]
    if marker["bullet"]:
        return marker["bullet"] != "o" or not before or before[-1][-1] in ".:;"
    if marker["number"] and "." not in line[: marker.end()].strip():
        return rest == "" and (not before or before[-1][-1] in '.:;”"')
    return rest == "" or not rest[0].islower() or not before or before[-1][-1] in ".:;"


def _depth(marker: re.Match[str]) -> int:
    if marker["number"]:
        return 10 * (marker["number"].count(".") + 1)
    if marker["letter"]:
        return 5 if marker["letter"].isupper() else 100
    if marker["roman"]:
        return 5 if marker["roman"].isupper() else 110
    return 120


def _depth_of_lead(leads: list[_Lead]) -> int:
    return leads[-1].depth if leads else 0


def _lead(leads: list[_Lead]) -> str:
    return leads[-1].text if leads else ""


def _opens_list(words: list[str]) -> bool:
    return words[-1][-1] in ":–-" or words[-1].lower() == "shall"


def _unfinished(words: list[str]) -> str:
    """The end of a clause the page break cut, so its other half keeps its sense."""
    if words[-1][-1] in '.:;”"':
        return ""
    return " ".join(words[-LEAD_WORDS:])


def _split(words: list[str], max_words: int) -> list[str]:
    """Whole sentences where they fit, then pieces at commas, never over the limit."""
    pieces = SENTENCE_END.split(" ".join(words))
    parts: list[list[str]] = []
    for piece in pieces:
        for chunk in _fit(piece, max_words):
            small = len(chunk) < MIN_WORDS or (parts and len(parts[-1]) < MIN_WORDS)
            if parts and small and len(parts[-1]) + len(chunk) <= max_words:
                parts[-1].extend(chunk)
            else:
                parts.append(list(chunk))
    return [" ".join(part) for part in parts]


def _fit(sentence: str, max_words: int) -> list[list[str]]:
    words = sentence.split()
    if len(words) <= max_words:
        return [words]
    parts: list[list[str]] = [[]]
    for piece in SOFT_BREAK.split(sentence):
        for start in range(0, len(piece.split()), max_words):
            chunk = piece.split()[start : start + max_words]
            if parts[-1] and len(parts[-1]) + len(chunk) > max_words:
                parts.append([])
            parts[-1].extend(chunk)
    return parts
