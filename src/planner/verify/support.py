"""Does an item say only what its quotes say? Plain code, no model.

A quote can be on its page and still not back the sentence above it. Some signs
of that can be read by code: a number the quotes do not have, wording that shares
little with them, or a duty put on the wrong party. They only raise a doubt; the repair step then rewrites
the item from its clauses, and an item still in doubt is left out.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from planner.verify.normalize import stem, words

# Share of an item's content words that must come from its quotes or the scenario.
MIN_SHARED = 0.4
# One thing under several names in the documents.
_ALIASES = (
    (re.compile(r"\bblack[ -]box", re.I), "blackbox"),
    (re.compile(r"\bwhite[ -]box", re.I), "whitebox"),
    (re.compile(r"\balgorithms?\b", re.I), "algo"),
)
# "The broker must ... within T+10 working days".
_OWN_TURNAROUND = re.compile(
    r"\b(broker|member|provider|analyst|client|vendor)s?\b[^.;]*\b(must|shall)\b"
    r"[^.;]*\bT ?\+ ?\d",
    re.I,
)
_AT_EXCHANGE = re.compile(r"\b(?:with|to|from) (?:the|each) exchange", re.I)
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12",
    "monthly": "1", "annual": "1", "yearly": "1",
}  # fmt: skip
_COMMON = frozenset(
    "a an and any are as at be been before by can do does each every for from has "
    "have if in into is it its may must not of on only or other shall should so "
    "such than that the their them then there these they this those to under use "
    "used using was when where which while who will with within without would".split()
)


def doubts(text: str, quotes: Iterable[str], scenario: str) -> list[str]:
    """Why the quotes may not back `text`; empty when nothing stands out."""
    quotes = list(quotes)
    source = [w for quote in [*quotes, scenario] for w in _tokens(quote)]
    found = []
    if _OWN_TURNAROUND.search(text):
        found.append(
            "a turnaround time is how long the exchange takes, not a duty; return it "
            "as a plan step that says so"
        )
    if _AT_EXCHANGE.search(text) and not re.search("exchange", " ".join(quotes), re.I):
        found.append("its quotes do not mention the exchange")
    missing = sorted(_numbers(_tokens(text)) - _numbers(source))
    if missing:
        found.append(f"its quotes do not state {', '.join(missing)}")
    stems = {stem(w) for w in _tokens(text) if w.isalpha() and w not in _COMMON}
    shared = stems & {stem(w) for w in source}
    if stems and len(shared) / len(stems) < MIN_SHARED:
        found.append("its quotes share little of its wording")
    return found


def _tokens(text: str) -> list[str]:
    for pattern, name in _ALIASES:
        text = pattern.sub(name, text.replace("\u2011", "-"))
    return [part for word in words(text) for part in re.findall(r"[a-z]+|\d+", word)]


def _numbers(tokens: Iterable[str]) -> set[str]:
    return {
        _NUMBER_WORDS.get(token, token.lstrip("0") or "0")
        for token in tokens
        if token.isdigit() or token in _NUMBER_WORDS
    }
