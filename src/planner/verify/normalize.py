"""Put page text and quotes into one comparable form.

Models retype quotes: curly quotes become straight, a word broken across a line
("regis-" / "tration") comes back whole, case and spacing drift. Comparing
normalized words absorbs that and nothing more, so a quote still has to say
what the page says.
"""

from __future__ import annotations

import re
import unicodedata

# NFKC already turns ligatures such as "ﬁ" into "fi"; these are the look-alikes
# it leaves alone.
_LOOKALIKES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00ad": None,  # soft hyphen
        "\u200b": None,  # zero-width space
    }
)
_HYPHEN = re.compile(r"(?<=\w)-(?=\w)")
# Stripped from both ends of each word: models drop a full stop or a bracket
# when they quote, and a bullet or dash on its own is not a word.
_EDGE_PUNCTUATION = "\"'.,;:!?()[]{}<>*\u2022-"


def source_words(text: str) -> list[tuple[str, str]]:
    """(original, normalized) for each word of `text`.

    Normalized means NFKC, look-alikes mapped, case folded, punctuation
    stripped from both ends and inner hyphens dropped. A word ending in "-" is joined to the next one, which undoes
    line-break hyphenation; dropping inner hyphens then makes "regis-tration",
    "API-key" and "APIkey" compare equal. The original spelling is kept so a
    match can be returned exactly as the page prints it.
    """
    pairs: list[tuple[str, str]] = []
    for token in text.split():
        normal = unicodedata.normalize("NFKC", token).translate(_LOOKALIKES).casefold()
        if not normal:
            continue
        if pairs and len(pairs[-1][1]) > 1 and pairs[-1][1].endswith("-"):
            original, previous = pairs[-1]
            pairs[-1] = (f"{original}{token}", previous[:-1] + normal)
        else:
            pairs.append((token, normal))
    cleaned = [
        (original, _HYPHEN.sub("", normal.strip(_EDGE_PUNCTUATION)))
        for original, normal in pairs
    ]
    return [(original, normal) for original, normal in cleaned if normal]


def words(text: str) -> list[str]:
    return [normal for _, normal in source_words(text)]


# A near match may fix spelling, never meaning: "would" for "wouldn't" or "10"
# for "100" is a few characters but the opposite rule.
NEGATIONS = frozenset({"not", "no", "never", "nor", "neither", "cannot", "without"})


def meaning(normal_words: list[str]) -> tuple[list[str], list[str]]:
    """The words a near match must not change: negations and numbers, in order."""
    negations = [w for w in normal_words if w in NEGATIONS or w.endswith("n't")]
    numbers = [w for w in normal_words if any(ch.isdigit() for ch in w)]
    return negations, numbers


# Words are compared by their first letters where their form does not matter, so
# "registered", "registration" and "register" count as one word.
STEM = 6


def stem(word: str) -> str:
    return word[:STEM].rstrip("es")
