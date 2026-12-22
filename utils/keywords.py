"""Find the Muslim/Islam search terms in transcript text.

The term list is config/muslim_filters.txt, kept in the form it is used in on Critical
Mention: quoted terms joined by OR,

    "Islam" OR "Islamic" OR "Muslim" OR ... OR "Prophet Muhammad" OR ...

so the same file can be pasted into a Critical Mention search and read here. Only the
quoted terms are read; the ORs, spacing and anything outside quotes are ignored. Set
DIARIZATION_KEYWORDS_FILE in .env to use a different list.

Matching is whole-word and case-insensitive. Straight and curly apostrophes count as the
same character ("Qur'an" matches "Qur’an"), a space in a term matches any whitespace, and
at any position the longest term wins, so "Shia's" counts once as "Shia's", not also as
"Shia". This finds what is SAID; a reference that names no term (a crime attributed to a
religion without naming it) is not found here.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

from config.paths import REPO_ROOT

DEFAULT_TERMS_FILE = os.path.join(REPO_ROOT, "config", "muslim_filters.txt")

_QUOTED = re.compile(r'["“”]([^"“”]+)["“”]')
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def terms_file() -> str:
    path = os.getenv("DIARIZATION_KEYWORDS_FILE") or DEFAULT_TERMS_FILE
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(REPO_ROOT, path))


def parse_terms(text: str) -> List[str]:
    """The quoted terms of a Critical Mention OR-query, in order, without duplicates."""
    seen, terms = set(), []
    for raw in _QUOTED.findall(text):
        term = " ".join(raw.translate(_APOSTROPHES).split())
        if term and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms


class KeywordMatcher:
    """Counts term occurrences in text. Build once, reuse for every turn."""

    def __init__(self, terms: Iterable[str], source: str = "", sha256: str = ""):
        self.terms = list(terms)
        self.source = source
        self.sha256 = sha256
        self._canonical = {t.lower(): t for t in self.terms}
        if not self.terms:
            self._pattern = None
            return
        parts = []
        for term in sorted(self.terms, key=len, reverse=True):     # longest wins
            piece = re.escape(term).replace("'", "['’‘ʼ]").replace(r"\ ", r"\s+")
            parts.append(piece)
        self._pattern = re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)

    def count(self, text: Optional[str]) -> Counter:
        """{term as written in the list: occurrences} for one text."""
        hits: Counter = Counter()
        if not text or self._pattern is None:
            return hits
        for m in self._pattern.finditer(text):
            found = " ".join(m.group(0).translate(_APOSTROPHES).split()).lower()
            hits[self._canonical.get(found, m.group(0))] += 1
        return hits

    @staticmethod
    def describe(hits: Counter) -> str:
        """'Muslim (3), Mosque' -- most frequent first, count shown when above one."""
        return ", ".join(f"{t} ({n})" if n > 1 else t
                         for t, n in sorted(hits.items(), key=lambda x: (-x[1], x[0].lower())))


def load_matcher(path: Optional[str] = None) -> Optional[KeywordMatcher]:
    """The matcher for the configured term file, or None if the file does not exist."""
    path = path or terms_file()
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return KeywordMatcher(parse_terms(text), source=path,
                          sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())


def summarise(per_turn: Iterable[Counter]) -> Dict[str, object]:
    """Window-level totals from its turns' counts."""
    total: Counter = Counter()
    turns_with_hits = 0
    for hits in per_turn:
        if hits:
            turns_with_hits += 1
            total.update(hits)
    return {"hits": sum(total.values()), "turns": turns_with_hits,
            "terms": KeywordMatcher.describe(total)}
