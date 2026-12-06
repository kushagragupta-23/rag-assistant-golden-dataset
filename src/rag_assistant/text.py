"""Text normalisation, tokenisation, stemming and chunking."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
CODE_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")
"""Identifiers such as ``ERR-QD-408`` or ``FIN-Q4-ACC-99``."""


def clean_messy_text(raw: str) -> str:
    """Normalize OCR/PDF extraction noise (broken hyphenation, repeated spaces)."""
    no_hyphen_break = re.sub(r"-\s*\n\s*", "", raw)
    collapsed = re.sub(r"\s+", " ", no_hyphen_break)
    return collapsed.strip()


STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i in is it my of on or
    our should that the their this to was we what when where which who why will with you your""".split()
)
_SUFFIXES = (
    "ational",
    "ization",
    "ations",
    "ation",
    "ments",
    "ment",
    "ings",
    "ing",
    "ies",
    "ers",
    "als",
    "ed",
    "er",
    "al",
    "es",
    "ly",
    "s",
    "e",
)


def stem(word: str) -> str:
    """Light suffix-stripping stemmer: ``approval``/``approve`` -> ``approv``,
    ``cancelled``/``canceled`` -> ``cancel``. Words with digits are left untouched."""
    if len(word) <= 4 or not word.isalpha():
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]  # embedd -> embed
    elif len(word) > 4 and word.endswith("ll"):
        word = word[:-1]  # cancell -> cancel
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords and stem, while keeping identifiers such as ``ERR-QD-408``
    whole (plus their parts) so exact-code lookups still match."""
    tokens: list[str] = []
    for tok in TOKEN_RE.findall(text):
        low = tok.lower()
        if low in STOPWORDS:
            continue
        if "-" in low:
            tokens.append(low)
            tokens.extend(stem(part) for part in low.split("-") if part and part not in STOPWORDS)
        else:
            tokens.append(stem(low))
    return tokens


def chunk_text(text: str, chunk_size: int = 240, overlap: int = 40, max_chars: int | None = None) -> list[str]:
    """Split messy cleaned text into overlapping chunks preserving word boundaries."""
    if max_chars is not None:
        chunk_size = max_chars
    cleaned = clean_messy_text(text)
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []
    words = cleaned.split()
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        if cur and cur_len + len(w) + 1 > chunk_size:
            chunks.append(" ".join(cur))
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(cur):
                if tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            cur = tail
            cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1)
        cur.append(w)
        cur_len += len(w) + (1 if len(cur) > 1 else 0)
    if cur:
        chunks.append(" ".join(cur))
    return chunks
