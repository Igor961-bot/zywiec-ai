"""Narzędzia tekstowe: normalizacja, tokenizacja (stemming prefiksowy dla polskiego),
wektory rzadkie, wskaźnik gęstości informacji, hashe i slugi. Same funkcje czyste — łatwe do testowania."""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import zlib
from collections import Counter

# ---------------------------------------------------------------------------
# normalizacja
# ---------------------------------------------------------------------------
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
_SPACES = dict.fromkeys(map(ord, "       　"), " ")
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿\x02\x03\x00"), None)
_SOFT_HYPHEN = "­"


def normalize_text(text: str) -> str:
    """Czyści artefakty typograficzne PDF-ów: spacje twarde, ligatury, miękkie łączniki,
    znaki sterujące, łamanie wyrazów na końcu wiersza."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    for k, v in _LIGATURES.items():
        s = s.replace(k, v)
    s = s.translate(_ZERO_WIDTH).translate(_SPACES)
    s = s.replace(_SOFT_HYPHEN + "\n", "").replace(_SOFT_HYPHEN, "")
    # dzielenie wyrazu myślnikiem na końcu wiersza: "ubezpie-\nczenia" -> "ubezpieczenia"
    s = re.sub(r"(?<=[a-ząćęłńóśźż])-\s*\n\s*(?=[a-ząćęłńóśźż])", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def one_line(text: str, limit: int = 0) -> str:
    s = re.sub(r"\s+", " ", text or "").strip()
    return s[:limit].rstrip() + "…" if limit and len(s) > limit else s


# ---------------------------------------------------------------------------
# tokenizacja i wektory rzadkie
# ---------------------------------------------------------------------------
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset("""
a aby ale albo am bardzo bez był była było były być bym by by się co czy czyli dla do gdy gdzie go i ich im
jak jako jednak jego jej jest są jeśli już każdy kiedy która które którego których który ma mają może można
mi mnie mogą na nad nam nas nasz naszej nie nawet niż o od oraz po pod ponieważ przed przez przy raz sa sam
się są ta tak także tam te tego tej ten to tu tych tylko tym u w we wiele wszystkich z za że ze który
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall((text or "").lower())]


def stem(token: str) -> str:
    """Prosty stemmer prefiksowy: w polszczyźnie skracanie do 6 znaków dobrze skleja odmiany
    ("rehabilitacyjnych"/"rehabilitacja" -> "rehabi"). Docelowo: lematyzacja (Morfeusz2/spaCy)."""
    return token if token.isdigit() or len(token) <= 5 else token[:6]


def stems(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def _hash_token(tok: str) -> int:
    return zlib.crc32(tok.encode("utf-8")) & 0x7FFFFFFF


def sparse_vector(text: str, query: bool = False) -> tuple[list[int], list[float]]:
    """Wektor rzadki w stylu BM25 (bez normalizacji długości; IDF dokłada Qdrant przez modyfikator IDF).
    Dokument: nasycona częstość tf*(k1+1)/(tf+k1). Zapytanie: waga 1 dla każdego unikalnego rdzenia."""
    counts = Counter(stems(text))
    k1 = 1.2
    acc: dict[int, float] = {}
    for tok, tf in counts.items():
        w = 1.0 if query else tf * (k1 + 1) / (tf + k1)
        idx = _hash_token(tok)
        acc[idx] = max(acc.get(idx, 0.0), w)
    items = sorted(acc.items())
    return [i for i, _ in items], [v for _, v in items]


# ---------------------------------------------------------------------------
# miary
# ---------------------------------------------------------------------------
def count_words(text: str) -> int:
    return len(_WORD.findall(text or ""))


def est_tokens(text: str, tokens_per_word: float = 1.9) -> int:
    return math.ceil(count_words(text) * tokens_per_word) + 2


_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ0-9„\"(\[])")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text or "") if p.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def density_score(text: str) -> float:
    """Wskaźnik gęstości informacji (IDI) 0..1 — czysto algorytmiczny:
    udział słów treściowych, liczb/nazw własnych oraz różnorodność słownictwa.
    Wysoki = instrukcja/dane; niski = ogólniki i „lanie wody"."""
    toks = _WORD.findall(text or "")
    n = len(toks)
    if n < 8:
        return 0.5
    low = [t.lower() for t in toks]
    stop_ratio = sum(t in STOPWORDS for t in low) / n
    digits = sum(any(ch.isdigit() for ch in t) for t in toks)
    # nazwy własne: słowa z wielkiej litery nie na początku zdania (przybliżenie: nie pierwsze słowo)
    caps = sum(1 for t in toks[1:] if t[0].isupper() and not t.isupper() and len(t) > 2)
    first = low[:150]
    ttr = len(set(first)) / len(first)
    content = min(1.0, max(0.0, 1 - stop_ratio / 0.5))
    numeric = min(1.0, (digits + 0.5 * caps) / n / 0.12)
    diversity = min(1.0, max(0.0, (ttr - 0.45) / 0.4))
    return round(0.4 * content + 0.3 * numeric + 0.3 * diversity, 3)


# ---------------------------------------------------------------------------
# identyfikatory
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def slugify(name: str, default: str = "dokument") -> str:
    s = unicodedata.normalize("NFKD", name.lower().replace("ł", "l"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s[:40] or default
