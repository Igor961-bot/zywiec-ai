"""Wspólne struktury danych: IR (reprezentacja pośrednia) i chunk."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# rodzaje elementów IR
HEADING, PARAGRAPH, LEAD, SMALL, LIST, TABLE, IMAGE = (
    "heading", "paragraph", "lead", "small", "list", "table", "image",
)


@dataclass
class Element:
    """Jeden element IR: niezależny od formatu źródłowego, z proweniencją (strona, bbox)."""

    kind: str
    text: str = ""
    page: int | None = None
    level: int = 0  # dla nagłówków: 1 = najwyższy
    bbox: tuple[float, float, float, float] | None = None  # (x0, góra, x1, dół); y liczone od góry strony
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["meta"] = {k: v for k, v in self.meta.items() if _jsonable(v)}
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Element":
        bbox = tuple(d["bbox"]) if d.get("bbox") else None
        return cls(kind=d["kind"], text=d.get("text", ""), page=d.get("page"), level=d.get("level", 0),
                   bbox=bbox, meta=d.get("meta") or {})


def _jsonable(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool, list, dict, tuple, type(None)))


@dataclass
class TableData:
    """Tabela w formie neutralnej (bez zależności od pandas/polars): źródło prawdy dla bloku „Dane liczbowe"."""

    name: str
    columns: list[str]
    dtypes: list[str]  # int | float | text
    rows: list[list[Any]]
    page: int | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "TableData":
        return cls(**d)


@dataclass
class DocProfile:
    """Wynik profilera (blok 3): klasa dokumentu + fasety."""

    archetype: str = "inny"
    title: str = ""
    language: str = "pl"
    summary: str = ""
    topics: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    period: str = ""
    proposed_topics: list[str] = field(default_factory=list)  # kandydaci do słownika (do akceptacji przez człowieka)
    source: str = "heuristic"  # heuristic | llm

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    """Jednostka indeksowana. `text` to oryginał (zwracany użytkownikowi), `index_text` to forma indeksowana."""

    chunk_id: str
    doc_id: str
    kind: str  # text | table | image
    text: str
    breadcrumb: str = ""
    page: int | None = None
    section_id: str = ""
    seq: int = 0
    prev_id: str = ""
    next_id: str = ""
    density: float = 0.5
    strategy: str = ""
    salience: float = 1.0
    index_text: str = ""
    propositions: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    image: str = ""  # względna ścieżka pod /media/ dla chunków obrazkowych
    facets: dict[str, Any] = field(default_factory=dict)
    is_current: bool = True

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)
