"""Blok 8 — Katalog dokumentów (SQLAlchemy 2: SQLite w demie, PostgreSQL docelowo przez CATALOG_URL).

Katalog jest źródłem prawdy o tym, CO jest w systemie: wersje, status (indexed/quarantined/failed),
fasety, ostrzeżenia, manifest przebiegu. Baza wektorowa jest pochodna i da się ją odbudować."""
from __future__ import annotations

import datetime as dt
import threading
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from ..config import settings


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    doc_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    filename: Mapped[str] = mapped_column(String(400), index=True)
    title: Mapped[str] = mapped_column(String(400), default="")
    archetype: Mapped[str] = mapped_column(String(60), default="inny")
    language: Mapped[str] = mapped_column(String(10), default="pl")
    summary: Mapped[str] = mapped_column(Text, default="")
    topics: Mapped[list] = mapped_column(JSON, default=list)
    entities: Mapped[list] = mapped_column(JSON, default=list)
    period: Mapped[str] = mapped_column(String(60), default="")
    proposed_topics: Mapped[list] = mapped_column(JSON, default=list)  # kolejka do akceptacji przez człowieka
    profile_source: Mapped[str] = mapped_column(String(20), default="heuristic")
    status: Mapped[str] = mapped_column(String(20), default="indexed", index=True)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    pages: Mapped[int] = mapped_column(Integer, default=0)
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)
    n_tables: Mapped[int] = mapped_column(Integer, default=0)
    warnings: Mapped[list] = mapped_column(JSON, default=list)
    manifest: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc).replace(tzinfo=None))


_COLS = [c.name for c in Document.__table__.columns]


def _to_dict(row: Document) -> dict[str, Any]:
    d = {c: getattr(row, c) for c in _COLS}
    d["created_at"] = row.created_at.isoformat() if row.created_at else None
    return d


class Catalog:
    def __init__(self, url: str | None = None):
        url = url or settings.catalog_url
        if url.startswith("sqlite"):
            settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def _s(self) -> Session:
        return self._session()

    def upsert(self, doc: dict[str, Any]) -> None:
        with self._s() as s, s.begin():
            row = s.get(Document, doc["doc_id"])
            if row is None:
                row = Document(doc_id=doc["doc_id"])
                s.add(row)
            for k, v in doc.items():
                if k in _COLS and k not in ("doc_id", "created_at"):
                    setattr(row, k, v)

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._s() as s:
            row = s.get(Document, doc_id)
            return _to_dict(row) if row else None

    def by_sha(self, sha: str) -> dict[str, Any] | None:
        with self._s() as s:
            row = s.scalars(select(Document).where(Document.sha256 == sha, Document.status == "indexed")
                            .order_by(Document.created_at.desc())).first()
            return _to_dict(row) if row else None

    def current_by_filename(self, filename: str) -> dict[str, Any] | None:
        with self._s() as s:
            row = s.scalars(select(Document).where(Document.filename == filename, Document.is_current.is_(True),
                                                   Document.status == "indexed")).first()
            return _to_dict(row) if row else None

    def max_version(self, filename: str) -> int:
        with self._s() as s:
            vs = s.scalars(select(Document.version).where(Document.filename == filename)).all()
            return max(vs, default=0)

    def set_current(self, doc_id: str, current: bool) -> None:
        with self._s() as s, s.begin():
            row = s.get(Document, doc_id)
            if row:
                row.is_current = current

    def list(self, current_only: bool = True) -> list[dict[str, Any]]:
        with self._s() as s:
            q = select(Document).order_by(Document.created_at.desc())
            if current_only:
                q = q.where(Document.is_current.is_(True))
            return [_to_dict(r) for r in s.scalars(q)]

    def delete(self, doc_id: str) -> bool:
        with self._s() as s, s.begin():
            row = s.get(Document, doc_id)
            if row:
                s.delete(row)
            return row is not None


_cat: Catalog | None = None
_lock = threading.Lock()


def get_catalog() -> Catalog:
    global _cat
    with _lock:
        if _cat is None:
            _cat = Catalog()
        return _cat
