"""Blok 9 — Baza wektorowa (Qdrant).

* dwa wektory nazwane: `dense` (e5, cosine) i `sparse` (leksykalny, modyfikator IDF = BM25 po stronie bazy),
  fuzja RRF; gdy tryb embedded nie obsłuży fuzji po stronie bazy, robimy ją w kodzie;
* payload niesie cały chunk + fasety, więc filtrowanie (dokument, aktualność, temat) nie wymaga drugiej bazy;
* zmiana `is_current`/faset to aktualizacja payloadu — BEZ ponownego liczenia embeddingów;
* nazwa kolekcji zawiera model embeddingów (wymiana modelu = nowa kolekcja, stara działa do przełączenia).
Tryb embedded (puste QDRANT_URL) blokuje katalog danych dla jednego procesu — przy dwóch procesach użyj serwera Qdrant."""
from __future__ import annotations

import atexit
import logging
import threading
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from ..config import settings
from ..models import Chunk

log = logging.getLogger(__name__)
_NS = uuid.UUID("6f1c1d2e-4d0a-4c55-9f0e-5a1f0b1b7a11")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank_dense: int | None = None
    rank_sparse: int | None = None


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion po identyfikatorach — czysta funkcja (test jednostkowy)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for pos, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + pos + 1)
    return scores


class VectorStore:
    def __init__(self, dim: int = 1024, client: QdrantClient | None = None, collection: str | None = None):
        self.dim = dim
        self.collection = collection or settings.embed_collection
        self._lock = threading.RLock()
        if client is not None:  # wstrzyknięty klient (testy: QdrantClient(":memory:"))
            self.client = client
        elif settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            try:
                self.client = QdrantClient(path=str(settings.qdrant_path))
            except RuntimeError as exc:
                raise RuntimeError(
                    "Katalog Qdrant (tryb embedded) jest zajęty przez inny proces. Uruchom jeden proces backendu "
                    "albo ustaw QDRANT_URL na serwer Qdrant.") from exc
            atexit.register(self.client.close)  # zwolnij blokadę katalogu przy zamknięciu procesu
        self._ensure()

    def _ensure(self) -> None:
        with self._lock:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config={"dense": qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
                    sparse_vectors_config={"sparse": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
                )
            if settings.qdrant_url:  # indeksy payloadu mają sens tylko na serwerze (tryb embedded je ignoruje)
                for field, schema in (("doc_id", "keyword"), ("is_current", "bool"), ("facets.topics", "keyword"),
                                      ("facets.archetype", "keyword")):
                    self.client.create_payload_index(self.collection, field, schema)

    # ------------------------------------------------------------------ zapis
    def upsert(self, chunks: list[Chunk], dense: np.ndarray, sparse: list[tuple[list[int], list[float]]]) -> None:
        points = [
            qm.PointStruct(
                id=point_id(c.chunk_id),
                vector={"dense": dense[i].tolist(), "sparse": qm.SparseVector(indices=sparse[i][0], values=sparse[i][1])},
                payload=c.to_json(),
            )
            for i, c in enumerate(chunks)
        ]
        with self._lock:
            for i in range(0, len(points), 64):
                self.client.upsert(self.collection, points=points[i : i + 64])

    def _doc_filter(self, doc_id: str) -> qm.Filter:
        return qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=self._doc_filter(doc_id)))

    def set_current(self, doc_id: str, current: bool) -> None:
        """Zmiana flagi aktualności wersji — sam payload, bez re-embeddingu."""
        with self._lock:
            self.client.set_payload(self.collection, payload={"is_current": current}, points=self._doc_filter(doc_id))

    # ------------------------------------------------------------------ odczyt
    def _filter(self, doc_id: str | None, topics: list[str] | None, current_only: bool) -> qm.Filter | None:
        must: list[Any] = []
        if current_only:
            must.append(qm.FieldCondition(key="is_current", match=qm.MatchValue(value=True)))
        if doc_id:
            must.append(qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)))
        if topics:
            must.append(qm.FieldCondition(key="facets.topics", match=qm.MatchAny(any=topics)))
        return qm.Filter(must=must) if must else None

    def search(self, dense_q: np.ndarray, sparse_q: tuple[list[int], list[float]], k: int = 40,
               doc_id: str | None = None, topics: list[str] | None = None, current_only: bool = True) -> list[Hit]:
        flt = self._filter(doc_id, topics, current_only)
        sq = qm.SparseVector(indices=sparse_q[0], values=sparse_q[1]) if sparse_q[0] else None
        with self._lock:
            try:
                prefetch = [qm.Prefetch(query=dense_q.tolist(), using="dense", limit=k, filter=flt)]
                if sq is not None:
                    prefetch.append(qm.Prefetch(query=sq, using="sparse", limit=k, filter=flt))
                res = self.client.query_points(self.collection, prefetch=prefetch, query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                                               limit=k, with_payload=True)
                return [Hit(Chunk.from_json(p.payload), float(p.score)) for p in res.points]
            except Exception as exc:  # noqa: BLE001
                log.warning("fuzja po stronie Qdrant niedostępna (%s) — RRF w kodzie", exc)
            d = self.client.query_points(self.collection, query=dense_q.tolist(), using="dense", limit=k,
                                         query_filter=flt, with_payload=True).points
            s = (self.client.query_points(self.collection, query=sq, using="sparse", limit=k, query_filter=flt,
                                          with_payload=True).points if sq is not None else [])
        by_id = {str(p.id): p for p in [*d, *s]}
        fused = rrf([[str(p.id) for p in d], [str(p.id) for p in s]])
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        ranks_d = {str(p.id): i for i, p in enumerate(d)}
        ranks_s = {str(p.id): i for i, p in enumerate(s)}
        return [Hit(Chunk.from_json(by_id[i].payload), fused[i], ranks_d.get(i), ranks_s.get(i)) for i in order]

    def get_many(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        with self._lock:
            pts = self.client.retrieve(self.collection, ids=[point_id(c) for c in chunk_ids], with_payload=True)
        return {p.payload["chunk_id"]: Chunk.from_json(p.payload) for p in pts}

    def doc_chunks(self, doc_id: str, limit: int = 5000) -> list[Chunk]:
        out: list[Chunk] = []
        offset = None
        with self._lock:
            while len(out) < limit:
                pts, offset = self.client.scroll(self.collection, scroll_filter=self._doc_filter(doc_id), limit=256,
                                                 offset=offset, with_payload=True)
                out += [Chunk.from_json(p.payload) for p in pts]
                if offset is None:
                    break
        return sorted(out, key=lambda c: c.seq)

    def count(self, doc_id: str | None = None) -> int:
        with self._lock:
            return self.client.count(self.collection, count_filter=self._doc_filter(doc_id) if doc_id else None, exact=True).count


_vs: VectorStore | None = None
_vs_lock = threading.Lock()


def get_vector_store() -> VectorStore:
    global _vs
    with _vs_lock:
        if _vs is None:
            from ..embeddings import get_embedder

            _vs = VectorStore(dim=get_embedder().dim)
        return _vs
