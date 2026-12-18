"""Orkiestracja ingestu: Źródło → hash → parsowanie (IR) → profil → chunkowanie → wzbogacanie → embeddingi → zapisy.

Zasady: idempotencja (ten sam plik = ten sam wynik, bez ponownego liczenia), wersjonowanie (nowa wersja
pliku o tej samej nazwie wygasza starą), bramki jakości z kwarantanną i manifest każdego przebiegu.
Błąd pojedynczego etapu pomocniczego (LLM) nie przerywa ingestu — oznaczamy go w ostrzeżeniach."""
from __future__ import annotations

import logging
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from .. import ingest_log
from ..config import LOADER_VERSION, settings
from ..models import TABLE, Chunk, DocProfile, Element, TableData
from ..services import Services, get_services
from ..text_utils import count_words, sha256_bytes, slugify, sparse_vector
from . import extractor
from .archetype import profile_document
from .chunker import build_chunks, build_index_text, sparse_source
from .enrich import enrich_chunks

log = logging.getLogger(__name__)
Progress = Callable[[str, dict[str, Any]], None]


class IngestError(RuntimeError):
    """Ingest zakończony kwarantanną lub błędem — komunikat trafia do użytkownika."""


def make_doc_id(filename: str, sha: str) -> str:
    return f"{slugify(Path(filename).stem)}_{sha[:8]}"


def _public(doc: dict[str, Any], **extra: Any) -> dict[str, Any]:
    out = {
        "doc_id": doc["doc_id"], "title": doc.get("title") or doc.get("filename"), "filename": doc.get("filename"),
        "chunks_indexed": doc.get("n_chunks", 0), "tables": doc.get("n_tables", 0), "pages": doc.get("pages", 0),
        "archetype": doc.get("archetype"), "topics": doc.get("topics", []), "summary": doc.get("summary", ""),
        "status": doc.get("status"), "version": doc.get("version", 1), "warnings": doc.get("warnings", []),
        "manifest": doc.get("manifest", {}),
    }
    out.update(extra)
    return out


def _profile_from_doc(doc: dict[str, Any]) -> DocProfile:
    return DocProfile(archetype=doc.get("archetype", "inny"), title=doc.get("title", ""), language=doc.get("language", "pl"),
                      summary=doc.get("summary", ""), topics=list(doc.get("topics") or []),
                      entities=list(doc.get("entities") or []), period=doc.get("period", ""),
                      proposed_topics=list(doc.get("proposed_topics") or []), source=doc.get("profile_source", "heuristic"))


def _index_chunks(chunks: list[Chunk], svc: Services, timings: dict[str, float]) -> None:
    """Embeddingi gęste + rzadkie i zapis do bazy wektorowej."""
    for c in chunks:
        c.index_text = build_index_text(c)
    t = time.time()
    dense = svc.embedder.embed_passages([c.index_text for c in chunks])
    timings["embed"] = round(time.time() - t, 2)
    sparse = [sparse_vector(sparse_source(c)) for c in chunks]
    t = time.time()
    svc.vectors.upsert(chunks, dense, sparse)
    timings["upsert"] = round(time.time() - t, 2)


@contextmanager
def _stage(name: str, timings: dict[str, float], progress: Progress | None, doc_id: str) -> Iterator[None]:
    t = time.time()
    log.info("[ingest %s] %s…", doc_id, name)
    if progress:
        progress(name, {"doc_id": doc_id})
    try:
        yield
    finally:
        timings[name] = round(time.time() - t, 2)


def ingest_bytes(filename: str, data: bytes, content_type: str | None = None, progress: Progress | None = None,
                 svc: Services | None = None) -> dict[str, Any]:
    """Wejście do ingestu. Opakowuje `_ingest` dziennikiem prób: każda próba — udana, zdublowana, odrzucona
    czy zakończona błędem — zostawia wpis (patrz `ingest_log`), bo odrzuceń nie widać w katalogu dokumentów."""
    name, t0 = Path(filename).name or "dokument", time.time()
    base = {"filename": name, "size_kb": round(len(data) / 1024, 1), "sha256": sha256_bytes(data)[:12]}
    try:
        res = _ingest(filename, data, content_type, progress, svc)
    except IngestError as exc:
        msg = str(exc)
        ingest_log.record({**base, "outcome": "quarantined" if msg.startswith("Kwarantanna") else "rejected",
                           "error": msg[:400], "seconds": round(time.time() - t0, 2)})
        raise
    except Exception as exc:  # noqa: BLE001 - np. LLMError; zapisujemy i oddajemy dalej bez zmian
        ingest_log.record({**base, "outcome": "error", "error": f"{type(exc).__name__}: {exc}"[:400],
                           "seconds": round(time.time() - t0, 2)})
        raise
    ingest_log.record({**base, "outcome": "duplicate" if res.get("deduplicated") else "indexed", "doc_id": res["doc_id"],
                       "chunks": res["chunks_indexed"], "tables": res["tables"], "warnings": len(res["warnings"]),
                       "version": res["version"], "superseded": res.get("superseded"), "seconds": round(time.time() - t0, 2)})
    return res


def _ingest(filename: str, data: bytes, content_type: str | None = None, progress: Progress | None = None,
            svc: Services | None = None) -> dict[str, Any]:
    svc = svc or get_services()
    filename = Path(filename).name or "dokument"
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise IngestError(f"Plik przekracza limit {settings.max_upload_mb} MB.")
    sha = sha256_bytes(data)
    existing = svc.catalog.by_sha(sha)
    if existing and existing["is_current"]:
        log.info("[ingest] %s: duplikat (już zaindeksowany jako %s)", filename, existing["doc_id"])
        return _public(existing, deduplicated=True)

    doc_id = make_doc_id(filename, sha)
    timings: dict[str, float] = {}
    llm_before = svc.llm.snapshot() if hasattr(svc.llm, "snapshot") else {}
    embed_before = dict(getattr(svc.embedder, "stats", {}))
    t_all = time.time()
    svc.ir.save_raw(sha, filename, data)

    with _stage("parsowanie", timings, progress, doc_id):
        parser_key = extractor.parser_key()
        cp = svc.ir.load_checkpoint(doc_id, parser_key)
        if cp:  # punkt kontrolny: parsowanie (najdroższy etap) zrobione wcześniej, awaria była później
            elements, m = cp
            res = extractor.ExtractResult(elements=elements, parser=m["parser"], pages=m["pages"], title_hint=m["title_hint"],
                                          warnings=list(m["warnings"]), stats=dict(m["stats"]))
            log.info("[ingest %s] parsowanie pominięte — użyto punktu kontrolnego", doc_id)
        else:
            try:
                res = extractor.extract(filename, data)
            except extractor.UnsupportedFormat as exc:
                raise IngestError(str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - uszkodzony plik nie może wywrócić serwisu
                log.exception("parsowanie nie powiodło się")
                raise IngestError(f"Nie udało się sparsować pliku „{filename}”: {exc}") from exc
            svc.ir.save(doc_id, res.elements, res.docling_dict,
                        {"sha256": sha, "filename": filename, "parser_key": parser_key, "parser": res.parser, "pages": res.pages,
                         "title_hint": res.title_hint, "warnings": res.warnings, "stats": res.stats})

    warnings = list(res.warnings)
    if not any(e.text.strip() for e in res.elements if e.kind != TABLE) and not any(e.kind == TABLE for e in res.elements):
        msg = f"Kwarantanna: z pliku „{filename}” nie wydobyto żadnej treści. " + " ".join(warnings)
        svc.catalog.upsert({"doc_id": doc_id, "sha256": sha, "filename": filename, "title": res.title_hint,
                            "status": "quarantined", "is_current": False, "warnings": warnings + [msg]})
        raise IngestError(msg)

    with _stage("profil", timings, progress, doc_id):
        profile = profile_document(res.elements, filename, svc.llm)
        if not profile.title:
            profile.title = res.title_hint
        if res.parser == "tabular" and profile.source == "heuristic":
            profile.archetype = "tabela_dane"

    with _stage("chunkowanie", timings, progress, doc_id):
        chunks = build_chunks(res.elements, profile, doc_id, sha)
        if not chunks:
            raise IngestError(f"Kwarantanna: z pliku „{filename}” nie powstał żaden fragment do indeksu.")

    n_tables = 0
    with _stage("tabele", timings, progress, doc_id):
        svc.sql.delete_doc(doc_id)
        for el in res.elements:
            if el.kind == TABLE and el.meta.get("n_rows", 0) >= settings.table_sqlite_min_rows and el.meta.get("table_id"):
                svc.sql.register(doc_id, el.meta["table_id"], TableData.from_json(el.meta["table"]), el.meta.get("title", ""))
                n_tables += 1

    with _stage("wzbogacanie", timings, progress, doc_id):
        enrich_stats = enrich_chunks(chunks, profile, svc.llm,
                                     progress=(lambda d, n: progress("wzbogacanie", {"done": d, "total": n})) if progress else None)
        if enrich_stats["failed"]:
            warnings.append(f"Wzbogacanie nie powiodło się dla {enrich_stats['failed']} fragmentów (zostały zaindeksowane bez tez).")

    with _stage("indeksowanie", timings, progress, doc_id):
        svc.vectors.delete_doc(doc_id)  # czysty zamiennik przy ponownym przetwarzaniu tego samego pliku
        _index_chunks(chunks, svc, timings)

    # wersjonowanie: nowa wersja pliku o tej samej nazwie wygasza poprzednią (payload, bez re-embeddingu)
    version = svc.catalog.max_version(filename) + 1 if not svc.catalog.get(doc_id) else svc.catalog.get(doc_id)["version"]
    prev = svc.catalog.current_by_filename(filename)
    superseded = None
    if prev and prev["doc_id"] != doc_id:
        svc.vectors.set_current(prev["doc_id"], False)
        svc.catalog.set_current(prev["doc_id"], False)
        superseded = prev["doc_id"]

    kinds = Counter(e.kind for e in res.elements)
    ws = [count_words(c.text) for c in chunks if c.kind == "text"] or [0]
    llm_after = svc.llm.snapshot() if hasattr(svc.llm, "snapshot") else {}
    manifest = {
        "loader_version": LOADER_VERSION, "parser": res.parser, "elements": dict(kinds), "extract_stats": res.stats,
        "chunks": {"total": len(chunks), "text": sum(c.kind == "text" for c in chunks), "table": sum(c.kind == "table" for c in chunks),
                   "words_median": int(statistics.median(ws)), "words_max": max(ws),
                   "density_mean": round(statistics.fmean(c.density for c in chunks), 3)},
        "enrich": enrich_stats, "timings_s": {**timings, "razem": round(time.time() - t_all, 2)},
        "llm_usage": {k: llm_after.get(k, 0) - llm_before.get(k, 0) for k in llm_after},
        # statystyki embeddera narastają przez cały czas życia procesu — do manifestu idzie przyrost dla tego dokumentu
        "embed": {k: v - embed_before.get(k, 0) for k, v in getattr(svc.embedder, "stats", {}).items()}, "superseded": superseded,
    }
    doc = {
        "doc_id": doc_id, "sha256": sha, "filename": filename, "title": profile.title, "archetype": profile.archetype,
        "language": profile.language, "summary": profile.summary, "topics": profile.topics, "entities": profile.entities,
        "period": profile.period, "proposed_topics": profile.proposed_topics, "profile_source": profile.source,
        "status": "indexed", "is_current": True, "version": version, "pages": res.pages, "n_chunks": len(chunks),
        "n_tables": n_tables, "warnings": warnings, "manifest": manifest,
    }
    svc.ir.save(doc_id, res.elements, None, {**svc.ir.load_meta(doc_id), "profile": profile.to_json()})
    svc.catalog.upsert(doc)
    log.info("[ingest %s] gotowe: %d chunków w %.1fs", doc_id, len(chunks), time.time() - t_all)
    return _public(doc, deduplicated=False, superseded=superseded)


def reindex(doc_id: str, svc: Services | None = None) -> dict[str, Any]:
    """Odbudowa indeksu z magazynu IR (bez ponownego parsowania) — np. po zmianie chunkera lub modelu embeddingów.
    Wzbogacanie i embeddingi pochodzą z cache, więc reindeks tego samego tekstu jest tani."""
    svc = svc or get_services()
    doc = svc.catalog.get(doc_id)
    if not doc:
        raise KeyError(doc_id)
    elements: list[Element] = svc.ir.load_elements(doc_id)
    profile = _profile_from_doc(doc)
    chunks = build_chunks(elements, profile, doc_id, doc["sha256"])
    timings: dict[str, float] = {}
    enrich_stats = enrich_chunks(chunks, profile, svc.llm)
    svc.vectors.delete_doc(doc_id)
    _index_chunks(chunks, svc, timings)
    if not doc["is_current"]:
        svc.vectors.set_current(doc_id, False)
    doc.update({"n_chunks": len(chunks), "manifest": {**doc.get("manifest", {}), "reindexed": {"chunks": len(chunks),
                "enrich": enrich_stats, "timings_s": timings}}})
    svc.catalog.upsert(doc)
    return _public(doc, deduplicated=False)


def delete_document(doc_id: str, svc: Services | None = None) -> bool:
    svc = svc or get_services()
    svc.vectors.delete_doc(doc_id)
    svc.sql.delete_doc(doc_id)
    svc.ir.delete(doc_id)
    return svc.catalog.delete(doc_id)
