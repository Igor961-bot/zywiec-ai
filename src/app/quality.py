"""Kontrola jakości ingestu: czy dokument naprawdę trafił do systemu w całości i da się go znaleźć.

„Przebieg zakończył się bez wyjątku" to za mało — parser może po cichu zgubić fragment, indeks może mieć mniej punktów
niż katalog, a chunk może być zaindeksowany, ale nie do znalezienia. Każde sprawdzenie zwraca ok / warn / fail i krótkie
uzasadnienie; ocena dokumentu to najgorszy z wyników.

Sprawdzenia są czystymi funkcjami nad magazynami (katalog, IR, wektory, tabele) — bez serwera i bez wywołań LLM; jedyny
koszt to opcjonalne „sondowanie" (probe), które woła embeddingi. Docelowo te same funkcje odpalają się tuż po ingeście
(bramka jakości), a panel tylko czyta wyniki — tu liczymy je na żądanie, bo demo ma jeden proces."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from typing import Any

from . import ingest_log
from .config import settings
from .models import HEADING, IMAGE, TABLE
from .services import Services
from .text_utils import count_words, est_tokens, one_line, sparse_vector

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
_RANK = {OK: 0, SKIP: 0, WARN: 1, FAIL: 2}
# Pokrycie = słowa w chunkach tekstowych / słowa tekstu w IR. Chunki zachodzą na siebie (nakładka do ~22%), więc 1.0–1.4
# jest normą; poniżej ~0,9 znaczy, że coś zginęło między parserem a indeksem.
COVERAGE_OK = (0.92, 1.6)
COVERAGE_FAIL_BELOW = 0.80


def _chk(name: str, status: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, **extra}


def _ir_text_words(elements: list) -> int:
    return sum(count_words(e.text) for e in elements if e.kind not in (TABLE, IMAGE, HEADING))


def _first_sentence(text: str, limit: int = 220) -> str:
    return one_line(re.split(r"(?<=[.!?])\s+|\n", text.strip(), maxsplit=1)[0], limit)


def _probe(svc: Services, doc_id: str, chunks: list, n: int) -> dict[str, Any]:
    """Pytamy o pierwsze zdanie kilku chunków (równomiernie z całego dokumentu) i sprawdzamy, czy wyszukiwanie zwraca
    je w pierwszej trójce. Łapie „zaindeksowane, ale niewyszukiwalne": zły embedding, zły filtr, zepsuty wektor rzadki."""
    if not chunks or not svc.embedder.available:
        return _chk("probe", SKIP, "brak chunków albo embeddingi niedostępne")
    step = max(1, len(chunks) // n)
    picked = chunks[::step][:n]
    hits, misses = 0, []
    for c in picked:
        q = _first_sentence(c.text)
        if count_words(q) < 3:
            continue
        found = svc.vectors.search(svc.embedder.embed_query(q), sparse_vector(q, query=True), k=3, doc_id=doc_id, current_only=False)
        if any(h.chunk.chunk_id == c.chunk_id for h in found):
            hits += 1
        else:
            misses.append(one_line(q, 70))
    total = hits + len(misses)
    if not total:
        return _chk("probe", SKIP, "chunki zbyt krótkie na sondę")
    rate = hits / total
    return _chk("probe", OK if rate >= 0.8 else WARN if rate >= 0.5 else FAIL,
                f"{hits}/{total} chunków odnalezionych w top-3" + (f"; nie znaleziono: {misses[:2]}" if misses else ""),
                rate=round(rate, 2))


def check_document(svc: Services, doc_id: str, probe: bool = False, probe_n: int = 5) -> dict[str, Any]:
    doc = svc.catalog.get(doc_id)
    if not doc:
        raise KeyError(doc_id)
    checks: list[dict[str, Any]] = []
    man = doc.get("manifest") or {}

    if doc["status"] != "indexed":
        checks.append(_chk("status", FAIL, f"status „{doc['status']}” — dokument nie został zaindeksowany"))
        return _result(doc, checks, {})

    chunks = svc.vectors.doc_chunks(doc_id)
    n_index = svc.vectors.count(doc_id)
    checks.append(_chk("indeks vs katalog", OK if n_index == doc["n_chunks"] else FAIL,
                       f"katalog: {doc['n_chunks']} chunków, indeks wektorowy: {n_index}"))
    stale = sum(c.is_current != doc["is_current"] for c in chunks)
    checks.append(_chk("flaga wersji", OK if not stale else FAIL,
                       "wersja w indeksie zgodna z katalogiem" if not stale else f"{stale} chunków ma inną flagę bieżącej wersji niż katalog"))
    n_sql = len(svc.sql.tables_for(doc_id))
    checks.append(_chk("tabele", OK if n_sql == doc["n_tables"] else FAIL,
                       f"katalog: {doc['n_tables']} tabel, baza liczbowa: {n_sql}"))

    try:
        elements = svc.ir.load_elements(doc_id)
    except (FileNotFoundError, ValueError):     # brak pliku albo uszkodzony JSON — to wynik kontroli, nie awaria endpointu
        elements = []
    checks.append(_chk("IR (reindeks możliwy)", OK if elements else FAIL,
                       f"{len(elements)} elementów" if elements else "brak reprezentacji pośredniej — nie da się odbudować indeksu"))

    text_chunks = [c for c in chunks if c.kind == "text"]
    ir_words, chunk_words = _ir_text_words(elements), sum(count_words(c.text) for c in text_chunks)
    if ir_words >= 20:
        cov = chunk_words / ir_words
        lo, hi = COVERAGE_OK
        status = OK if lo <= cov <= hi else FAIL if cov < COVERAGE_FAIL_BELOW else WARN
        checks.append(_chk("pokrycie tekstu", status,
                           f"chunki zawierają {cov:.0%} słów z IR ({chunk_words} / {ir_words})" +
                           (" — możliwa utrata treści" if cov < lo else " — nadmierne powielenie (nakładki)" if cov > hi else ""),
                           ratio=round(cov, 2)))
    else:
        checks.append(_chk("pokrycie tekstu", SKIP, "mało tekstu poza tabelami"))

    words = [count_words(c.text) for c in text_chunks]
    over = sum(est_tokens(c.text, settings.tokens_per_word) > settings.embed_max_tokens for c in chunks)
    tiny = sum(w < 5 for w in words)
    dups = len(text_chunks) - len({c.text.strip() for c in text_chunks})
    bad = []
    if chunks and over / len(chunks) > 0.10:
        bad.append(f"{over} chunków ponad limit {settings.embed_max_tokens} tokenów (embedding je skróci)")
    if words and tiny / len(words) > 0.20:
        bad.append(f"{tiny} chunków krótszych niż 5 słów")
    if text_chunks and dups / len(text_chunks) > 0.05:
        bad.append(f"{dups} powtórzonych chunków")
    checks.append(_chk("rozmiary chunków", WARN if bad else OK,
                       "; ".join(bad) or (f"mediana {int(statistics.median(words))} słów, maks. {max(words)}" if words else "tylko tabele")))

    src = doc.get("profile_source", "heuristic")
    prof = [] if src == "llm" else ["profil z heurystyki (LLM niedostępny lub zawiódł)"]
    if not (doc.get("summary") or "").strip():
        prof.append("brak streszczenia")
    if not doc.get("topics"):
        prof.append("brak tematów")
    checks.append(_chk("profil dokumentu", WARN if prof else OK, "; ".join(prof) or f"profil z LLM, archetyp „{doc['archetype']}”"))

    embed = man.get("embed") or {}
    if embed.get("truncated"):
        checks.append(_chk("embeddingi", WARN, f"{embed['truncated']} tekstów skróconych do limitu modelu (koniec chunka nie wszedł do wektora)"))
    # tu trafiają też ostrzeżenia pipeline'u, np. „wzbogacanie nie powiodło się dla N fragmentów"
    ws = doc.get("warnings") or []
    checks.append(_chk("ostrzeżenia", WARN if ws else OK, f"{len(ws)}: " + " | ".join(one_line(w, 90) for w in ws[:2]) if ws else "brak"))

    if probe:
        checks.append(_probe(svc, doc_id, chunks, probe_n))
    stats = {"chunks": len(chunks), "text_chunks": len(text_chunks), "words_median": int(statistics.median(words)) if words else 0,
             "words_max": max(words, default=0), "ir_words": ir_words}
    return _result(doc, checks, stats)


def _result(doc: dict[str, Any], checks: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    overall = max((c["status"] for c in checks), key=_RANK.get, default=OK)
    return {"doc_id": doc["doc_id"], "filename": doc["filename"], "overall": overall, "checks": checks, "stats": stats}


def _pct(values: list[float], p: float) -> float:
    return round(sorted(values)[min(len(values) - 1, int(p * len(values)))], 2) if values else 0.0


def _norm_warning(w: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"„[^”]*”", "„…”", w))


def collect_stats(svc: Services, with_checks: bool = True, log_limit: int = 50) -> dict[str, Any]:
    """Zbiorcze liczby dla panelu: stan katalogu, wydajność z manifestów, jakość (szybkie sprawdzenia), dziennik prób."""
    docs = svc.catalog.list(current_only=False)
    indexed = [d for d in docs if d["status"] == "indexed"]
    current = [d for d in indexed if d["is_current"]]
    man = [d.get("manifest") or {} for d in indexed]
    totals = [m["timings_s"]["razem"] for m in man if (m.get("timings_s") or {}).get("razem") is not None]
    stages: dict[str, list[float]] = {}
    for m in man:
        for k, v in (m.get("timings_s") or {}).items():
            if k != "razem":
                stages.setdefault(k, []).append(v)
    llm = Counter()
    for m in man:
        llm.update({k: v for k, v in (m.get("llm_usage") or {}).items() if isinstance(v, (int, float))})
    warn_counter = Counter(_norm_warning(w) for d in indexed for w in (d.get("warnings") or []))

    attention: list[dict[str, Any]] = []
    quality = Counter()
    by_doc: dict[str, str] = {}
    if with_checks:
        for d in indexed:
            try:
                r = check_document(svc, d["doc_id"])
            except Exception as exc:  # noqa: BLE001 - jeden uszkodzony dokument nie może zepsuć panelu
                r = {"doc_id": d["doc_id"], "filename": d["filename"], "overall": FAIL,
                     "checks": [_chk("kontrola", FAIL, f"kontrola nie powiodła się: {type(exc).__name__}: {exc}")], "stats": {}}
            quality[r["overall"]] += 1
            by_doc[d["doc_id"]] = r["overall"]
            if r["overall"] != OK:
                attention.append({"doc_id": r["doc_id"], "filename": r["filename"], "overall": r["overall"],
                                  "issues": [f"{c['name']}: {c['detail']}" for c in r["checks"] if c["status"] in (WARN, FAIL)]})
    attempts = ingest_log.recent(log_limit)
    return {
        "documents": {"total": len(docs), "indexed": len(indexed), "current": len(current),
                      "superseded": len(indexed) - len(current), "quarantined": sum(d["status"] == "quarantined" for d in docs),
                      "chunks": sum(d["n_chunks"] for d in current), "tables": sum(d["n_tables"] for d in current)},
        "by_archetype": dict(Counter(d["archetype"] for d in current)),
        "by_parser": dict(Counter((d.get("manifest") or {}).get("parser", "?") for d in indexed)),
        "profile_fallback": sum(d.get("profile_source") != "llm" for d in indexed),
        "with_warnings": sum(bool(d.get("warnings")) for d in indexed),
        "top_warnings": [{"warning": w, "count": n} for w, n in warn_counter.most_common(8)],
        "timings_s": {"total_median": _pct(totals, 0.5), "total_p95": _pct(totals, 0.95),
                      "stage_median": {k: _pct(v, 0.5) for k, v in stages.items()}},
        "llm_tokens": {"prompt": int(llm.get("prompt_tokens", 0)), "completion": int(llm.get("completion_tokens", 0)),
                       "calls": int(llm.get("calls", 0))},
        "quality": dict(quality), "quality_by_doc": by_doc, "attention": attention,
        "attempts": {"by_outcome": dict(Counter(a.get("outcome", "?") for a in attempts)), "recent": attempts},
    }
