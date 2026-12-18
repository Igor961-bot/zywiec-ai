"""Knowledge API (FastAPI). Uruchomienie z katalogu `src/`:  uvicorn app.server:app --port 8010

Kontrakt zgodny z frontem Django: POST /ingest (multipart `file`) → {"document": {...}},
POST /ask (JSON) → {"answer", "citations", "images", ...}. Dodatkowo: /search (debug wyszukiwania),
/documents (katalog, podgląd chunków, reindeks, usuwanie) i /health."""
from __future__ import annotations

import logging

from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import ingest_log, quality
from .agent.orchestrator import AgentOrchestrator
from .config import LOADER_VERSION, settings
from .ingestion import pipeline
from .llm_client import LLMError

_DASHBOARD = Path(__file__).parent / "ui" / "dashboard.html"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for _noisy in ("httpx", "httpcore", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

app = FastAPI(title="Żywiec — Universal Document Loader / Knowledge API", version=LOADER_VERSION)
_orch = AgentOrchestrator()


class AskIn(BaseModel):
    question: str
    session_id: str = ""
    doc_id: str | None = None
    system_prompt: str | None = None


class SearchIn(BaseModel):
    query: str
    doc_id: str | None = None
    k: int = 8
    rerank: bool = True


def _ping(url: str) -> str:
    if not url:
        return "nie skonfigurowano"
    try:
        r = httpx.get(url.rstrip("/").removesuffix("/rerank") + "/models", timeout=5)
        return "ok" if r.status_code == 200 else f"HTTP {r.status_code}"
    except httpx.HTTPError as exc:
        return f"błąd: {exc.__class__.__name__}"


@app.get("/health")
def health() -> dict:
    svc = _orch.svc
    return {
        "version": LOADER_VERSION,
        "llm": _ping(settings.llm_base_url), "embeddings": _ping(settings.embed_base_url), "reranker": _ping(settings.rerank_url),
        "documents": len(svc.catalog.list(current_only=False)), "chunks": svc.vectors.count(),
    }


@app.post("/ingest")
def ingest(file: UploadFile = File(...)) -> dict:
    data = file.file.read()
    try:
        doc = pipeline.ingest_bytes(file.filename or "dokument", data, file.content_type)
    except pipeline.IngestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"Model niedostępny: {exc}") from exc
    return {"document": doc}


@app.post("/ask")
def ask(body: AskIn) -> dict:
    try:
        return _orch.ask(question=body.question, session_id=body.session_id, doc_id=body.doc_id, system_prompt=body.system_prompt)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"Model niedostępny: {exc}") from exc


@app.post("/search")
def search(body: SearchIn) -> dict:
    r = _orch.retrieve(body.query, doc_id=body.doc_id, top_k=body.k, use_rerank=body.rerank)
    return {k: v for k, v in r.items() if k != "scored"}


@app.get("/documents")
def documents(current_only: bool = True) -> list[dict]:
    return [{k: d[k] for k in ("doc_id", "title", "filename", "archetype", "topics", "status", "is_current", "version",
                               "pages", "n_chunks", "n_tables", "warnings", "created_at")}
            for d in _orch.svc.catalog.list(current_only=current_only)]


@app.get("/documents/{doc_id}")
def document(doc_id: str) -> dict:
    d = _orch.svc.catalog.get(doc_id)
    if not d:
        raise HTTPException(404, "Nie ma takiego dokumentu")
    return d


@app.get("/documents/{doc_id}/chunks")
def chunks(doc_id: str, limit: int = 50) -> list[dict]:
    return [{"chunk_id": c.chunk_id, "kind": c.kind, "page": c.page, "breadcrumb": c.breadcrumb, "density": c.density,
             "strategy": c.strategy, "salience": c.salience, "propositions": c.propositions, "questions": c.questions,
             "text": c.text} for c in _orch.svc.vectors.doc_chunks(doc_id, limit=limit)]


@app.post("/documents/{doc_id}/reindex")
def reindex(doc_id: str) -> dict:
    try:
        return pipeline.reindex(doc_id)
    except KeyError:
        raise HTTPException(404, "Nie ma takiego dokumentu") from None


@app.delete("/documents/{doc_id}")
def delete(doc_id: str) -> dict:
    return {"deleted": pipeline.delete_document(doc_id)}


# --- Kontrola ingestu: dane dla panelu /ui, ale też dla monitoringu (curl, Prometheus exporter, CI) -------------------------
@app.get("/stats")
def stats(checks: bool = True, log_limit: int = 50) -> dict:
    """Zbiorcze liczby: stan katalogu, wydajność, jakość (szybkie sprawdzenia spójności), ostatnie próby wgrania.
    `checks=false` pomija sprawdzenia (tanie, bez czytania indeksu) — dla częstego odpytywania."""
    return quality.collect_stats(_orch.svc, with_checks=checks, log_limit=max(1, min(log_limit, 500)))


@app.get("/documents/{doc_id}/check")
def check(doc_id: str, probe: bool = False, probe_n: int = 5) -> dict:
    """Szczegółowa kontrola jednego dokumentu. `probe=true` dodatkowo sprawdza wyszukiwaniem, czy chunki są odnajdywalne
    (woła embeddingi, więc nie jest wykonywane domyślnie)."""
    try:
        return quality.check_document(_orch.svc, doc_id, probe=probe, probe_n=max(1, min(probe_n, 20)))
    except KeyError:
        raise HTTPException(404, "Nie ma takiego dokumentu") from None
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"Model niedostępny: {exc}") from exc


@app.get("/ingest/log")
def ingest_attempts(limit: int = 100) -> list[dict]:
    """Dziennik prób wgrania, od najnowszej — także odrzuconych i zdublowanych, których nie ma w katalogu."""
    return ingest_log.recent(max(1, min(limit, 1000)))


@app.get("/ui", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    """Panel kontroli ingestu: jeden plik HTML z JavaScriptem, który woła powyższe endpointy (patrz `app/ui/dashboard.html`)."""
    return HTMLResponse(_DASHBOARD.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})
