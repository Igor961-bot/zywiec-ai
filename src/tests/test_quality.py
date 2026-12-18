"""Kontrola ingestu: sprawdzenia jakości dokumentu, dziennik prób, endpointy panelu i dokumenty testowe.
Kluczowa jest druga strona: sprawdzenia mają WYKRYWAĆ celowo zepsuty stan (utracony indeks, brakująca tabela, utracony tekst),
bo kontrola, która zawsze mówi „OK", jest gorsza niż jej brak."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import ingest_log, quality, server
from app.agent.orchestrator import AgentOrchestrator
from app.config import settings
from app.ingestion import pipeline
from app.ingestion.pipeline import IngestError, ingest_bytes
from app.models import PARAGRAPH, Element
from evaluation import make_samples, run_samples

# Różne tematy → różne chunki, więc „sonda” (pytanie o pierwsze zdanie chunka) ma jednoznaczną odpowiedź.
TOPICS = ["chmiel", "słód", "woda", "drożdże", "filtracja", "pasteryzacja", "rozlew", "etykietowanie", "paletyzacja", "magazyn",
          "transport", "kontrola jakości", "laboratorium", "serwis", "energia", "ścieki"]


def distinct_text() -> bytes:
    body = "\n\n".join(
        f"Dział {t} odpowiada za własny etap procesu i prowadzi osobną dokumentację. Specyfika działu {t} wymaga innych narzędzi, "
        f"innego personelu oraz odrębnych procedur, a harmonogram prac działu {t} ustala kierownik zmiany numer {i}. "
        f"Wskaźnik {t} kontrolowany jest raz na {i + 2} dni, a wyniki wpisuje się do rejestru {t}."
        for i, t in enumerate(TOPICS))
    return f"# Instrukcja działów\n\n## Podział zadań\n\n{body}".encode()


CSV = "Linia;Przestój\nL1;10\nL2;20\nL3;30\nL4;40\n".encode("cp1250")


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    """Dziennik prób w katalogu testu — bez mieszania z wpisami innych testów."""
    monkeypatch.setattr(ingest_log, "settings", replace(settings, data_dir=tmp_path))
    return tmp_path / "ingest_log.jsonl"


def by_name(res, name):
    return next(c for c in res["checks"] if c["name"] == name)


# ---------------------------------------------------------------------------------------------------- dziennik prób
def test_log_records_every_kind_of_attempt(svc, log_file):
    ingest_bytes("a.txt", distinct_text(), svc=svc)
    ingest_bytes("a.txt", distinct_text(), svc=svc)
    with pytest.raises(IngestError):
        ingest_bytes("stary.doc", b"\xd0\xcf\x11\xe0" + b"\0" * 40, svc=svc)
    with pytest.raises(IngestError):
        ingest_bytes("pusty.txt", b"", svc=svc)
    rows = ingest_log.recent()
    assert [r["outcome"] for r in rows] == ["quarantined", "rejected", "duplicate", "indexed"]   # od najnowszej
    assert rows[3]["chunks"] > 3 and rows[3]["filename"] == "a.txt" and rows[3]["doc_id"] == rows[2]["doc_id"]
    assert "Nieobsługiwany format" in rows[1]["error"] and rows[0]["error"].startswith("Kwarantanna")
    assert all(r["sha256"] and "ts" in r and r["seconds"] >= 0 for r in rows)


def test_log_records_unexpected_errors_and_reraises(svc, log_file, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("awaria parsera")
    monkeypatch.setattr(pipeline, "_ingest", boom)
    with pytest.raises(RuntimeError):
        ingest_bytes("x.txt", b"abc", svc=svc)
    [row] = ingest_log.recent()
    assert row["outcome"] == "error" and "RuntimeError: awaria parsera" in row["error"]


def test_log_skips_corrupt_lines_and_survives_missing_file(log_file):
    assert ingest_log.recent() == []
    ingest_log.record({"filename": "ok.txt", "outcome": "indexed"})
    with log_file.open("a", encoding="utf-8") as f:
        f.write('{"urwany zapis\n')
    ingest_log.record({"filename": "drugi.txt", "outcome": "duplicate"})
    assert [r["filename"] for r in ingest_log.recent()] == ["drugi.txt", "ok.txt"]
    assert len(ingest_log.recent(limit=1)) == 1


# ---------------------------------------------------------------------------------------------------- kontrole dokumentu
def test_healthy_document_passes_all_checks(svc, log_file):
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    res = quality.check_document(svc, d["doc_id"])
    assert res["overall"] == "ok", [c for c in res["checks"] if c["status"] != "ok"]
    assert 0.92 <= by_name(res, "pokrycie tekstu")["ratio"] <= 1.6
    assert res["stats"]["chunks"] == d["chunks_indexed"]


def test_probe_finds_every_sampled_chunk(svc, log_file):
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    p = by_name(quality.check_document(svc, d["doc_id"], probe=True, probe_n=4), "probe")
    assert p["status"] == "ok" and p["rate"] == 1.0, p


def test_probe_detects_unsearchable_chunks(svc, log_file, monkeypatch):
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    # Embeddingi zwracają ten sam wektor dla każdego zapytania, a wektor rzadki jest pusty → chunki są w indeksie, ale nie do znalezienia.
    constant = svc.embedder.embed_query("zzz qqq")
    monkeypatch.setattr(svc.embedder, "embed_query", lambda q: constant)
    monkeypatch.setattr(quality, "sparse_vector", lambda text, query=False: ([], []))
    p = by_name(quality.check_document(svc, d["doc_id"], probe=True, probe_n=6), "probe")
    assert p["status"] in ("warn", "fail") and p["rate"] < 0.8


def test_detects_lost_index_points(svc, log_file):
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    svc.vectors.delete_doc(d["doc_id"])
    res = quality.check_document(svc, d["doc_id"])
    assert res["overall"] == "fail" and by_name(res, "indeks vs katalog")["status"] == "fail"


def test_detects_missing_table(svc, log_file):
    d = ingest_bytes("przestoje.csv", CSV, svc=svc)
    assert d["tables"] == 1 and quality.check_document(svc, d["doc_id"])["overall"] == "ok"
    svc.sql.delete_doc(d["doc_id"])
    res = quality.check_document(svc, d["doc_id"])
    assert by_name(res, "tabele")["status"] == "fail" and res["overall"] == "fail"


def test_detects_text_lost_between_parser_and_index(svc, log_file):
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    els = svc.ir.load_elements(d["doc_id"])
    extra = [Element(PARAGRAPH, "Zgubiony akapit " + " ".join(f"słowo{i}" for i in range(400)))]
    svc.ir.save(d["doc_id"], els + extra, None, svc.ir.load_meta(d["doc_id"]))      # IR ma więcej tekstu, niż trafiło do chunków
    c = by_name(quality.check_document(svc, d["doc_id"]), "pokrycie tekstu")
    assert c["status"] in ("warn", "fail") and c["ratio"] < 0.92 and "utrata" in c["detail"]


def test_detects_stale_version_flag_and_missing_ir(svc, log_file):
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    svc.vectors.set_current(d["doc_id"], False)       # katalog mówi „bieżąca”, indeks — „nieaktualna”
    svc.ir.delete(d["doc_id"])
    res = quality.check_document(svc, d["doc_id"])
    assert by_name(res, "flaga wersji")["status"] == "fail" and by_name(res, "IR (reindeks możliwy)")["status"] == "fail"


def test_heuristic_profile_and_parser_warnings_are_flagged(svc, log_file):
    svc.llm.available = False        # profil z heurystyki
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    res = quality.check_document(svc, d["doc_id"])
    assert by_name(res, "profil dokumentu")["status"] == "warn" and "heurystyki" in by_name(res, "profil dokumentu")["detail"]


def test_quarantined_document_fails_status_check(svc, log_file):
    with pytest.raises(IngestError):
        ingest_bytes("pusty.txt", b"", svc=svc)
    [doc] = [x for x in svc.catalog.list(current_only=False) if x["status"] == "quarantined"]
    res = quality.check_document(svc, doc["doc_id"])
    assert res["overall"] == "fail" and by_name(res, "status")["status"] == "fail"


def test_unknown_document_raises(svc):
    with pytest.raises(KeyError):
        quality.check_document(svc, "nie-ma")


# ---------------------------------------------------------------------------------------------------- statystyki zbiorcze
def test_collect_stats_aggregates_catalog_log_and_quality(svc, log_file):
    a = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    ingest_bytes("przestoje.csv", CSV, svc=svc)
    ingest_bytes("dzialy.md", distinct_text(), svc=svc)                 # duplikat
    with pytest.raises(IngestError):
        ingest_bytes("zdjecie.png", b"\x89PNG" + b"\0" * 20, svc=svc)
    svc.vectors.delete_doc(a["doc_id"])                                  # zepsuj jeden dokument
    s = quality.collect_stats(svc)
    assert s["documents"]["current"] == 2 and s["documents"]["tables"] == 1
    assert s["quality"] == {"ok": 1, "fail": 1} and s["quality_by_doc"][a["doc_id"]] == "fail"
    assert [x["filename"] for x in s["attention"]] == ["dzialy.md"] and "indeks vs katalog" in s["attention"][0]["issues"][0]
    assert s["attempts"]["by_outcome"] == {"indexed": 2, "duplicate": 1, "rejected": 1}
    assert s["timings_s"]["total_median"] >= 0 and "parsowanie" in s["timings_s"]["stage_median"]
    assert s["llm_tokens"]["calls"] >= 2 and s["by_archetype"] == {"instrukcja_sop": 2}
    assert "quality" not in quality.collect_stats(svc, with_checks=False)["quality"]            # bez sprawdzeń: pusty słownik
    assert quality.collect_stats(svc, with_checks=False)["attention"] == []


def test_embed_stats_in_manifest_are_per_document(svc, log_file):
    svc.embedder.stats["truncated"] = 7                    # „stare” skrócenia z wcześniejszych dokumentów
    d = ingest_bytes("dzialy.md", distinct_text(), svc=svc)
    assert d["manifest"]["embed"]["truncated"] == 0 and d["manifest"]["embed"]["requests"] >= 1


# ---------------------------------------------------------------------------------------------------- endpointy
@pytest.fixture
def client(svc, log_file, monkeypatch):
    monkeypatch.setattr(server, "_orch", AgentOrchestrator(svc))
    return TestClient(server.app)


def test_endpoints_stats_check_log_and_ui(client):
    ok = client.post("/ingest", files={"file": ("dzialy.md", distinct_text())})
    assert ok.status_code == 200
    doc_id = ok.json()["document"]["doc_id"]
    bad = client.post("/ingest", files={"file": ("stary.doc", b"\xd0\xcf\x11\xe0" + b"\0" * 40)})
    assert bad.status_code == 422

    s = client.get("/stats").json()
    assert s["documents"]["current"] == 1 and s["quality"] == {"ok": 1}
    assert s["attempts"]["by_outcome"] == {"indexed": 1, "rejected": 1}
    assert client.get("/stats", params={"checks": "false"}).json()["quality"] == {}

    chk = client.get(f"/documents/{doc_id}/check", params={"probe": "true", "probe_n": 3}).json()
    assert chk["overall"] == "ok" and any(c["name"] == "probe" for c in chk["checks"])
    assert client.get("/documents/nie-ma/check").status_code == 404

    log = client.get("/ingest/log").json()
    assert [r["outcome"] for r in log] == ["rejected", "indexed"]
    assert len(client.get("/ingest/log", params={"limit": 1}).json()) == 1

    page = client.get("/ui")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "Kontrola ingestu" in page.text and "/stats" in page.text and page.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------------------------------------------- dokumenty testowe
@pytest.fixture(scope="module")
def samples_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("samples")
    make_samples.write(d)
    return d


def test_sample_set_is_internally_consistent(samples_dir):
    import json
    exp = json.loads((samples_dir / "expected.json").read_text(encoding="utf-8"))
    for rel in exp["files"]:
        assert (samples_dir / rel).exists(), rel
    assert {q["file"] for q in exp["questions"]} <= set(exp["files"])
    assert (samples_dir / "README.md").read_text(encoding="utf-8").count("|") > 20


def test_sample_documents_meet_expectations_offline(svc, log_file, samples_dir):
    """Cały zestaw przez prawdziwy pipeline (parsery, chunker, magazyny) z atrapami modeli; pytania pomijamy — ich sprawdza
    `python -m evaluation.run_samples` na żywych modelach."""
    def ingest(name, data):
        try:
            return {"outcome": "indexed", "doc": ingest_bytes(name, data, svc=svc), "error": None}
        except IngestError as exc:
            return {"outcome": run_samples.classify(422, str(exc)), "error": str(exc), "doc": None}

    lines: list[str] = []
    report = run_samples.run(samples_dir, ingest, ask=None, offline=True, log=lines.append)
    assert report["failed"] == 0, "\n".join(lines)
    assert len(report["files"]) >= 15
    quarantined = [d for d in svc.catalog.list(current_only=False) if d["status"] == "quarantined"]
    assert len(quarantined) == 1                                       # pusty.txt; skan PDF jest sprawdzany tylko na żywo
    # wersjonowanie: v1 nieaktualna, v2 bieżąca, w indeksie tylko v2 widoczna dla wyszukiwania
    cenniki = [d for d in svc.catalog.list(current_only=False) if d["filename"] == "cennik.xlsx"]
    assert sorted((d["version"], d["is_current"]) for d in cenniki) == [(1, False), (2, True)]
    stats = quality.collect_stats(svc)
    assert stats["quality"].get("fail", 0) == 0, stats["attention"]


def test_runner_detects_wrong_expectations(svc, log_file, samples_dir):
    """Runner nie może być „zawsze zielony”: zły wynik musi dać niezerową liczbę błędów."""
    def ingest(name, data):
        return {"outcome": "rejected", "error": "wszystko odrzucone", "doc": None}
    report = run_samples.run(samples_dir, ingest, offline=True, log=lambda s: None)
    assert report["failed"] > 5

    def ask(q, doc_id):
        return "HAKER 3,20"
    def ingest_ok(name, data):
        return {"outcome": "indexed", "doc": {"doc_id": name, "chunks_indexed": 9, "tables": 9, "warnings": ["x"], "version": 2,
                                               "superseded": "poprzedni"}, "error": None}
    rep = run_samples.run(samples_dir, ingest_ok, ask=ask, offline=True, log=lambda s: None)
    bad = [q for q in rep["questions"] if not q["ok"]]
    assert any("HAKER" in p for q in bad for p in q["problems"])       # zakazany tekst wykryty
    assert any("odmówić" in p for q in bad for p in q["problems"])     # brak odmowy wykryty
