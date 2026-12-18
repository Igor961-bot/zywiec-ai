from dataclasses import replace

import pytest

from app.config import settings
from app.ingestion import enrich, pipeline
from app.ingestion.pipeline import IngestError, ingest_bytes
from app.llm_client import LLMError


def txt(version: str = "1") -> bytes:
    body = "\n\n".join(
        f"Turnusy rehabilitacyjne dla dzieci rolników trwają 21 dni. Akapit numer {i}, wersja {version}, opisuje organizację wyjazdów "
        f"w roku {1993 + i} oraz liczbę uczestników: {1000 + i * 37}. Każdy turnus obejmuje opiekę lekarską i zajęcia sportowe."
        for i in range(30))
    return f"# Instrukcja turnusów\n\n## Organizacja\n\n{body}".encode()


CSV = "Region;Sprzedaż\nŚląsk;1 234,5\nMałopolska;999\nPodkarpacie;500\n".encode("cp1250")


def test_ingest_text_document_end_to_end(svc):
    doc = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    assert doc["status"] == "indexed" and doc["chunks_indexed"] > 3 and doc["deduplicated"] is False
    assert svc.vectors.count(doc["doc_id"]) == doc["chunks_indexed"]
    row = svc.catalog.get(doc["doc_id"])
    assert row["archetype"] == "instrukcja_sop" and row["profile_source"] == "llm" and row["is_current"] and row["version"] == 1
    assert row["topics"] == ["produkcja"]                       # nieznany temat odfiltrowany ze słownika zamkniętego
    assert "nie_ma_takiego" in row["proposed_topics"]           # ...i trafia do kolejki propozycji
    assert {"parsowanie", "profil", "chunkowanie", "indeksowanie", "razem"} <= set(row["manifest"]["timings_s"])
    assert row["manifest"]["chunks"]["words_max"] <= 260


def test_reingesting_same_bytes_is_a_noop(svc):
    first = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    calls = svc.llm.usage["calls"]
    second = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    assert second["deduplicated"] is True and second["doc_id"] == first["doc_id"]
    assert svc.vectors.count() == first["chunks_indexed"] and svc.llm.usage["calls"] == calls


def test_new_version_supersedes_old_without_touching_embeddings(svc):
    v1 = ingest_bytes("instrukcja.txt", txt("1"), svc=svc)
    v2 = ingest_bytes("instrukcja.txt", txt("2"), svc=svc)
    assert v2["version"] == 2 and v2["superseded"] == v1["doc_id"]
    assert svc.catalog.get(v1["doc_id"])["is_current"] is False
    hits = svc.vectors.search(svc.embedder.embed_query("turnusy"), ([], []), k=50)
    assert {h.chunk.doc_id for h in hits} == {v2["doc_id"]}   # stara wersja niewidoczna dla wyszukiwania
    assert svc.vectors.count(v1["doc_id"]) > 0                 # ...ale nie skasowana (historia)


def test_csv_goes_to_numeric_store_and_leaves_a_card_in_vectors(svc):
    doc = ingest_bytes("sprzedaz.csv", CSV, svc=svc)
    assert doc["tables"] == 1 and doc["archetype"] in ("tabela_dane", "instrukcja_sop")
    (t,) = svc.sql.tables_for(doc["doc_id"])
    assert t["n_rows"] == 3
    kinds = {c.kind for c in svc.vectors.doc_chunks(doc["doc_id"])}
    assert kinds == {"table"}
    cols, rows = svc.sql.query(doc["doc_id"], f'SELECT SUM(sprzedaz) FROM {t["table_id"]}')
    assert rows == [[2733.5]]


@pytest.mark.parametrize("name,data", [("virus.exe", b"MZ..."), ("fake.pdf", b"<html>nie pdf</html>"), ("a.docx", b"nie zip")])
def test_unsupported_or_spoofed_files_are_rejected_with_message(svc, name, data):
    with pytest.raises(IngestError):
        ingest_bytes(name, data, svc=svc)
    assert svc.vectors.count() == 0


def test_empty_document_is_quarantined_not_silently_indexed(svc):
    with pytest.raises(IngestError, match="Kwarantanna"):
        ingest_bytes("pusty.txt", b"   \n\n  ", svc=svc)
    assert [d["status"] for d in svc.catalog.list(current_only=False)] == ["quarantined"]
    assert svc.catalog.by_sha(__import__("hashlib").sha256(b"   \n\n  ").hexdigest()) is None  # nie liczy się jako zaindeksowany


def test_oversized_upload_is_rejected(svc, monkeypatch):
    monkeypatch.setattr(pipeline, "settings", replace(settings, max_upload_mb=0))
    with pytest.raises(IngestError, match="limit"):
        ingest_bytes("a.txt", b"x" * 10, svc=svc)


def test_llm_outage_degrades_gracefully(svc, monkeypatch):
    def boom(*a, **k):
        raise LLMError("LLM leży")

    monkeypatch.setattr(svc.llm, "chat_json", boom)
    doc = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    assert doc["status"] == "indexed" and svc.catalog.get(doc["doc_id"])["profile_source"] == "heuristic"


def test_enrichment_adds_propositions_and_questions_to_index_text_only(svc, monkeypatch):
    monkeypatch.setattr(enrich, "settings", replace(settings, enrich_mode="all"))
    doc = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    chunks = svc.vectors.doc_chunks(doc["doc_id"])
    assert all(c.propositions == ["Teza testowa."] and c.questions == ["Pytanie testowe?"] for c in chunks)
    assert all("Teza testowa." in c.index_text for c in chunks)
    assert all("Teza testowa." not in c.text for c in chunks)       # użytkownik dostaje oryginał (index ≠ storage)
    assert doc["manifest"]["enrich"]["enriched"] == len(chunks)


def test_enrichment_failures_are_counted_not_fatal(svc, monkeypatch):
    monkeypatch.setattr(enrich, "settings", replace(settings, enrich_mode="all"))
    real = svc.llm.chat_json

    def flaky(messages, schema, **kw):
        if "propositions" in schema["properties"]:
            raise LLMError("timeout")
        return real(messages, schema, **kw)

    monkeypatch.setattr(svc.llm, "chat_json", flaky)
    doc = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    assert doc["status"] == "indexed" and doc["manifest"]["enrich"]["failed"] == doc["chunks_indexed"]
    assert any("Wzbogacanie nie powiodło się" in w for w in doc["warnings"])


def test_parse_checkpoint_survives_a_failure_in_a_later_stage(svc, monkeypatch):
    from app.ingestion import extractor

    parses = []
    real_extract = extractor.extract
    monkeypatch.setattr(extractor, "extract", lambda *a, **k: parses.append(1) or real_extract(*a, **k))
    real_embed = svc.embedder.embed_passages

    def boom(texts):
        raise LLMError("embeddingi padły")

    monkeypatch.setattr(svc.embedder, "embed_passages", boom)
    with pytest.raises(LLMError):
        ingest_bytes("instrukcja.txt", txt(), svc=svc)
    assert svc.catalog.list(current_only=False) == []           # nieudany ingest nie zostawia „połowicznego" dokumentu
    monkeypatch.setattr(svc.embedder, "embed_passages", real_embed)
    doc = ingest_bytes("instrukcja.txt", txt(), svc=svc)         # ponowienie: bez ponownego parsowania
    assert doc["status"] == "indexed" and len(parses) == 1


def test_changed_parser_configuration_invalidates_checkpoint(svc, monkeypatch):
    from app.ingestion import extractor

    parses = []
    real_extract = extractor.extract
    monkeypatch.setattr(extractor, "extract", lambda *a, **k: parses.append(1) or real_extract(*a, **k))
    ingest_bytes("instrukcja.txt", txt(), svc=svc)
    svc.catalog.delete(svc.catalog.list(current_only=False)[0]["doc_id"])   # wymuś ponowny ingest
    monkeypatch.setattr(extractor, "parser_key", lambda: "inny-parser")
    ingest_bytes("instrukcja.txt", txt(), svc=svc)
    assert len(parses) == 2


def test_reindex_rebuilds_same_chunk_ids_from_ir(svc):
    doc = ingest_bytes("instrukcja.txt", txt(), svc=svc)
    before = [c.chunk_id for c in svc.vectors.doc_chunks(doc["doc_id"])]
    pipeline.reindex(doc["doc_id"], svc=svc)
    assert [c.chunk_id for c in svc.vectors.doc_chunks(doc["doc_id"])] == before


def test_delete_removes_document_from_every_store(svc):
    doc = ingest_bytes("sprzedaz.csv", CSV, svc=svc)
    assert pipeline.delete_document(doc["doc_id"], svc=svc) is True
    assert svc.vectors.count() == 0 and svc.sql.tables_for(doc["doc_id"]) == [] and svc.catalog.get(doc["doc_id"]) is None
    with pytest.raises(FileNotFoundError):
        svc.ir.load_elements(doc["doc_id"])


@pytest.mark.parametrize("name", ['<img src=x onerror="a">.md', 'raport: Q3 "final" | v2?.md', "a\\b/c.md", "x" * 300 + ".md", "ęśąćż łódź.md"])
def test_filenames_illegal_on_disk_do_not_break_ingest(svc, name):
    """Nazwa pliku pochodzi od użytkownika. Znaki niedozwolone w systemie plików (Windows) dawały błąd 500 przy zapisie oryginału."""
    d = ingest_bytes(name, txt(), svc=svc)
    assert d["status"] == "indexed" and d["chunks_indexed"] > 3
    assert svc.catalog.get(d["doc_id"])["filename"] == pipeline.Path(name).name       # w katalogu zostaje prawdziwa nazwa
    assert svc.ir.load_elements(d["doc_id"])


def test_disk_name_is_safe_and_keeps_extension():
    from app.store.ir_store import disk_name
    assert disk_name('a<b>:"c|d?e*.xlsx') == "a_b___c_d_e_.xlsx"
    assert disk_name("..\\..\\etc\\passwd") == "passwd" and disk_name("") == "dokument" and disk_name("  ..  ") == "dokument"
    long = disk_name("x" * 400 + ".docx")
    assert len(long) <= 150 and long.endswith(".docx")


def test_table_only_document_gets_table_preview_in_profile_prompt(svc):
    """Regresja: dokument złożony z samych tabel (arkusz, CSV) trafiał do profilera jako pusty blok — model pisał
    „dokument nie zawiera treści”, a tematy zgadywał. Podgląd tabel musi być w prompcie."""
    ingest_bytes("przestoje.csv", "Linia;Przestój [min]\nL1;10\nL2;20\nL3;30\nL4;40\n".encode("cp1250"), svc=svc)
    prompt = next(c["messages"][-1]["content"] for c in svc.llm.calls if c["kind"] == "json" and "archetype" in c["props"])
    assert "Podgląd tabel dokumentu" in prompt and "| Linia | Przestój [min] |" in prompt and "| L2 | 20 |" in prompt


def test_table_preview_is_bounded_and_skips_text_documents():
    from app.ingestion.archetype import _table_preview
    from app.models import PARAGRAPH, TABLE, Element
    big = Element(TABLE, "\n".join(f"| wiersz {i} | " + "słowo " * 30 + "|" for i in range(50)), meta={"title": "Duża"})
    assert _table_preview([Element(PARAGRAPH, "tylko tekst")]) == ""
    out = _table_preview([big] * 10)
    assert out.count("Tabela") <= 6 and len(out.splitlines()) <= 6 * 8 and out.startswith("Tabela „Duża”:")


def test_heuristic_profile_treats_tables_with_footnotes_as_data():
    from app.ingestion.archetype import heuristic_profile
    from app.models import SMALL, TABLE, Element
    assert heuristic_profile([Element(TABLE, "| a |"), Element(SMALL, "Źródło: x")], "r.xlsx").archetype == "tabela_dane"
