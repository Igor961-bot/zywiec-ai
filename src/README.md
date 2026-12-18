# Żywiec Document Loader — demo

Uniwersalny loader dokumentów (PDF, DOCX, PPTX, HTML, XLSX, CSV, TXT/MD) → baza wektorowa z chunkowaniem
dostosowanym do gęstości informacji → RAG z cytowaniem źródeł. Obrazy są na razie pomijane (brak endpointu VLM).

## Architektura (15 bloków z diagramu)

| # | Blok | Realizacja | Plik |
|---|------|-----------|------|
| 1 | Wejście / walidacja | limit rozmiaru, sha256 (dedup), walidacja sygnatury pliku (magic bytes) | `ingestion/extractor.py::sniff`, `pipeline.py` |
| 2 | Parsowanie → IR | Docling (PDF/DOCX/PPTX/HTML), `python-calamine` (XLSX), `csv` + charset-normalizer | `ingestion/extractor.py`, `ingestion/tabular.py` |
| 3 | Profil dokumentu | Qwen + `guided_json`, zamknięty słownik tematów (`vocab.yaml`), fallback heurystyczny | `ingestion/archetype.py` |
| 4 | Wzbogacanie | Qwen: tezy, pytania, salience (tylko archetypy „distill”), cache | `ingestion/enrich.py` |
| 5 | Chunkowanie | własne, adaptacyjne (gęstość → rozmiar i overlap), limit 512 tokenów e5 | `ingestion/chunker.py` |
| 6 | Embeddingi | e5 (gęste) + własny sparse (stemmer prefiksowy, hash) | `embeddings.py`, `text_utils.py` |
| 7 | Magazyn IR | system plików (`data/ir`, `data/raw`); docelowo MinIO | `store/ir_store.py` |
| 8 | Katalog | SQLAlchemy (SQLite → PostgreSQL), wersje, `is_current` | `store/catalog.py` |
| 9 | Wektory | Qdrant (embedded lub serwer), named vectors `dense` + `sparse`, RRF | `store/vector_store.py` |
| 10 | Liczby | DuckDB + strażnik AST (sqlglot): jeden SELECT, biała lista tabel | `store/sql_store.py` |
| 11 | Agent | router intencji → hybryda → reranker → odpowiedź z cytatami, próg odmowy | `agent/orchestrator.py`, `rerank.py` |
| 12 | Front | Django (`portal/`) → FastAPI (`server.py`) | `portal/views.py`, `server.py` |
| 13 | Modele | klient LLM/embeddingów/rerankera, retry, współbieżność, cache | `llm_client.py`, `embeddings.py`, `rerank.py` |
| 14 | Ewaluacja | zestaw wzorcowy, hit@k / MRR, bramka CI | `evaluation/run_eval.py` |
| 15 | Obserwowalność | manifest per dokument (czasy etapów, zużycie LLM, ostrzeżenia), logi | `catalog.manifest`, `pipeline.py` |

Zasady: *index ≠ storage* (indeksujemy skondensowany tekst, użytkownik dostaje oryginał); baza wektorowa jest
pochodna i odbudowywalna z IR (`reindex`); chunk ID są deterministyczne; ingest jest idempotentny; treść dokumentu
jest traktowana jako dane, nie polecenia; przy niskiej pewności rerankera system odmawia zamiast zgadywać.

## Uruchomienie

```powershell
cd src
python -m venv venv ; venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # uzupełnij adresy LLM / embeddingów / rerankera
```

**Tryb docelowy — jeden proces backendu jako jedyny właściciel Qdrant (embedded jest jednoprocesowy):**

```powershell
venv\Scripts\python -m uvicorn app.server:app --port 8010
venv\Scripts\python manage.py runserver        # w drugim oknie; front woła backend po HTTP
```

Gdy backend nie działa, Django przechodzi na przetwarzanie w procesie (bez cichych atrap — błędy są pokazywane).
**Nie uruchamiaj naraz backendu i CLI na tym samym `data/qdrant`** — albo ustaw `QDRANT_URL` na serwer Qdrant.

**CLI:**

```powershell
venv\Scripts\python -m app.cli ingest C:\ścieżka\plik.pdf
venv\Scripts\python -m app.cli search "pytanie" --doc <doc_id>
venv\Scripts\python -m app.cli ask "pytanie" --doc <doc_id>
venv\Scripts\python -m app.cli docs | reindex <doc_id> | delete <doc_id>
```

## Konfiguracja (`.env`, patrz `.env.example`)

Najważniejsze: `LLM_BASE_URL`/`LLM_MODEL`, `EMBED_BASE_URL`/`EMBED_MODEL`, `RERANK_URL`, `QDRANT_URL` (puste = embedded),
`PARSER_OCR` (wymaga Tesseract), `ENRICH_MODE` (`off|auto|all`), `CHUNK_MIN_WORDS`/`CHUNK_MAX_WORDS`,
`EMBED_MAX_TOKENS` (512), `EMBED_BATCH` (8; mała partia, bo GPU z e5 jest współdzielone), `RERANK_MIN_SCORE` (próg odmowy, 0,2 —
skalibrowany na jednym dokumencie, patrz „Znane ograniczenia").
Uwaga: prefiks `DOCLING_*` jest zarezerwowany przez bibliotekę Docling — własne zmienne parsera mają prefiks `PARSER_*`.

## Testy

```powershell
venv\Scripts\python -m pytest tests -q                       # jednostkowe + integracyjne, offline (atrapy modeli)
venv\Scripts\python -m evaluation.run_eval evaluation\golden_krus.jsonl --doc <doc_id> --min-hit 0.8   # na prawdziwych endpointach
```

Testy offline używają prawdziwych magazynów (SQLite, DuckDB, Qdrant w pamięci) i atrap tylko dla LLM, embeddingów
i rerankera — sprawdzają własny kod, nie mocki. Pokrycie: normalizacja i stemmer, parsery tabel i układ arkuszy, strażnik SQL
(w tym ataki), chunker (determinizm, limity tokenów, atomowość list, sklejanie ostrzeżeń), magazyn wektorowy
(filtry, wersje, idempotencja), pipeline (dedup, wersjonowanie, kwarantanna, awarie LLM, punkt kontrolny parsowania,
reindex, usuwanie), orchestrator (kontrakt cytowań dla frontu, odmowa, izolacja dokumentów, wstrzyknięcia w źródłach,
SQL z poprawką po odrzuconym zapytaniu i bez zmyślania, gdy tabele nie mają odpowiedzi, historia sesji).

## Arkusze i tabele

Parser (`ingestion/sheet_layout.py`, `ingestion/values.py`) radzi sobie z tytułem nad nagłówkiem, kilkoma tabelami
w arkuszu, nagłówkiem w dwóch wierszach, scalonymi etykietami, przypisami i znacznikami braku danych (`-`, `x`, `b.d.`).
Kody z zerami wiodącymi zostają tekstem, procenty dostają `[%]` w nazwie kolumny.

Zasada: kolumna jest liczbowa tylko wtedy, gdy każdą wartość da się odczytać jednoznacznie. W razie wątpliwości
(np. `1.234` w CSV rozdzielanym średnikiem) zostaje tekstem, a dokument dostaje ostrzeżenie.

Czego parser nie rozpozna:

- wiersze „Razem”/„Ogółem” są zwykłymi wierszami, więc suma po kolumnie policzy je drugi raz;
- dwie tabele jedna pod drugą bez pustego wiersza to jedna tabela;
- dwie tabele obok siebie o tej samej liczbie wierszy zostają jedną szeroką tabelą (wartości są poprawne);
- dwie tabele tekstowe o tych samych kolumnach, rozdzielone pustym wierszem, zostaną sklejone (z ostrzeżeniem).

Arkusz wgrany starszą wersją parsera trzeba usunąć i wgrać ponownie (`reindex` nie parsuje pliku od nowa).

## Pytania liczbowe

Próg rerankera słabo działa dla agregacji („ile razy…” nie pasuje tekstowo do żadnej tabeli), więc dla intencji
`liczby` agent i tak próbuje SQL. Model musi najpierw ocenić, czy tabele zawierają to, o co chodzi (`answerable`);
jeśli nie, albo wynik jest pusty, odpowiedzią pozostaje „brak informacji”. Po agregacji surowe wiersze tabeli nie trafiają
do odpowiedzi — model przeliczał je sam i się mylił. Próbowane są tabele najwyżej 3 dokumentów spośród kandydatów
wyszukiwania (do 40 fragmentów); przy dużym zbiorze właściwa tabela może się wśród nich nie znaleźć.

## Kontrola ingestu

„Przebieg bez wyjątku" nie znaczy „dokument wszedł w całości i da się go znaleźć". Są trzy warstwy kontroli:

| Warstwa | Gdzie | Co sprawdza |
|---|---|---|
| Dziennik prób | `app/ingest_log.py` → `DATA_DIR/ingest_log.jsonl`, `GET /ingest/log` | Każda próba wgrania, także odrzucona (zły format, uszkodzony plik), zdublowana i zakończona błędem — czego nie widać w katalogu dokumentów. |
| Kontrole dokumentu | `app/quality.py`, `GET /documents/{id}/check` | Spójność magazynów (chunki w katalogu = w indeksie, tabele w katalogu = w bazie liczbowej, flaga wersji, IR do reindeksu), **pokrycie tekstu** (słowa w chunkach / słowa w IR — wykrywa utratę treści), rozmiary i duplikaty chunków, źródło profilu (LLM / heurystyka), ostrzeżenia parsera. Opcja `?probe=true` pyta o pierwsze zdanie kilku chunków i sprawdza, czy wracają w top-3 (wyłapuje „zaindeksowane, ale niewyszukiwalne"). |
| Statystyki | `GET /stats`, strona `GET /ui` | Liczby zbiorcze, wydajność etapów (mediana i p95), zużycie tokenów, lista „wymaga uwagi", dziennik prób. Panel pozwala też wgrać pliki, obejrzeć szczegóły, zreindeksować i usunąć dokument. |

Dokumenty testowe generuje `python -m evaluation.make_samples` do `evaluation/samples/` (`ok/`, `problemy/`, `wersje/`; opis i oczekiwania
w `samples/README.md` i `expected.json`). Wynik porównuje runner:

```powershell
venv\Scripts\python -m evaluation.run_samples --api http://127.0.0.1:8010   # żywe modele, przez HTTP (jak front); kod wyjścia ≠ 0 przy rozjeździe
venv\Scripts\python -m evaluation.run_samples --no-questions               # tylko ingest, w procesie, bez kosztu LLM
```

Ten sam zestaw (bez pytań i bez skanu PDF, który wymaga modeli Docling) przechodzi w testach offline
(`tests/test_quality.py::test_sample_documents_meet_expectations_offline`), więc zmiana parsera lub chunkera, która psuje któryś z plików,
wychodzi w CI.
PDF z warstwą tekstową jest generowany lokalnie (osadza czcionkę systemową) i nie jest w repozytorium.

Ograniczenia: `/stats` z kontrolami czyta wszystkie chunki z indeksu, więc przy tysiącach dokumentów trzeba liczyć je po ingeście
i zapisywać w manifeście (`?checks=false` jest tanie); dziennik to plik JSONL jednego procesu; panel nie ma uwierzytelniania.

## Znane ograniczenia

- `/ui` i endpointy `DELETE`/`reindex` nie mają uwierzytelniania — przed wystawieniem poza sieć deweloperską trzeba je zamknąć za logowaniem.
- Obrazy pomijane (brak VLM); OCR skanów wymaga zainstalowanego Tesseract (`PARSER_OCR=true`).
- Infografiki i osie czasu w PDF wychodzą z Docling jako pourywane nagłówki.
- Ingest jest synchroniczny (duże PDF-y: minuty; pierwsze uruchomienie pobiera modele Docling z HuggingFace).
- Qdrant embedded = jeden proces; do pracy równoległej użyj serwera Qdrant.
- ACL (uprawnienia do dokumentów) nie jest zaimplementowane po stronie backendu.
- Próg `RERANK_MIN_SCORE=0.2` skalibrowano na jednym dokumencie (KRUS: 11 pytań z odpowiedzią ≥ 0,82; pytania bliskie tematycznie
  bez odpowiedzi ≤ 0,06). Przy innych typach dokumentów (instrukcje, umowy) trzeba go zweryfikować na ich zestawie wzorcowym.
- Serwer LLM ignoruje `guided_json`; wymuszanie schematu działa przez `response_format=json_schema` (sprawdzone testem egzekwowania).
- Część chunków (ok. 6% w KRUS) przekracza 512 tokenów e5 przy szacunku 1,9 tokenu/słowo i jest skracana przy embeddingu
  (sparse nadal widzi cały tekst); do poprawy przez liczenie tokenów prawdziwym tokenizerem.
