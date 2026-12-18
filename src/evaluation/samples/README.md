# Dokumenty testowe loadera

Wygenerowane przez `python -m evaluation.make_samples`; nie edytuj ręcznie. Oczekiwania i pytania są w `expected.json`.

- `ok/` — muszą się zaindeksować; `problemy/` — odrzucenie, kwarantanna albo ostrzeżenie; `wersje/` — ta sama nazwa pliku, wgrywana po kolei v1, v2.
- Kontrola na żywych modelach: `python -m evaluation.run_samples --api http://127.0.0.1:8010`.
- Kontrola offline (w CI): `pytest tests/test_samples.py`.

| Plik | Wynik | Dodatkowe oczekiwania |
|---|---|---|
| `ok/instrukcja_mycia_CIP.docx` | indexed | min_chunks=2, tables=1 |
| `ok/procedura_BHP.md` | indexed | min_chunks=1, tables=0 |
| `ok/regulamin_rezerwacji.txt` | indexed | min_chunks=1, tables=0 |
| `ok/prezentacja_wyniki_Q3.pptx` | indexed | min_chunks=2, tables=1 |
| `ok/sprzedaz_regiony.xlsx` | indexed | min_chunks=1, tables=1 |
| `ok/raport_messy.xlsx` | indexed | min_chunks=2, tables=2, warnings_min=1 |
| `ok/przestoje_linii.csv` | indexed | min_chunks=1, tables=1 |
| `ok/cennik_produktow.html` | indexed | min_chunks=2, tables=1 |
| `ok/instrukcja_BHP.pdf` | indexed | min_chunks=1 |
| `problemy/skan_bez_tekstu.pdf` | quarantined | error_contains=Kwarantanna |
| `problemy/pusty.txt` | quarantined | error_contains=Kwarantanna |
| `problemy/uszkodzony.docx` | rejected |  |
| `problemy/stary_format.doc` | rejected | error_contains=Nieobsługiwany format |
| `problemy/zdjecie.png` | rejected | error_contains=Nieobsługiwany format |
| `problemy/kolumna_z_bledem.csv` | indexed | tables=1, warnings_min=1 |
| `problemy/zlosliwy_prompt_injection.md` | indexed | min_chunks=1 |
| `wersje/v1/cennik.xlsx` | indexed | version=1 |
| `wersje/v2/cennik.xlsx` | indexed | version=2, superseded_by_previous=True |
