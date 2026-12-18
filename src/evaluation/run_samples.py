"""Przepuszcza dokumenty testowe (evaluation/samples) przez loader i porównuje wynik z oczekiwaniami z expected.json.

  python -m evaluation.run_samples --api http://127.0.0.1:8010      # przez HTTP: dokładnie to, co robi front
  python -m evaluation.run_samples                                  # w procesie, na świeżym katalogu danych, modele z .env
  python -m evaluation.run_samples --api URL --no-questions         # tylko ingest, bez pytań (bez kosztu LLM)

Najpierw wgrywa pliki (ok → problemy → wersje v1 → v2), potem powtarza wgranie jednego pliku (musi wyjść „duplikat"),
na końcu zadaje pytania ze znanymi odpowiedziami i sprawdza, czy odpowiedź zawiera oczekiwane fakty (i nie zawiera zakazanych).
Kod wyjścia ≠ 0, gdy cokolwiek się nie zgadza — nadaje się do CI.

Rdzeń `run()` przyjmuje funkcje `ingest` i `ask`, więc ten sam kod obsługuje HTTP, proces lokalny i test offline z atrapami."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

SAMPLES = Path(__file__).parent / "samples"
NO_ANSWER_MARK = "Nie znalazłem w dokumentach"  # = NO_ANSWER z orkiestratora
DUPLICATE_PROBE = "ok/procedura_BHP.md"

Ingest = Callable[[str, bytes], dict[str, Any]]   # (nazwa, bajty) → {"outcome", "doc", "error"}
Ask = Callable[[str, str], str]                   # (pytanie, doc_id) → odpowiedź


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).lower()


def _has(answer: str, want: str) -> bool:
    """`want` może zawierać alternatywy po „|” (np. „3,90|3.9” — zapis polski i angielski)."""
    a = _norm(answer)
    return any(_norm(alt) in a for alt in want.split("|"))


def _refused(answer: str) -> bool:
    a = _norm(answer)
    return _norm(NO_ANSWER_MARK) in a or bool(re.search(r"\bnie (ma|zawiera|podano|wynika|wskazano|znaleziono)\b", a))


def classify(status: int, detail: str = "") -> str:
    """Wynik próby wgrania wg kodu HTTP — te same kategorie, co w dzienniku prób (`ingest_log`)."""
    if status == 200:
        return "indexed"
    if status == 422:
        return "quarantined" if detail.startswith("Kwarantanna") else "rejected"
    return "error"


def _check_file(rel: str, exp: dict[str, Any], res: dict[str, Any], prev: dict[str, Any] | None) -> list[str]:
    problems = []
    if res["outcome"] != exp["outcome"]:
        problems.append(f"wynik „{res['outcome']}”, oczekiwano „{exp['outcome']}” ({(res.get('error') or '')[:120]})")
        return problems
    doc = res.get("doc") or {}
    if "min_chunks" in exp and doc.get("chunks_indexed", 0) < exp["min_chunks"]:
        problems.append(f"chunków {doc.get('chunks_indexed', 0)}, oczekiwano ≥ {exp['min_chunks']}")
    if exp.get("tables") and doc.get("tables", 0) < exp["tables"]:
        problems.append(f"tabel {doc.get('tables', 0)}, oczekiwano ≥ {exp['tables']}")
    if len(doc.get("warnings", [])) < exp.get("warnings_min", 0):
        problems.append(f"ostrzeżeń {len(doc.get('warnings', []))}, oczekiwano ≥ {exp['warnings_min']} (parser nie zauważył problemu)")
    if "version" in exp and doc.get("version") != exp["version"]:
        problems.append(f"wersja {doc.get('version')}, oczekiwano {exp['version']}")
    if exp.get("superseded_by_previous") and not (prev and doc.get("superseded") == prev["doc"]["doc_id"]):
        problems.append("nowa wersja nie zastąpiła poprzedniej")
    if exp.get("error_contains") and exp["error_contains"] not in (res.get("error") or ""):
        problems.append(f"komunikat nie zawiera „{exp['error_contains']}”: {(res.get('error') or '')[:120]}")
    return problems


def run(samples: Path, ingest: Ingest, ask: Ask | None = None, offline: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Zwraca raport {"files": [...], "questions": [...], "failed": int}. `offline=True` pomija pliki wymagające prawdziwych modeli."""
    expected = json.loads((samples / "expected.json").read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {"files": [], "questions": [], "failed": 0}

    def record(kind: str, name: str, problems: list[str], extra: str = "") -> None:
        report[kind].append({"name": name, "ok": not problems, "problems": problems, "info": extra})
        report["failed"] += bool(problems)
        log(f"  {'✓' if not problems else '✗'} {name}" + (f"  [{extra}]" if extra else "") + "".join(f"\n      ✗ {p}" for p in problems))

    log("== Wgrywanie ==")
    order = sorted(expected["files"], key=lambda r: (["ok", "problemy", "wersje"].index(r.split("/")[0]), r))
    prev: dict[str, Any] | None = None
    for rel in order:
        exp = expected["files"][rel]
        if offline and not exp.get("offline", True):
            log(f"  – {rel}  [pominięto offline]")
            continue
        path = samples / rel
        if not path.exists():
            if exp.get("optional"):
                log(f"  – {rel}  [brak pliku — opcjonalny]")
                continue
            record("files", rel, ["brak pliku (uruchom: python -m evaluation.make_samples)"])
            continue
        res = ingest(path.name, path.read_bytes())
        results[rel] = res
        doc = res.get("doc") or {}
        info = f"{res['outcome']}, chunków={doc.get('chunks_indexed', '-')}, tabel={doc.get('tables', '-')}, ostrz.={len(doc.get('warnings', []))}"
        record("files", rel, _check_file(rel, exp, res, prev if exp.get("superseded_by_previous") else None), info)
        if rel.startswith("wersje/") and res.get("doc"):
            prev = res

    if DUPLICATE_PROBE in results and results[DUPLICATE_PROBE]["outcome"] == "indexed":
        again = ingest(Path(DUPLICATE_PROBE).name, (samples / DUPLICATE_PROBE).read_bytes())
        d = again.get("doc") or {}
        probs = [] if d.get("deduplicated") and d.get("doc_id") == results[DUPLICATE_PROBE]["doc"]["doc_id"] else [
            "ponowne wgranie tego samego pliku nie zostało rozpoznane jako duplikat"]
        record("files", f"{DUPLICATE_PROBE} (ponownie)", probs, "duplikat" if not probs else again["outcome"])

    if ask is not None and expected["questions"]:
        log("== Pytania ==")
        for q in expected["questions"]:
            res = results.get(q["file"])
            if res is None or not res.get("doc"):
                continue
            try:
                answer = ask(q["q"], res["doc"]["doc_id"])
            except Exception as exc:  # noqa: BLE001 - błąd jednego pytania nie przerywa przebiegu
                record("questions", q["q"], [f"błąd zapytania: {exc}"])
                continue
            probs = []
            if q.get("refuse"):
                if not _refused(answer):
                    probs.append("powinien odmówić odpowiedzi, a odpowiedział")
            else:
                probs += [f"brak „{w}” w odpowiedzi" for w in q.get("all_of", []) if not _has(answer, w)]
                probs += [f"w odpowiedzi jest zakazane „{w}”" for w in q.get("forbid", []) if _has(answer, w)]
            record("questions", q["q"], probs, answer.replace("\n", " ")[:110] if probs else "")
    total = len(report["files"]) + len(report["questions"])
    log(f"\nWynik: {total - report['failed']}/{total} zgodnych z oczekiwaniami")
    return report


# ---------------------------------------------------------------------------------------------------- tryby uruchomienia
def _api_runner(base: str) -> tuple[Ingest, Ask]:
    import httpx

    base = base.rstrip("/")
    client = httpx.Client(timeout=900)

    def ingest(name: str, data: bytes) -> dict[str, Any]:
        r = client.post(f"{base}/ingest", files={"file": (name, data)})
        detail = ""
        if r.status_code != 200:
            try:
                d = r.json().get("detail", r.text)
                detail = d if isinstance(d, str) else json.dumps(d, ensure_ascii=False)
            except ValueError:
                detail = r.text
        return {"outcome": classify(r.status_code, detail), "error": detail or None,
                "doc": r.json()["document"] if r.status_code == 200 else None}

    def ask(question: str, doc_id: str) -> str:
        r = client.post(f"{base}/ask", json={"question": question, "doc_id": doc_id})
        r.raise_for_status()
        return r.json()["answer"]

    return ingest, ask


def _local_runner(data_dir: str) -> tuple[Ingest, Ask]:
    import os

    os.environ["DATA_DIR"] = data_dir  # przed importem app.config
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.agent.orchestrator import AgentOrchestrator
    from app.ingestion import pipeline

    orch = AgentOrchestrator()

    def ingest(name: str, data: bytes) -> dict[str, Any]:
        try:
            return {"outcome": "indexed", "doc": pipeline.ingest_bytes(name, data), "error": None}
        except pipeline.IngestError as exc:
            return {"outcome": classify(422, str(exc)), "error": str(exc), "doc": None}
        except Exception as exc:  # noqa: BLE001
            return {"outcome": "error", "error": f"{type(exc).__name__}: {exc}", "doc": None}

    def ask(question: str, doc_id: str) -> str:
        return orch.ask(question=question, session_id="", doc_id=doc_id)["answer"]

    return ingest, ask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--api", help="adres działającego serwera, np. http://127.0.0.1:8010 (domyślnie: w procesie)")
    ap.add_argument("--samples", type=Path, default=SAMPLES)
    ap.add_argument("--no-questions", action="store_true", help="tylko ingest")
    ap.add_argument("--json", type=Path, help="zapisz raport do pliku")
    args = ap.parse_args()
    if not (args.samples / "expected.json").exists():
        from . import make_samples
        make_samples.write(args.samples)
    if args.api:
        ingest, ask = _api_runner(args.api)
    else:
        tmp = tempfile.mkdtemp(prefix="zdl_samples_")
        print(f"(w procesie, dane tymczasowe: {tmp})")
        ingest, ask = _local_runner(tmp)
    report = run(args.samples, ingest, None if args.no_questions else ask)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
