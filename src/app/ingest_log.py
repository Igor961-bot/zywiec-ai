"""Dziennik prób wgrania: KAŻDA próba zostawia wpis — także odrzucona, zdublowana, uszkodzona czy w kwarantannie.

Katalog dokumentów pamięta tylko to, co weszło do systemu. Odrzucone pliki (zły format, uszkodzony plik, skan bez OCR)
znikałyby bez śladu, a to z nich widać, czego użytkownicy próbują i gdzie parser zawodzi.

Format: JSONL w DATA_DIR (jedna linia = jedna próba). W demie wystarcza; w produkcji to tabela w bazie albo strumień
zdarzeń do systemu logów (patrz README, „Kontrola ingestu")."""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Any

from .config import settings

_lock = threading.Lock()


def _path() -> Path:
    return settings.data_dir / "ingest_log.jsonl"


def record(entry: dict[str, Any]) -> None:
    """Dopisuje wpis. Awaria dziennika nie może wywrócić ingestu, więc błędy zapisu tylko ignorujemy."""
    entry = {"ts": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **entry}
    try:
        p = _path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with _lock, p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def recent(limit: int = 100) -> list[dict[str, Any]]:
    """Ostatnie próby, od najnowszej. Uszkodzona linia (np. urwany zapis) nie psuje reszty."""
    p = _path()
    if not p.exists():
        return []
    with _lock:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-max(1, limit):]
    out = []
    for ln in reversed(lines):
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out
