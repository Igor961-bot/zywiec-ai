"""Prosty, trwały cache klucz-wartość w SQLite (wyniki LLM i embeddingi).

Dzięki niemu ponowne przetwarzanie tego samego dokumentu (reindeks, zmiana chunkera, powtórzony test)
nie kosztuje wywołań modeli: klucz zawiera pełny payload (model + prompt + tekst)."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path


class KVCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v BLOB NOT NULL, ts REAL NOT NULL)")
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k = ?", (key,)).fetchone()
        return bytes(row[0]) if row else None

    def get_many(self, keys: list[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                q = ",".join("?" * len(part))
                for k, v in self._db.execute(f"SELECT k, v FROM kv WHERE k IN ({q})", part):
                    out[k] = bytes(v)
        return out

    def set(self, key: str, value: bytes) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv (k, v, ts) VALUES (?, ?, ?)", (key, value, time.time()))
            self._db.commit()

    def set_many(self, items: dict[str, bytes]) -> None:
        now = time.time()
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO kv (k, v, ts) VALUES (?, ?, ?)", [(k, v, now) for k, v in items.items()]
            )
            self._db.commit()
