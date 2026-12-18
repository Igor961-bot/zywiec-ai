"""Blok 10 — Dane liczbowe (DuckDB). Liczby i serie NIE żyją w wektorach: tabele lądują tutaj,
a model odpytuje je przez text-to-SQL. Każde zapytanie przechodzi przez strażnika (sqlglot, AST):
tylko pojedynczy SELECT, tylko tabele danego dokumentu, zakaz funkcji czytających pliki, wymuszony LIMIT."""
from __future__ import annotations

import datetime as dt
import decimal
import json
import re
import threading
import unicodedata
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp

from ..config import settings
from ..models import TableData

_DUCK_TYPES = {"int": "BIGINT", "float": "DOUBLE", "text": "VARCHAR"}
_BLOCKED_NODES = tuple(
    getattr(exp, n) for n in ("Command", "Insert", "Update", "Delete", "Create", "Drop", "Alter", "Copy", "Pragma",
                              "Set", "Use", "Attach", "Detach", "Merge", "Transaction", "Export")
    if hasattr(exp, n)
)
_BLOCKED_FUNCS = ("read_", "glob", "getenv", "current_setting", "duckdb_", "pragma_", "sniff_", "write_", "load_", "install")


class SqlGuardError(ValueError):
    pass


def safe_ident(name: str, used: set[str], idx: int) -> str:
    s = unicodedata.normalize("NFKD", name.lower().replace("ł", "l"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_") or f"kolumna_{idx + 1}"
    if s[0].isdigit():
        s = "k_" + s
    base, n = s, 2
    while s in used:
        s, n = f"{base}_{n}", n + 1
    used.add(s)
    return s


def validate_sql(sql: str, allowed_tables: set[str]) -> exp.Expression:
    """Zwraca drzewo zapytania albo podnosi SqlGuardError. Czysta funkcja — testowana jednostkowo."""
    try:
        trees = sqlglot.parse(sql.strip().rstrip(";"), read="duckdb")
    except sqlglot.errors.SqlglotError as exc:
        raise SqlGuardError(f"Nie da się sparsować SQL: {exc}") from exc
    if len(trees) != 1 or trees[0] is None:
        raise SqlGuardError("Dozwolone jest dokładnie jedno zapytanie.")
    tree = trees[0]
    roots = tuple(c for c in (getattr(exp, "Select", None), getattr(exp, "SetOperation", None), getattr(exp, "Union", None)) if c)
    if not isinstance(tree, roots):
        raise SqlGuardError("Dozwolone są tylko zapytania SELECT.")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables} | ctes
    for node in tree.walk():
        if isinstance(node, _BLOCKED_NODES):
            raise SqlGuardError(f"Niedozwolona operacja: {type(node).__name__}")
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier):
                raise SqlGuardError("Niedozwolone funkcje tabelaryczne.")
            if node.args.get("catalog") or (node.args.get("db") and node.db.lower() != "main"):
                raise SqlGuardError("Niedozwolone odwołanie do innego schematu/bazy.")
            if node.name.lower() not in allowed:
                raise SqlGuardError(f"Tabela „{node.name}” nie należy do tego dokumentu.")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name.startswith(_BLOCKED_FUNCS) or type(node).__name__ in ("ReadCSV", "ReadParquet"):
                raise SqlGuardError(f"Niedozwolona funkcja: {name}")
    return tree


def _jsonable(v: Any) -> Any:
    if isinstance(v, (decimal.Decimal,)):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


class SqlStore:
    def __init__(self, path=None):
        path = path or settings.duckdb_path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self._lock = threading.RLock()
        with self._lock:
            self.con.execute(
                "CREATE TABLE IF NOT EXISTS _tables (table_id VARCHAR PRIMARY KEY, doc_id VARCHAR, title VARCHAR, "
                "page INTEGER, n_rows BIGINT, columns_json VARCHAR)")

    def register(self, doc_id: str, table_id: str, td: TableData, title: str = "") -> None:
        used: set[str] = set()
        cols = [{"name": safe_ident(c, used, i), "label": c, "type": t} for i, (c, t) in enumerate(zip(td.columns, td.dtypes))]
        ddl = ", ".join(f'"{c["name"]}" {_DUCK_TYPES[c["type"]]}' for c in cols)
        with self._lock:
            self.con.execute(f'DROP TABLE IF EXISTS "{table_id}"')
            self.con.execute(f'CREATE TABLE "{table_id}" ({ddl})')
            if td.rows:
                ph = ", ".join("?" * len(cols))
                self.con.executemany(f'INSERT INTO "{table_id}" VALUES ({ph})', td.rows)
            self.con.execute("DELETE FROM _tables WHERE table_id = ?", [table_id])
            self.con.execute("INSERT INTO _tables VALUES (?, ?, ?, ?, ?, ?)",
                             [table_id, doc_id, title or td.name, td.page, len(td.rows), json.dumps(cols, ensure_ascii=False)])

    def tables_for(self, doc_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.con.execute(
                "SELECT table_id, title, page, n_rows, columns_json FROM _tables WHERE doc_id = ? ORDER BY table_id",
                [doc_id]).fetchall()
        return [{"table_id": r[0], "title": r[1], "page": r[2], "n_rows": r[3], "columns": json.loads(r[4])} for r in rows]

    def delete_doc(self, doc_id: str) -> int:
        tabs = self.tables_for(doc_id)
        with self._lock:
            for t in tabs:
                self.con.execute(f'DROP TABLE IF EXISTS "{t["table_id"]}"')
            self.con.execute("DELETE FROM _tables WHERE doc_id = ?", [doc_id])
        return len(tabs)

    def schema_prompt(self, doc_id: str, sample_rows: int = 3, max_values: int = 25) -> str:
        """Opis tabel dla text-to-SQL. Kolumny tekstowe o małej liczbie wartości dostają ich listę: model wie,
        jakie obiekty i okresy w ogóle istnieją (inaczej zgaduje filtr albo odpowiada na inne pytanie)."""
        parts = []
        for t in self.tables_for(doc_id):
            tid, cols = t["table_id"], []
            with self._lock:
                for c in t["columns"]:
                    line = f'  {c["name"]} {_DUCK_TYPES[c["type"]]} -- {c["label"]}'
                    if c["type"] == "text":
                        values = [r[0] for r in self.con.execute(
                            f'SELECT DISTINCT "{c["name"]}" FROM "{tid}" WHERE "{c["name"]}" IS NOT NULL '
                            f'ORDER BY 1 LIMIT {int(max_values) + 1}').fetchall()]
                        if len(values) <= max_values:
                            line += f"; wartości: {json.dumps([str(v)[:60] for v in values], ensure_ascii=False)}"
                    cols.append(line)
                cur = self.con.execute(f'SELECT * FROM "{tid}" LIMIT {int(sample_rows)}')
                sample = [[_jsonable(v) for v in r] for r in cur.fetchall()]
            parts.append(f'Tabela "{tid}" — {t["n_rows"]} wierszy; opis (to nie jest kolumna): {t["title"]}\n'
                         "Kolumny:\n" + "\n".join(cols) + f"\nPróbka: {json.dumps(sample, ensure_ascii=False)}")
        return "\n\n".join(parts)

    def query(self, doc_id: str, sql: str, limit: int = 200) -> tuple[list[str], list[list[Any]]]:
        allowed = {t["table_id"] for t in self.tables_for(doc_id)}
        if not allowed:
            raise SqlGuardError("Ten dokument nie ma tabel w bazie liczbowej.")
        tree = validate_sql(sql, allowed)
        wrapped = f"SELECT * FROM ({tree.sql(dialect='duckdb')}) AS q LIMIT {int(limit)}"
        with self._lock:
            cur = self.con.cursor()
            try:
                cur.execute(wrapped)
                cols = [d[0] for d in cur.description]
                rows = [[_jsonable(v) for v in r] for r in cur.fetchall()]
            except duckdb.Error as exc:
                raise SqlGuardError(f"Błąd wykonania SQL: {exc}") from exc
            finally:
                cur.close()
        return cols, rows


_store: SqlStore | None = None
_lock = threading.Lock()


def get_sql_store() -> SqlStore:
    global _store
    with _lock:
        if _store is None:
            _store = SqlStore()
        return _store
