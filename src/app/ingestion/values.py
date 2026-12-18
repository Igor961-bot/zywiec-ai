"""Wartości komórek: rozpoznawanie liczb i typowanie kolumn.

Zasada: kolumna jest liczbowa tylko wtedy, gdy KAŻDĄ wartość da się odczytać jednoznacznie. W razie wątpliwości
zostaje tekstem (dokładnie jak w źródle) i powstaje ostrzeżenie — wolimy brak sumy niż złą sumę."""
from __future__ import annotations

import datetime as dt
import re
from typing import Any

from ..text_utils import normalize_text

_NUM = re.compile(r"^[+-]?(?:\d{1,3}(?:[ .,]\d{3})+|\d+)(?:[.,]\d+)?%?$")
_THOUSANDS_DOT = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+%?$")
_CODE = re.compile(r"^[+-]?0\d|^\d{16,}$")  # „00123” to kod, a 16+ cyfr to numer konta, nie ilość
_YEAR = re.compile(r"^(?:19|20)\d\d$")
# znaczniki braku danych spotykane w zestawieniach (puste w kolumnie liczbowej)
NULL_MARKS = {"-", "–", "—", "x", "b.d.", "bd", "b/d", "n/a", "na", "brak", "..."}


def blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def missing(v: Any) -> bool:
    return blank(v) or (isinstance(v, str) and v.strip().lower() in NULL_MARKS)


def is_year(v: Any) -> bool:
    return not isinstance(v, bool) and bool(_YEAR.match(str(v).strip()))


def to_text(v: Any) -> str | None:
    if blank(v):
        return None
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    return normalize_text(str(v))


def _numeric_text(v: Any) -> str | None:
    if not isinstance(v, str):
        return None
    t = v.replace("\u00a0", " ").replace("\u202f", " ").strip().replace(" %", "%")
    return t if _NUM.match(t) else None


def decimal_evidence(s: str) -> str | None:
    """Który znak w tym zapisie na pewno jest dziesiętny („.” albo „,”); None, gdy zapis tego nie rozstrzyga."""
    t = s.strip().rstrip("%").replace(" ", "").lstrip("+-")
    if "." in t and "," in t:
        return "." if t.rfind(".") > t.rfind(",") else ","
    for sep, other in ((".", ","), (",", ".")):
        if t.count(sep) > 1:  # „1.234.567”: to separator tysięcy, więc dziesiętny jest ten drugi
            return other
        if sep in t:
            head, tail = t.split(sep)
            if len(tail) != 3 or len(head) > 3 or head.startswith("0"):
                return sep
    return None


def table_decimal(rows: list[list[Any]]) -> str | None:
    """Separator dziesiętny wynikający z całej tabeli (procenty pomijamy — bywają wytworzone z formatu komórki)."""
    found = {e for r in rows for v in r if (t := _numeric_text(v)) and not t.endswith("%") and (e := decimal_evidence(t))}
    return found.pop() if len(found) == 1 else None


def parse_number(value: Any, decimal: str | None = None) -> int | float | None:
    """'1 234,5' -> 1234.5; '12%' -> 12; nie-liczba -> None. Bez `decimal` przyjmuje zapis polski ('1.234' -> 1234)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    t = _numeric_text(value)
    if t is None:
        return None
    if decimal is None:
        decimal = decimal_evidence(t) or ("," if "," in t or _THOUSANDS_DOT.match(t) else ".")
    t = t.rstrip("%").replace(" ", "").replace("." if decimal == "," else ",", "")
    if t.count(decimal) > 1:
        return None
    t = t.replace(decimal, ".")
    return float(t) if "." in t else int(t)


def type_column(name: str, col: list[Any], hint: str | None) -> tuple[str, str, list[Any], str | None]:
    """Zwraca (nazwa, typ, wartości, ostrzeżenie). `hint` to separator dziesiętny znany z reszty pliku."""
    def as_text(warning: str | None = None) -> tuple[str, str, list[Any], str | None]:
        return name, "text", [to_text(c) for c in col], warning

    values = [c for c in col if not missing(c)]
    texts = [t for c in values if (t := _numeric_text(c))]
    bad = [c for c in values if parse_number(c) is None]
    if len(bad) == len(values):
        return as_text()
    if any(_CODE.match(t) for t in texts):  # zera wiodące są znaczące
        return as_text()
    if bad:
        mostly = len(bad) * 2 <= len(values)
        return as_text(f"Kolumna „{name}”: {len(bad)} z {len(values)} wartości to nie liczby (np. „{to_text(bad[0])}”) — "
                       "zapisana jako tekst, bez sum i średnich." if mostly else None)
    found = {e for t in texts if (e := decimal_evidence(t))}
    if len(found) > 1:
        return as_text(f"Kolumna „{name}”: kropka i przecinek użyte niespójnie — zapisana jako tekst.")
    decimal = found.pop() if found else hint
    if decimal is None and (unclear := next((t for t in texts if _THOUSANDS_DOT.match(t)), None)):
        return as_text(f"Kolumna „{name}”: zapis „{unclear}” jest niejednoznaczny (tysiące czy ułamek) — "
                       "zapisana jako tekst.")
    percents = sum(t.endswith("%") for t in texts)
    if percents:
        if percents != len(values):
            return as_text(f"Kolumna „{name}”: procenty wymieszane ze zwykłymi liczbami — zapisana jako tekst.")
        if "%" not in name:
            name = f"{name} [%]"
    parsed = [None if missing(c) else parse_number(c, decimal) for c in col]
    dtype = "int" if all(v is None or isinstance(v, int) for v in parsed) else "float"
    return name, dtype, parsed, None
