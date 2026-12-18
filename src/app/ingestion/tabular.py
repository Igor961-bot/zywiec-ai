"""Ścieżka danych tabelarycznych (CSV/TSV/XLSX) oraz plików tekstowych.

Tabele NIE trafiają do wektorów jako liczby: źródłem prawdy jest TableData (potem DuckDB),
a do indeksu idzie „karta tabeli" (schemat, zakresy, próbka). Liczby w polskim zapisie
("1 234,5", "12%") są konwertowane do typów numerycznych."""
from __future__ import annotations

import csv
import io
import logging
import re
from collections import Counter
from typing import Any

from charset_normalizer import from_bytes

from ..models import HEADING, LIST, PARAGRAPH, SMALL, TABLE, Element, TableData
from ..text_utils import normalize_text, slugify
from .sheet_layout import Merges, split_sheet
from .values import blank, parse_number, table_decimal, type_column  # noqa: F401 (parse_number: API modułu)

log = logging.getLogger(__name__)


def decode_bytes(data: bytes) -> str:
    """Dekoduje plik tekstowy. Kolejność jest deterministyczna, a statystyka (charset_normalizer) dopiero na końcu:

    BOM → UTF-8 (ścisłe) → cp1250 → charset_normalizer → latin-1. Eksport CSV z polskiego Excela to cp1250, a poprawny UTF-8
    z polskimi literami praktycznie nigdy nie jest przypadkowo poprawnym UTF-8, więc ścisłe próby rozstrzygają jednoznacznie.
    Statystyka sama myli się na krótkich plikach: 4-wierszowy cp1250 uznawała za cp1257 i „Północ” stawało się „Pó³noc”."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):       # „Tekst Unicode” z Excela: UTF-16 z BOM
        return data.decode("utf-16", errors="replace")
    for enc in ("utf-8", "cp1250"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    best = from_bytes(data).best()
    return str(best) if best is not None else data.decode("latin-1")


def _clean_header(raw: list[Any]) -> list[str]:
    seen: Counter[str] = Counter()
    out: list[str] = []
    for i, h in enumerate(raw):
        name = normalize_text(str(h)).strip() if not blank(h) else f"kolumna_{i + 1}"
        name = re.sub(r"\s+", " ", name) or f"kolumna_{i + 1}"
        seen[name] += 1
        out.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return out


def build_table(name: str, header: list[Any], rows: list[list[Any]], page: int | None = None,
                decimal: str | None = None, warnings: list[str] | None = None) -> TableData | None:
    """Buduje TableData: usuwa puste wiersze/kolumny i typuje kolumny (zasady w `values.py`).
    `decimal` to separator dziesiętny znany z formatu pliku; do `warnings` trafiają wątpliwości typowania."""
    width = max([len(header)] + [len(r) for r in rows]) if (header or rows) else 0
    header = list(header) + [None] * (width - len(header))
    rows = [list(r) + [None] * (width - len(r)) for r in rows]
    rows = [r for r in rows if not all(blank(c) for c in r)]
    keep = [j for j in range(width) if not blank(header[j]) or any(not blank(r[j]) for r in rows)]
    if not rows or not keep:
        return None
    hint = decimal or table_decimal(rows)
    columns: list[str] = []
    dtypes: list[str] = []
    out_cols: list[list[Any]] = []
    for name_j, j in zip(_clean_header([header[j] for j in keep]), keep):
        column, dtype, values, warning = type_column(name_j, [r[j] for r in rows], hint)
        columns.append(column)
        dtypes.append(dtype)
        out_cols.append(values)
        if warning and warnings is not None:
            warnings.append(warning)
    return TableData(name=name, columns=columns, dtypes=dtypes, rows=[list(r) for r in zip(*out_cols)], page=page)


def table_markdown(td: TableData, max_rows: int = 15) -> str:
    def cell(v: Any) -> str:
        return "" if v is None else str(v).replace("|", "/").replace("\n", " ")

    lines = ["| " + " | ".join(td.columns) + " |", "|" + "---|" * len(td.columns)]
    for r in td.rows[:max_rows]:
        lines.append("| " + " | ".join(cell(v) for v in r) + " |")
    if len(td.rows) > max_rows:
        lines.append(f"… (+{len(td.rows) - max_rows} wierszy)")
    return "\n".join(lines)


def table_card(td: TableData, title: str = "") -> str:
    """Deterministyczna „karta tabeli": to ją indeksujemy w wektorach (nie liczby)."""
    parts = [f"Tabela „{title or td.name}”: {len(td.rows)} wierszy, {len(td.columns)} kolumn."]
    for j, (c, t) in enumerate(zip(td.columns, td.dtypes)):
        vals = [r[j] for r in td.rows if r[j] is not None]
        if t in ("int", "float") and vals:
            parts.append(f"- {c}: liczba, zakres {min(vals)}–{max(vals)}")
        elif vals:
            top = [k for k, _ in Counter(vals).most_common(5)]
            parts.append(f"- {c}: tekst, np. {', '.join(map(str, top))}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# CSV / XLSX
# ---------------------------------------------------------------------------
def _table_element(td: TableData, title: str, warnings: list[str]) -> Element:
    meta: dict[str, Any] = {"title": title, "table": td.to_json(), "n_rows": len(td.rows)}
    if warnings:
        meta["warnings"] = warnings  # extractor przenosi je do ostrzeżeń dokumentu
    return Element(kind=TABLE, text=table_markdown(td), page=td.page, meta=meta)


def _sheet_elements(base: str, sheet_prefix: bool, grid: list[list[Any]], merges: Merges,
                    decimal: str | None, warnings: list[str]) -> list[Element]:
    """Siatka komórek jednego arkusza → tabele (z tytułami i przypisami) oraz luźny tekst."""
    blocks, loose = split_sheet(grid, merges)
    out = [Element(kind=PARAGRAPH, text=t) for t in loose]
    pending = list(warnings)
    if len(blocks) > 1:
        pending.append(f"„{base}”: wykryto osobne tabele ({len(blocks)}).")
    for i, block in enumerate(blocks, 1):
        name = f"{base} ({i})" if len(blocks) > 1 else base
        caption = " — ".join(block.title)
        title = (f"{base}: {caption}" if sheet_prefix else caption) if caption else name
        notes: list[str] = []
        td = build_table(name, block.header, block.rows, decimal=decimal, warnings=notes)
        if td is None:
            cells = [str(c) for r in [block.header, *block.rows] for c in r if not blank(c)]
            out.append(Element(kind=PARAGRAPH, text=" ".join([caption, *cells]).strip()))
            continue
        if block.joined:
            notes.append(f"„{title}”: połączono fragmenty rozdzielone pustym wierszem w jedną tabelę.")
        out.append(_table_element(td, title, pending + notes))
        out += [Element(kind=SMALL, text=f"Przypis do tabeli „{title}”: {n}") for n in block.notes]  # goła linijka gubi kontekst
        pending = []
    return out


def parse_csv(data: bytes, filename: str) -> list[Element]:
    text = decode_bytes(data)
    sample = text[:8192]
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delim = max(",;\t|", key=sample.count)
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    stem = re.sub(r"\.[^.]+$", "", filename)
    # przecinek jako separator pól to zapis anglojęzyczny, więc kropka jest dziesiętna
    return _sheet_elements(stem, False, rows, (), "." if delim == "," else None, [])


def _apply_formats(book: Any, sheet: str, grid: list[list[Any]]) -> None:
    """calamine nie zwraca formatów, a od nich zależy sens liczby: 0,4 w komórce „0%” to 40%,
    a 123 w komórce „00000” to kod „00123”."""
    rows = book[sheet].iter_rows(min_row=1, min_col=1, max_row=len(grid), max_col=len(grid[0]))
    for values, cells in zip(grid, rows):
        for c, (v, cell) in enumerate(zip(values, cells)):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            fmt = getattr(cell, "number_format", None) or "General"
            if "%" in re.sub(r'"[^"]*"|\\.', "", fmt):
                values[c] = f"{v * 100:.10g}".replace(".", ",") + "%"
            elif re.fullmatch(r"0{2,}", fmt) and float(v).is_integer():
                values[c] = str(int(v)).zfill(len(fmt))


def parse_xlsx(data: bytes, filename: str) -> list[Element]:
    from openpyxl import load_workbook
    from python_calamine import CalamineWorkbook

    wb = CalamineWorkbook.from_filelike(io.BytesIO(data))
    stem = re.sub(r"\.[^.]+$", "", filename)
    book: Any = None
    try:
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001 - formaty są dodatkiem, wartości czyta calamine
        log.warning("openpyxl nie otworzył %s: %s", filename, exc)
    out: list[Element] = []
    for sheet in wb.sheet_names:
        ws = wb.get_sheet_by_name(sheet)
        grid = ws.to_python(skip_empty_area=False)  # od A1, żeby indeksy zgadzały się ze scaleniami i formatami
        if not grid:
            continue
        warnings: list[str] = []
        try:
            _apply_formats(book, sheet, grid)
        except Exception as exc:  # noqa: BLE001
            log.warning("formaty komórek %s/%s: %s", filename, sheet, exc)
            warnings.append(f"Arkusz „{sheet}”: nie odczytano formatów komórek — procenty mogą być zapisane jako ułamki.")
        grid = [[int(v) if isinstance(v, float) and v.is_integer() else v for v in row] for row in grid]
        many = len(wb.sheet_names) > 1
        out += _sheet_elements(f"{stem} / {sheet}" if many else stem, many, grid, ws.merged_cell_ranges or [], None, warnings)
    return out


# ---------------------------------------------------------------------------
# TXT / MD
# ---------------------------------------------------------------------------
_MD_HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_LIST_LINE = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+\S")
_NUM_HEAD = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S")


def parse_text(data: bytes, filename: str) -> list[Element]:
    text = normalize_text(decode_bytes(data).replace("\r\n", "\n").replace("\r", "\n"))
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    out: list[Element] = []
    for b in blocks:
        lines = b.split("\n")
        first = lines[0].strip()
        m = _MD_HEAD.match(first)
        if m and len(lines) == 1:
            out.append(Element(kind=HEADING, text=m.group(2).strip(), level=len(m.group(1))))
            continue
        if m:  # nagłówek bez pustej linii po nim
            out.append(Element(kind=HEADING, text=m.group(2).strip(), level=len(m.group(1))))
            b = "\n".join(lines[1:])
            lines = b.split("\n")
        if len(lines) == 1 and len(first) <= 80 and not first.endswith((".", ",", ";", ":")) and (
            first.isupper() or _NUM_HEAD.match(first)
        ):
            out.append(Element(kind=HEADING, text=first, level=1 if first.isupper() else 2))
            continue
        if sum(bool(_LIST_LINE.match(ln)) for ln in lines) >= max(2, len(lines) // 2):
            out.append(Element(kind=LIST, text="\n".join(ln.strip() for ln in lines)))
        else:
            out.append(Element(kind=PARAGRAPH, text=re.sub(r"\s*\n\s*", " ", b).strip()))
    return out


def stem_of(filename: str) -> str:
    return slugify(re.sub(r"\.[^.]+$", "", filename))
