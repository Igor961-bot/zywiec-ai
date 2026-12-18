"""Układ arkusza: gdzie są tabele, tytuły i przypisy. Wejście to siatka komórek (od A1) i scalone zakresy.

Arkusz z raportem to rzadko „nagłówek w A1 i dane pod spodem”: bywa tytuł nad nagłówkiem, kilka tabel pod sobą
lub obok siebie, nagłówek w dwóch wierszach, scalone etykiety i przypis pod tabelą. Żadnej komórki nie gubimy:
to, co nie jest tabelą, wraca jako tekst."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .values import blank, is_year, missing, parse_number

Grid = list[list[Any]]
Merges = Sequence[tuple[tuple[int, int], tuple[int, int]]]  # ((w0, k0), (w1, k1)), od zera

_NOTE = re.compile(r"^\s*(?:źródło|uwagi?\b|nota\b|opracowanie|\*|\d\))", re.IGNORECASE)


@dataclass
class Block:
    """Jedna tabela: nagłówek i wiersze danych plus to, co ją opisuje."""

    header: list[Any] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    title: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    joined: bool = False  # sklejona z fragmentów rozdzielonych pustym wierszem
    cols: list[int] = field(default_factory=list)
    row_ids: list[int] = field(default_factory=list)
    numeric: list[int] = field(default_factory=list)  # kolumny liczbowe (z pierwszego fragmentu)


def _consecutive(ids: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for i in ids:
        if out and i == out[-1][-1] + 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _values(grid: Grid, r: int, cols: list[int]) -> list[Any]:
    return [grid[r][c] for c in cols if not blank(grid[r][c])]


def _line(grid: Grid, r: int, cols: list[int]) -> str:
    return " ".join(str(v).strip() for v in _values(grid, r, cols))


def _header_like(values: list[Any]) -> bool:
    return len(values) >= 2 and all(parse_number(v) is None or is_year(v) for v in values)


def _mostly_numeric(grid: Grid, rows: list[int], c: int) -> bool:
    values = [grid[r][c] for r in rows if not missing(grid[r][c])]
    return bool(values) and sum(parse_number(v) is not None for v in values) * 2 > len(values)


def _is_caption(grid: Grid, r: int, nxt: int, cols: list[int], merges: Merges) -> bool:
    """Wiersz nad nagłówkiem: tytuł („Raport 2025”) albo metryczka („Okres: | Q1”)."""
    if len(cols) < 2:
        return False
    filled = [c for c in cols if not blank(grid[r][c])]
    below = _values(grid, nxt, cols)
    if len(filled) == 1:
        c = filled[0]
        parent = (any(r0 == r and c0 == c and c1 > c0 for (r0, c0), (_, c1) in merges)  # nagłówek nadrzędny, nie tytuł
                  and c > cols[0] and not blank(grid[nxt][cols[0]]))
        return not parent and (len(below) == 1 or _header_like(below))
    return (len(filled) == 2 and len(cols) >= 3 and str(grid[r][filled[0]]).strip().endswith(":")
            and _header_like(below))


def _separate(grid: Grid, band: list[int], left: list[int], right: list[int], known: list[set[int]]) -> bool:
    """Czy dwa zakresy kolumn rozdzielone pustą kolumną to dwie tabele, a nie jedna z odstępem.
    Ostrożnie: błędne rozcięcie jednej tabeli zrywa powiązanie wierszy, błędne sklejenie dwóch nie psuje wartości."""
    if set(left) in known and set(right) in known:
        return True
    if len(left) < 2 or len(right) < 2:
        return False
    lengths = []
    for cols in (left, right):
        rows = [r for r in band if _values(grid, r, cols)]
        if not rows or rows != band[: len(rows)] or any(len(_values(grid, r, cols)) < 2 for r in rows):
            return False
        if not _header_like(_values(grid, rows[0], cols)):
            return False
        lengths.append(len(rows))
    labels = [grid[r][right[0]] for r in band[1 : lengths[1]]]
    return lengths[0] != lengths[1] and all(parse_number(v) is None for v in labels)


def _side_by_side(grid: Grid, band: list[int], cols: list[int], known: list[set[int]]) -> list[list[int]]:
    runs = _consecutive(cols)
    groups = runs[:1]
    for right in runs[1:]:
        if _separate(grid, band, groups[-1], right, known):
            groups.append(right)
        else:
            groups[-1] = groups[-1] + right
    return groups


def _year_run(values: list[Any]) -> bool:
    """„2023 | 2024 | 2025” — nagłówek z latami; pojedyncza liczba typu 2010 to zwykła dana."""
    if len(values) < 2 or not all(map(is_year, values)):
        return False
    years = [int(str(v).strip()) for v in values]
    return {b - a for a, b in zip(years, years[1:])} in ({1}, {-1})


def _continues(grid: Grid, table: Block, rows: list[int], cols: list[int]) -> bool:
    """Czy blok po pustym wierszu to dalszy ciąg tabeli (dane), a nie nowa tabela (własny nagłówek)."""
    if not set(cols) <= set(table.cols):
        return False
    first = rows[0]
    if table.numeric:
        cells = [grid[first][c] for c in table.numeric if c in cols and not missing(grid[first][c])]
        if cells and all(parse_number(v) is None for v in cells):
            return False
        return not (len(rows) > 1 and _year_run(cells))
    if len(rows) > 1 and _header_like(_values(grid, first, cols)) and any(_mostly_numeric(grid, rows[1:], c) for c in cols):
        return False
    return set(cols) == set(table.cols)


def _adopts_header(grid: Grid, header_row: int, rows: list[int], cols: list[int]) -> bool:
    """Czy samotny wiersz napisów sprzed pustego wiersza jest nagłówkiem bloku, który nie ma własnego."""
    head = [c for c in range(len(grid[header_row])) if not blank(grid[header_row][c])]
    if not set(cols) <= set(head) or str(grid[header_row][head[0]]).strip().endswith(":"):
        return False
    own_header = (_header_like(_values(grid, rows[0], cols)) and len(rows) > 1
                  and any(_mostly_numeric(grid, rows[1:], c) for c in cols))
    return not own_header


def _header(grid: Grid, row_ids: list[int], cols: list[int], merges: Merges) -> tuple[list[Any], list[int]]:
    """Nagłówek jedno- lub dwuwierszowy („Sprzedaż” nad „2023 | 2024” daje „Sprzedaż – 2023”)."""
    top = row_ids[0]
    if len(row_ids) >= 3:
        sub = row_ids[1]
        sub_values = _values(grid, sub, cols)
        spans = [(c0, c1) for (r0, c0), (_, c1) in merges if r0 == top and c1 > c0]
        gap_in_group, seen = False, False
        for c in cols:
            seen = seen or not blank(grid[top][c])
            gap_in_group = gap_in_group or (seen and blank(grid[top][c]) and not blank(grid[sub][c]))
        repeated = len({str(v) for v in sub_values}) < len(sub_values) or sum(map(is_year, sub_values)) >= 2
        if (
            gap_in_group
            and (spans or repeated)
            and all(parse_number(v) is None for v in _values(grid, top, cols))
            and _header_like(sub_values)
            and any(parse_number(grid[r][c]) is not None for r in row_ids[2:] for c in cols)
        ):
            parents: dict[int, Any] = {}
            if spans:
                for c0, c1 in spans:
                    parents.update({c: grid[top][c0] for c in range(c0, c1 + 1)})
            else:
                last = None
                for c in cols:
                    last = last if blank(grid[top][c]) else grid[top][c]
                    parents[c] = last
            names: list[Any] = []
            for c in cols:
                parent, child = parents.get(c, grid[top][c]), grid[sub][c]
                if blank(child):
                    names.append(parent)
                elif blank(parent) or str(parent) == str(child):
                    names.append(child)
                else:
                    names.append(f"{parent} – {child}")
            return names, row_ids[2:]
    return [grid[top][c] for c in cols], row_ids[1:]


def split_sheet(grid: Grid, merges: Merges = ()) -> tuple[list[Block], list[str]]:
    """Zwraca (tabele, luźne teksty niezwiązane z żadną tabelą)."""
    width = max(map(len, grid), default=0)
    grid = [list(r) + [None] * (width - len(r)) for r in grid]
    for (r0, c0), (r1, c1) in merges:
        if c0 == c1:  # etykieta scalona w pionie dotyczy każdego z tych wierszy
            for r in range(r0 + 1, min(r1 + 1, len(grid))):
                grid[r][c0] = grid[r0][c0]

    def used(rows: list[int]) -> list[int]:
        return [c for c in range(width) if any(not blank(grid[r][c]) for r in rows)]

    # 1) pasy rozdzielone pustymi wierszami → (podpisy, części obok siebie)
    items: list[tuple[str, Any]] = []
    multi_column = False
    known: list[set[int]] = []
    for band in _consecutive([r for r in range(len(grid)) if any(not blank(v) for v in grid[r])]):
        cols = used(band)
        while len(band) > 1 and _is_caption(grid, band[0], band[1], cols, merges):
            items.append(("text", _line(grid, band[0], cols)))
            band = band[1:]
            cols = used(band)
        for part in _side_by_side(grid, band, cols, known):
            rows = [r for r in band if _values(grid, r, part)]
            notes: list[str] = []
            while len(part) > 1 and len(rows) > 1:
                last = _values(grid, rows[-1], part)
                if len(last) != 1 or not (_NOTE.match(str(last[0])) or len(str(last[0])) > 60):
                    break
                notes.insert(0, _line(grid, rows.pop(), part))
            items.append(("part", (rows, part, notes)))
            if len(part) > 1:
                multi_column = True
                known.append(set(part))

    # 2) części → tabele, dalsze ciągi i teksty
    tables: list[Block] = []
    pending: list[str] = []
    loose: list[str] = []
    orphan: int | None = None  # samotny wiersz napisów: być może nagłówek następnego bloku
    for kind, payload in items:
        if orphan is not None:
            rows_next, cols_next = (payload[0], payload[1]) if kind == "part" else ([], [])
            if len(cols_next) > 1 and _adopts_header(grid, orphan, rows_next, cols_next):
                payload = ([orphan, *rows_next], cols_next, payload[2])
            else:
                pending.append(" | ".join(str(v).strip() for v in grid[orphan] if not blank(v)))
            orphan = None
        if kind == "text":
            pending.append(payload)
            continue
        rows, cols, notes = payload
        if len(cols) == 1 and (multi_column or len(rows) == 1):
            pending += [_line(grid, r, cols) for r in rows]
            continue
        previous = next((t for t in reversed(tables) if _continues(grid, t, rows, cols)), None)
        if previous:
            previous.row_ids += rows
            previous.joined = True
            previous.notes += pending + notes
            pending = []
        elif len(rows) == 1:  # sam wiersz bez danych: nagłówek następnego bloku albo tekst
            if _header_like(_values(grid, rows[0], cols)):
                orphan = rows[0]
            else:
                pending.append(" | ".join(str(v).strip() for v in _values(grid, rows[0], cols)))
        else:
            captions = [t for t in pending if len(t) <= 120 and not _NOTE.match(t)][-3:]
            rest = [t for t in pending if t not in captions]
            (tables[-1].notes if tables else loose).extend(rest)
            tables.append(Block(title=captions, notes=notes, cols=cols, row_ids=list(rows),
                                numeric=[c for c in cols if _mostly_numeric(grid, rows[1:], c)]))
            pending = []
    if orphan is not None:
        pending.append(" | ".join(str(v).strip() for v in grid[orphan] if not blank(v)))
    (tables[-1].notes if tables else loose).extend(pending)

    for t in tables:
        t.header, data = _header(grid, t.row_ids, t.cols, merges)
        t.rows = [[grid[r][c] for c in t.cols] for r in data]
    return tables, loose
