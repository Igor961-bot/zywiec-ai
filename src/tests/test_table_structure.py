"""Regresje „cichych” błędów w tabelach: układ arkusza (tytuł, kilka tabel, scalenia) i typy wartości
(kody, separator dziesiętny, procenty). Zasada: nie gubimy wartości i nie zgadujemy po cichu."""
import io

import pytest

from app.ingestion import extractor, pipeline, tabular
from app.models import TABLE, TableData


def _xlsx(rows, merges=(), formats=None, sheets=None) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    for name, data in (sheets or {"Arkusz1": rows}).items():
        ws = wb.create_sheet(name)
        for r, row in enumerate(data, 1):
            for c, v in enumerate(row, 1):
                if v is not None:
                    ws.cell(r, c, v)
    first = wb[wb.sheetnames[0]]
    for ref in merges:
        first.merge_cells(ref)
    for ref, fmt in (formats or {}).items():
        first[ref].number_format = fmt
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


def _tables(els):
    return [TableData.from_json(e.meta["table"]) for e in els if e.kind == TABLE]


def _warnings(els):
    return " | ".join(w for e in els for w in e.meta.get("warnings", []))


def _all_text(els):
    return " ".join(e.text + " " + str(e.meta.get("title", "")) for e in els)


def _csv(text: str, name="a.csv"):
    return tabular.parse_csv(text.encode(), name)


# --- układ arkusza ---------------------------------------------------------
@pytest.mark.parametrize("gap", [[[]], []], ids=["pusty_wiersz", "bez_przerwy"])
def test_title_above_header_is_not_a_header(gap):
    els = tabular.parse_xlsx(_xlsx([["Raport sprzedaży 2025"], *gap, ["Region", "Sprzedaż"], ["Północ", 10], ["Południe", 20]]), "r.xlsx")
    (td,) = _tables(els)
    assert td.columns == ["Region", "Sprzedaż"] and td.dtypes == ["text", "int"]
    assert td.rows == [["Północ", 10], ["Południe", 20]]
    assert "Raport sprzedaży 2025" in _all_text(els)


def test_two_tables_in_one_sheet_stay_separate():
    els = tabular.parse_xlsx(_xlsx([["Linia", "OEE"], ["L1", 71], ["L2", 65], [], [], ["Produkt", "Cena"], ["Jasne", 3], ["Ciemne", 4]]), "a.xlsx")
    a, b = _tables(els)
    assert a.columns == ["Linia", "OEE"] and a.rows == [["L1", 71], ["L2", 65]]
    assert b.columns == ["Produkt", "Cena"] and b.rows == [["Jasne", 3], ["Ciemne", 4]]
    assert a.name != b.name


def test_side_by_side_tables_are_split():
    els = tabular.parse_xlsx(_xlsx([["Linia", "OEE", None, "Produkt", "Cena"], ["L1", 71, None, "Jasne", 3],
                                    ["L2", 65, None, "Ciemne", 4], ["L3", 80]]), "a.xlsx")
    a, b = _tables(els)
    assert a.columns == ["Linia", "OEE"] and len(a.rows) == 3
    assert b.columns == ["Produkt", "Cena"] and b.rows == [["Jasne", 3], ["Ciemne", 4]]


def test_spacer_column_does_not_split_a_table():
    els = tabular.parse_xlsx(_xlsx([["Region", "Plan", None, "Wykonanie", "Odchylenie"], ["A", 10, None, 12, 2],
                                    ["B", 20, None, 18, -2]]), "a.xlsx")
    (td,) = _tables(els)
    assert td.columns == ["Region", "Plan", "Wykonanie", "Odchylenie"] and td.rows[1] == ["B", 20, 18, -2]


def test_blank_row_inside_table_keeps_every_row():
    els = tabular.parse_xlsx(_xlsx([["Linia", "OEE"], ["L1", 71], ["L2", 65], [], ["L3", 80], ["L4", 90]]), "a.xlsx")
    (td,) = _tables(els)
    assert [r[0] for r in td.rows] == ["L1", "L2", "L3", "L4"] and td.dtypes == ["text", "int"]
    assert "pust" in _warnings(els)


def test_second_table_with_year_header():
    els = tabular.parse_xlsx(_xlsx([["Linia", "OEE", "Cel"], ["L1", 71, 75], ["L2", 65, 70], [],
                                    ["Region", 2023, 2024], ["Północ", 10, 12]]), "a.xlsx")
    a, b = _tables(els)
    assert len(a.rows) == 2 and b.columns == ["Region", "2023", "2024"] and b.rows == [["Północ", 10, 12]]


def test_footnote_is_text_not_a_data_row():
    els = tabular.parse_xlsx(_xlsx([["Region", "Sprzedaż"], ["A", 1], ["B", 2], ["Źródło: dane kontrolingu"]]), "a.xlsx")
    (td,) = _tables(els)
    assert td.rows == [["A", 1], ["B", 2]] and "Źródło: dane kontrolingu" in _all_text(els)


def test_two_level_header_with_merged_cells():
    data = _xlsx([["Region", "Sprzedaż", None, "Plan", None], [None, 2023, 2024, 2023, 2024], ["A", 1, 2, 3, 4], ["B", 5, 6, 7, 8]],
                 merges=("A1:A2", "B1:C1", "D1:E1"))
    (td,) = _tables(tabular.parse_xlsx(data, "a.xlsx"))
    assert td.columns == ["Region", "Sprzedaż – 2023", "Sprzedaż – 2024", "Plan – 2023", "Plan – 2024"]
    assert td.rows == [["A", 1, 2, 3, 4], ["B", 5, 6, 7, 8]] and td.dtypes[1:] == ["int"] * 4


def test_vertically_merged_labels_are_filled_down():
    data = _xlsx([["Region", "Miesiąc", "Sprzedaż"], ["Północ", "styczeń", 1], [None, "luty", 2], [None, "marzec", 3]],
                 merges=("A2:A4",))
    (td,) = _tables(tabular.parse_xlsx(data, "a.xlsx"))
    assert [r[0] for r in td.rows] == ["Północ"] * 3


def test_rows_above_header_are_never_lost():
    els = tabular.parse_xlsx(_xlsx([["Okres:", "2025 Q1"], [], ["Region", "Sprzedaż", "Plan"], ["A", 1, 2]]), "a.xlsx")
    (td,) = _tables(els)
    assert td.columns == ["Region", "Sprzedaż", "Plan"] and "2025 Q1" in _all_text(els)


def test_single_column_list_is_still_a_table():
    (td,) = _tables(tabular.parse_xlsx(_xlsx([["Nazwisko"], ["Kowalski"], ["Nowak"]]), "a.xlsx"))
    assert td.columns == ["Nazwisko"] and len(td.rows) == 2


def test_csv_with_title_line():
    els = _csv("Raport roczny\n\nRegion;Sprzedaż\nA;1\nB;2\n")
    (td,) = _tables(els)
    assert td.columns == ["Region", "Sprzedaż"] and td.dtypes == ["text", "int"] and "Raport roczny" in _all_text(els)


# --- typy wartości ---------------------------------------------------------
def test_leading_zero_codes_stay_text():
    (td,) = _tables(_csv("kod;ilosc\n00123;5\n00456;7\n"))
    assert td.dtypes == ["text", "int"] and [r[0] for r in td.rows] == ["00123", "00456"]


def test_excel_zero_padded_format_is_a_code():
    data = _xlsx([["kod", "ilosc"], [123, 5], [456, 7]], formats={"A2": "00000", "A3": "00000"})
    (td,) = _tables(tabular.parse_xlsx(data, "a.xlsx"))
    assert [r[0] for r in td.rows] == ["00123", "00456"] and td.dtypes == ["text", "int"]


def test_dot_is_decimal_in_comma_separated_csv():
    (td,) = _tables(_csv("probka,stezenie\nA,1.234\nB,2.500\n"))
    assert td.rows == [["A", 1.234], ["B", 2.5]]


def test_ambiguous_dot_is_not_guessed():
    els = _csv("probka;wartosc\nA;1.234\nB;2.500\n")
    (td,) = _tables(els)
    assert td.dtypes[1] == "text" and td.rows[0][1] == "1.234"
    assert "wartosc" in _warnings(els) and "1.234" in _warnings(els)


@pytest.mark.parametrize("body,expected", [
    ("A;1.234;1,5\nB;2.500;2,0\n", [1234, 2500]),   # przecinek dziesiętny w pliku → kropka to tysiące
    ("A;1.234;x\nB;2.5;y\n", [1.234, 2.5]),         # „2.5” w kolumnie → kropka jest dziesiętna
    ("A;1.234.567;x\nB;2.500;y\n", [1234567, 2500]),  # dwie grupy → tysiące
])
def test_separator_is_resolved_from_evidence(body, expected):
    (td,) = _tables(_csv("a;b;c\n" + body))
    assert [r[1] for r in td.rows] == expected


def test_percent_keeps_its_unit():
    (td,) = _tables(_csv("zaklad;Udział\nA;40 %\nB;7,5%\n"))
    assert td.columns == ["zaklad", "Udział [%]"] and [r[1] for r in td.rows] == [40.0, 7.5]


def test_excel_percent_format_keeps_its_unit():
    data = _xlsx([["zaklad", "Udział"], ["A", 0.4], ["B", 0.075]], formats={"B2": "0%", "B3": "0.0%"})
    (td,) = _tables(tabular.parse_xlsx(data, "a.xlsx"))
    assert td.columns == ["zaklad", "Udział [%]"] and [r[1] for r in td.rows] == [40.0, 7.5]


def test_text_value_in_numeric_column_is_not_dropped():
    body = "".join(f"L{i};{i}\n" for i in range(1, 20))
    els = _csv("linia;OEE\n" + body + "L20;ok. 5\n")
    (td,) = _tables(els)
    assert td.dtypes[1] == "text" and td.rows[-1][1] == "ok. 5"
    assert "OEE" in _warnings(els) and "ok. 5" in _warnings(els)


def test_missing_data_marks_do_not_break_numeric_column():
    (td,) = _tables(_csv("a;b\nx;1\ny;-\nz;b.d.\nw;4\n"))
    assert td.dtypes[1] == "int" and [r[1] for r in td.rows] == [1, None, None, 4]


def test_excel_whole_numbers_are_integers():
    (td,) = _tables(tabular.parse_xlsx(_xlsx([["m", "n"], ["a", 100], ["b", 120]]), "a.xlsx"))
    assert td.dtypes[1] == "int" and td.rows[0][1] == 100 and isinstance(td.rows[0][1], int)


# --- przez cały potok ------------------------------------------------------
def test_table_warnings_reach_the_user(svc):
    r = pipeline.ingest_bytes("a.csv", "probka;wartosc\nA;1.234\nB;2.500\n".encode(), svc=svc)
    assert any("1.234" in w for w in r["warnings"])


def test_two_tables_are_both_queryable(svc):
    data = _xlsx([["Linia", "OEE"], ["L1", 71], ["L2", 65], [], ["Produkt", "Cena"], ["Jasne", 3], ["Ciemne", 4]])
    r = pipeline.ingest_bytes("a.xlsx", data, svc=svc)
    assert r["tables"] == 2
    ids = [t["table_id"] for t in svc.sql.tables_for(r["doc_id"])]
    assert svc.sql.query(r["doc_id"], f"SELECT SUM(cena) FROM {ids[1]}")[1] == [[7]]


# --- prezentacje -----------------------------------------------------------
def test_pptx_speaker_notes_are_extracted_with_their_slide():
    from pptx import Presentation

    p = Presentation()
    for n in (1, 2):
        s = p.slides.add_slide(p.slide_layouts[1])
        s.shapes.title.text = f"Slajd {n}"
        s.placeholders[1].text = f"Treść slajdu {n}"
        s.notes_slide.notes_text_frame.text = f"Notatka numer {n}"
    b = io.BytesIO()
    p.save(b)
    els = extractor.extract("a.pptx", b.getvalue()).elements
    texts = [e.text for e in els]
    first = next(i for i, t in enumerate(texts) if "Notatka numer 1" in t)
    second_slide = next(i for i, t in enumerate(texts) if "Slajd 2" in t)
    assert first < second_slide and els[first].page == 1
    assert any("Notatka numer 2" in t for t in texts)


# --- przypadki brzegowe układu ----------------------------------------------
@pytest.mark.parametrize("data_rows", [[["A", 1], ["B", 2]], [["A", "x1"], ["B", "y2"]]], ids=["liczby", "tekst"])
def test_blank_row_between_header_and_data(data_rows):
    els = tabular.parse_xlsx(_xlsx([["Region", "Wartość"], [], *data_rows]), "a.xlsx")
    (td,) = _tables(els)
    assert td.columns == ["Region", "Wartość"] and [r[0] for r in td.rows] == ["A", "B"]


def test_year_like_quantities_after_blank_row_are_data():
    els = tabular.parse_xlsx(_xlsx([["Linia", "szt"], ["L1", 1500], ["L2", 1800], [], ["L3", 2010], ["L4", 2100]]), "a.xlsx")
    (td,) = _tables(els)
    assert [r[1] for r in td.rows] == [1500, 1800, 2010, 2100]


def test_one_text_cell_after_blank_row_does_not_start_a_new_table():
    els = tabular.parse_xlsx(_xlsx([["Linia", "OEE", "Cel"], ["L1", 71, 75], [], ["L2", "awaria", 70], ["L3", 80, 85]]), "a.xlsx")
    (td,) = _tables(els)
    assert [r[0] for r in td.rows] == ["L1", "L2", "L3"] and td.columns == ["Linia", "OEE", "Cel"]
