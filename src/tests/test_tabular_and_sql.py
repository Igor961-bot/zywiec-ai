import pytest

from app.ingestion import tabular
from app.store.sql_store import SqlGuardError, safe_ident, validate_sql


@pytest.mark.parametrize("raw,expected", [
    ("1 234,5", 1234.5), ("12%", 12), ("1.234", 1234), ("2023", 2023), ("1,5", 1.5), ("-7", -7), ("\u00a01 000", 1000),
    ("abc", None), ("", None), ("12-03", None), ("1,2,3", None),
])
def test_parse_number_polish_formats(raw, expected):
    assert tabular.parse_number(raw) == expected


def test_build_table_types_headers_and_empties():
    td = tabular.build_table("t", ["Region", "Rok", "Wartość", "Rok"],
                             [["Śląsk", "2023", "1 234,5", "x"], ["Małopolska", "2024", "999", "y"], [None, None, None, None]])
    assert td.columns == ["Region", "Rok", "Wartość", "Rok (2)"]  # zduplikowany nagłówek rozróżniony
    assert td.dtypes == ["text", "int", "float", "text"]
    assert len(td.rows) == 2 and td.rows[0][2] == 1234.5


def test_build_table_mixed_column_stays_text():
    td = tabular.build_table("t", ["kod"], [["A1"], ["B2"], ["3"]])
    assert td.dtypes == ["text"] and td.rows[2] == ["3"]


def test_parse_csv_cp1250_semicolon_decimal_comma():
    data = "Region;Sprzedaż (zł)\nŚląsk;1 234,50\nPodkarpacie;99\n".encode("cp1250")
    (el,) = tabular.parse_csv(data, "sprzedaz.csv")
    td = tabular.TableData.from_json(el.meta["table"])
    assert td.columns == ["Region", "Sprzedaż (zł)"] and td.dtypes == ["text", "float"]
    assert td.rows[0] == ["Śląsk", 1234.5]


PL = "ĄĆĘŁŃÓŚŹŻ ąćęłńóśźż"


@pytest.mark.parametrize("enc,bom", [("utf-8", b""), ("utf-8", b"\xef\xbb\xbf"), ("cp1250", b""), ("utf-16", b"")])
@pytest.mark.parametrize("rows", [1, 3, 40])
def test_decode_keeps_polish_letters_in_every_common_encoding_and_size(enc, bom, rows):
    """Regresja: statystyczne zgadywanie kodowania brało krótki cp1250 za cp1257 („Północ” → „Pó³noc”) — po cichu, bez ostrzeżenia."""
    text = "Region;Sprzedaż\n" + "".join(f"{PL} Północ {i};{i}\n" for i in range(rows))
    data = bom + text.encode(enc)          # utf-16 dostaje BOM od Pythona
    assert tabular.decode_bytes(data) == text


def test_decode_short_cp1250_csv_is_not_taken_for_baltic():
    data = "Region;Sprzedaż\nPółnoc;100\nPołudnie;ok. 5\nWschód;90\nZachód;130\n".encode("cp1250")
    (el,) = tabular.parse_csv(data, "x.csv")
    td = tabular.TableData.from_json(el.meta["table"])
    assert td.columns == ["Region", "Sprzedaż"] and [r[0] for r in td.rows] == ["Północ", "Południe", "Wschód", "Zachód"]


def test_table_card_describes_schema_not_values_dump():
    td = tabular.build_table("sprzedaż", ["Region", "Wartość"], [["A", "1"], ["B", "9"], ["A", "5"]])
    card = tabular.table_card(td, "Sprzedaż")
    assert "3 wierszy" in card and "zakres 1–9" in card and "A, B" in card


def test_parse_text_headings_lists_paragraphs():
    els = tabular.parse_text("# Tytuł\n\nPierwszy akapit tekstu.\n\n- punkt a\n- punkt b\n\nWSTĘP\n\nDrugi akapit.".encode(), "a.md")
    assert [(e.kind, e.text[:9]) for e in els] == [("heading", "Tytuł"), ("paragraph", "Pierwszy "), ("list", "- punkt a"),
                                                   ("heading", "WSTĘP"), ("paragraph", "Drugi aka")]


@pytest.mark.parametrize("sql", [
    "SELECT region, SUM(wartosc) FROM t_1 GROUP BY region",
    "WITH x AS (SELECT * FROM t_1) SELECT * FROM x",
    "SELECT * FROM t_1 UNION ALL SELECT * FROM t_1",
])
def test_guard_allows_read_only_queries(sql):
    validate_sql(sql, {"t_1"})


@pytest.mark.parametrize("sql", [
    "DROP TABLE t_1", "DELETE FROM t_1", "INSERT INTO t_1 VALUES (1)", "SELECT 1; SELECT 2", "COPY t_1 TO 'x.csv'",
    "SELECT * FROM read_csv('x.csv')", "SELECT * FROM read_parquet('x.parquet')", "SELECT read_text('C:/x.txt')",
    "SELECT * FROM t_other", "SELECT * FROM _tables", "SELECT * FROM t_1 a JOIN main._tables b ON 1=1",
    "SELECT * FROM other_db.t_1", "ATTACH 'x.db' AS y", "PRAGMA table_info('t_1')", "SELECT getenv('PATH')", "nie sql",
])
def test_guard_blocks_dangerous_or_foreign_queries(sql):
    with pytest.raises(SqlGuardError):
        validate_sql(sql, {"t_1"})


def test_safe_ident_polish_and_collisions():
    used: set[str] = set()
    assert safe_ident("Wartość (zł)", used, 0) == "wartosc_zl"
    assert safe_ident("wartosc zl", used, 1) == "wartosc_zl_2"
    assert safe_ident("2023", used, 2) == "k_2023"
    assert safe_ident("???", used, 3) == "kolumna_4"


def test_sql_store_roundtrip_is_scoped_to_document(svc):
    td = tabular.build_table("s", ["Region", "Wartość"], [["A", "10"], ["B", "5"], ["A", "7"]])
    svc.sql.register("docA", "t_a_1", td, "Sprzedaż")
    cols, rows = svc.sql.query("docA", "SELECT region, SUM(wartosc) AS s FROM t_a_1 GROUP BY region ORDER BY s DESC")
    assert cols == ["region", "s"] and rows == [["A", 17], ["B", 5]]
    with pytest.raises(SqlGuardError):
        svc.sql.query("docB", "SELECT * FROM t_a_1")  # inny dokument nie widzi tej tabeli
    assert svc.sql.delete_doc("docA") == 1 and svc.sql.tables_for("docA") == []


def test_sql_store_enforces_row_limit(svc):
    td = tabular.build_table("n", ["x"], [[str(i)] for i in range(500)])
    svc.sql.register("d", "t_n_1", td)
    _, rows = svc.sql.query("d", "SELECT x FROM t_n_1", limit=50)
    assert len(rows) == 50
