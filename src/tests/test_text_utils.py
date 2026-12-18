from app.ingestion.extractor import clean_elements, fix_dropcap, sniff, UnsupportedFormat
from app.models import PARAGRAPH, Element
from app.text_utils import (count_words, density_score, est_tokens, normalize_text, slugify, sparse_vector, split_sentences,
                            stem, stems)
import pytest


def test_normalize_removes_pdf_artifacts():
    raw = "Do roku 1990 ubez­pie­czenia \x02 ﬁnanse​"
    assert normalize_text(raw) == "Do roku 1990 ubezpieczenia finanse"


def test_normalize_dehyphenates_line_breaks_only_before_lowercase():
    assert normalize_text("ubezpie-\nczenia społeczne") == "ubezpieczenia społeczne"
    assert normalize_text("Polsko-\nAmerykańska") == "Polsko-\nAmerykańska"  # wielka litera: to nie łamanie wyrazu


def test_fix_dropcap_joins_unambiguous_letters_only():
    assert fix_dropcap("K ilka miesięcy wcześniej") == ("Kilka miesięcy wcześniej", True)
    assert fix_dropcap("W okresie transformacji") == ("W okresie transformacji", False)  # „W" to także przyimek


def test_clean_elements_drops_empty_and_counts():
    els, st = clean_elements([Element(kind=PARAGRAPH, text="    "), Element(kind=PARAGRAPH, text="D ziecko idzie")])
    assert [e.text for e in els] == ["Dziecko idzie"] and st == {"dropcaps_fixed": 1, "empty_dropped": 1}


def test_stemmer_merges_polish_inflections():
    assert stem("rehabilitacyjnych") == stem("rehabilitacja") == "rehabi"
    assert stem("2023") == "2023" and stem("kasa") == "kasa"
    assert "w" not in stems("w domu") and "domu" in stems("w domu")


def test_sparse_vector_is_deterministic_and_query_weights_are_flat():
    a = sparse_vector("rehabilitacja dzieci rolników rehabilitacja")
    assert a == sparse_vector("rehabilitacja dzieci rolników rehabilitacja")
    assert a[0] == sorted(a[0])
    q = sparse_vector("rehabilitacja dzieci", query=True)
    assert set(q[1]) == {1.0}
    assert max(a[1]) > 1.0  # powtórzony termin ma wyższą wagę, ale nasyconą (nie 2x)
    assert max(a[1]) < 2.0


def test_density_orders_concrete_text_above_filler():
    concrete = ("Krok 1: zamknij zawór V-12 i sprawdź ciśnienie 2,5 bar w zbiorniku T-4. Krok 2: otwórz zawór V-14, "
                "odczekaj 30 s i zapisz temperaturę 78 °C w dzienniku. Krok 3: wyłącz pompę P-7 i zgłoś awarię do UR.")
    filler = ("Nasza firma od lat konsekwentnie dąży do tego, aby w sposób dynamiczny się rozwijać i być tym, "
              "który jest na rynku jednym z tych, którzy to potrafią, co jest dla nas bardzo ważne i to właśnie dlatego robimy to tak, jak robimy.")
    assert density_score(concrete) > density_score(filler)
    assert 0.0 <= density_score(filler) <= 1.0


def test_token_estimate_and_words():
    assert count_words("Ala ma kota, 3 psy.") == 5
    assert est_tokens("a b c d", 2.0) == 10


def test_split_sentences_keeps_abbreviation_free_boundaries():
    assert split_sentences("Pierwsze zdanie. Drugie zdanie! Trzecie?") == ["Pierwsze zdanie.", "Drugie zdanie!", "Trzecie?"]


def test_slugify_handles_polish_diacritics():
    assert slugify("Żywiec – Instrukcja_BHP (2024).pdf") == "zywiec_instrukcja_bhp_2024_pdf"


def test_sniff_validates_signature_not_just_extension():
    assert sniff("a.pdf", b"%PDF-1.7 ...") == ".pdf"
    with pytest.raises(UnsupportedFormat):
        sniff("a.pdf", b"<html>to nie pdf</html>")
    with pytest.raises(UnsupportedFormat):
        sniff("a.docx", b"nie zip")
    with pytest.raises(UnsupportedFormat):
        sniff("a.exe", b"MZ")
