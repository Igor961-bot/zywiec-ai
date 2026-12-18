from app.config import settings
from app.ingestion.chunker import build_chunks, build_index_text, effective_limits
from app.models import HEADING, LIST, PARAGRAPH, TABLE, DocProfile, Element
from app.ingestion import tabular
from app.text_utils import count_words, est_tokens, split_sentences

PROFILE = DocProfile(archetype="publikacja_monografia", title="Dokument")
SHA = "a" * 64


def para(text, page=1):
    return Element(kind=PARAGRAPH, text=text, page=page)


def head(text, level=1):
    return Element(kind=HEADING, text=text, level=level, page=1)


def sentences(n, start=0):
    return " ".join(f"Zdanie numer {i} opisuje fakt o ubezpieczeniach rolników w {1990 + i % 30} roku." for i in range(start, start + n))


def build(els, profile=PROFILE):
    return build_chunks(els, profile, "doc", SHA)


def test_ids_are_deterministic_and_unique():
    els = [head("A"), para(sentences(60)), head("B"), para(sentences(10)), para(sentences(10))]  # powtórzony akapit w B
    a, b = build(els), build(els)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)


def test_id_tracks_content_and_stays_stable_for_untouched_chunks():
    base = sentences(60)
    a = build([head("A"), para(base)])
    edited = build([head("A"), para(base.replace("numer 0 ", "numer 0 (zmienione) ", 1))])
    assert a[0].chunk_id != edited[0].chunk_id                 # zmiana treści = nowe ID
    appended = build([head("A"), para(base + " Dodatek na końcu.")])
    assert a[0].chunk_id == appended[0].chunk_id               # dopisek na końcu nie rusza wcześniejszych chunków


def test_chunks_respect_embedding_token_budget():
    _, max_w = effective_limits()
    chunks = build([head("A"), para(sentences(400))])
    assert len(chunks) > 3
    for c in chunks:
        assert count_words(c.text) <= max_w + max_w * settings.overlap_max_ratio + 2  # twardy limit + ewentualny overlap
        assert est_tokens(build_index_text(c), settings.tokens_per_word) <= settings.embed_max_tokens


def test_no_content_is_lost():
    text = sentences(120)
    chunks = build([head("A"), para(text)])
    joined = " ".join(c.text for c in chunks)
    assert all(s in joined for s in split_sentences(text))


def test_breadcrumb_follows_heading_hierarchy():
    chunks = build([head("Rozdział", 1), head("Podrozdział", 2), para(sentences(30)), head("Inny rozdział", 1), para(sentences(30))])
    assert chunks[0].breadcrumb == "Dokument > Rozdział > Podrozdział"
    assert chunks[-1].breadcrumb == "Dokument > Inny rozdział"


def test_admonition_stays_with_following_step():
    els = [head("Procedura"), para(sentences(50)), para("UWAGA: nie otwieraj zaworu pod ciśnieniem."),
           para("Krok 5: zamknij zawór główny i zapisz odczyt."), para(sentences(50, 100))]
    chunks = build(els)
    holder = [c for c in chunks if "UWAGA" in c.text]
    assert holder and "Krok 5" in holder[0].text


def test_list_is_not_split_when_it_fits():
    items = "\n".join(f"{i}. Wykonaj czynność numer {i} i potwierdź wynik." for i in range(1, 9))
    chunks = build([head("Kroki"), para(sentences(5)), Element(kind=LIST, text=items, page=1)])
    assert any(all(f"czynność numer {i}" in c.text for i in range(1, 9)) for c in chunks)


def test_tiny_section_is_merged_into_next_not_orphaned():
    chunks = build([head("Wstęp"), para("Krótko."), head("Treść"), para(sentences(40))])
    assert all(count_words(c.text) > 10 for c in chunks)
    assert "Wstęp" in chunks[0].text and "Krótko." in chunks[0].text  # nic nie zginęło


def test_last_tiny_section_is_kept():
    chunks = build([head("A"), para(sentences(40)), head("B"), para("Końcówka.")])
    assert "Końcówka." in " ".join(c.text for c in chunks)


def test_table_becomes_table_chunk_with_stable_table_id():
    td = tabular.build_table("sprzedaż", ["Region", "Wartość"], [["A", "1"], ["B", "2"], ["C", "3"], ["D", "4"]])
    el = Element(kind=TABLE, text="", page=3, meta={"title": "Sprzedaż", "table": td.to_json(), "n_rows": 4})
    chunks = build([head("Dane"), para(sentences(20)), el])
    t = [c for c in chunks if c.kind == "table"]
    assert len(t) == 1 and t[0].facets["table_id"] == el.meta["table_id"] == f"t_{SHA[:8]}_1"
    assert "4 wierszy" in t[0].text and t[0].page == 3


def test_neighbor_links_are_consistent():
    chunks = build([head("A"), para(sentences(300))])
    assert chunks[0].prev_id == "" and chunks[-1].next_id == ""
    for a, b in zip(chunks, chunks[1:]):
        assert a.next_id == b.chunk_id and b.prev_id == a.chunk_id


def test_facets_and_metadata_propagate_to_every_chunk():
    p = DocProfile(archetype="instrukcja_sop", title="SOP", topics=["produkcja"])
    for c in build_chunks([head("A"), para(sentences(100))], p, "doc", SHA):
        assert c.facets["archetype"] == "instrukcja_sop" and c.facets["topics"] == ["produkcja"] and c.doc_id == "doc"


def test_dense_documents_get_finer_chunks_than_filler():
    dense = " ".join(f"Krok {i}: zamknij zawór V-{i} i sprawdź ciśnienie {2 + i / 10} bar w zbiorniku T-{i}." for i in range(1, 120))
    filler = " ".join("Nasza firma od lat dąży do tego, aby w sposób dynamiczny się rozwijać i być tym, który jest na rynku."
                      for _ in range(60))
    d = build_chunks([head("A"), para(dense)], DocProfile(archetype="instrukcja_sop", title="SOP"), "d", SHA)
    f = build_chunks([head("A"), para(filler)], DocProfile(archetype="publikacja_monografia", title="PR"), "f", SHA)
    assert sum(map(count_words, (c.text for c in d))) / len(d) < sum(map(count_words, (c.text for c in f))) / len(f)


def test_empty_input_gives_no_chunks():
    assert build([]) == [] and build([head("Tylko nagłówek")]) == []
