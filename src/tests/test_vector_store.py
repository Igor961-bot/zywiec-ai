import numpy as np

from app.models import Chunk
from app.store.vector_store import rrf
from app.text_utils import sparse_vector


def mk(doc, i, text, **kw):
    return Chunk(chunk_id=f"{doc}_{i}", doc_id=doc, kind="text", text=text, breadcrumb=f"{doc} > s{i}", page=i, section_id="s0",
                 seq=i, facets={"archetype": "inny", "topics": kw.pop("topics", [])}, **kw)


def put(svc, chunks):
    dense = svc.embedder.embed_passages([c.text for c in chunks])
    svc.vectors.upsert(chunks, dense, [sparse_vector(c.text) for c in chunks])


def search(svc, q, **kw):
    return svc.vectors.search(svc.embedder.embed_query(q), sparse_vector(q, query=True), **kw)


def test_rrf_rewards_agreement_between_rankings():
    s = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert s["a"] == s["b"] > s["c"] == s["d"]
    assert rrf([["x"], ["x"]])["x"] > rrf([["x"]])["x"]


def test_hybrid_search_finds_relevant_chunk_and_roundtrips_payload(svc):
    put(svc, [mk("d1", 1, "turnusy rehabilitacyjne dla dzieci rolników"), mk("d1", 2, "umowa dzierżawy maszyn rolniczych"),
              mk("d1", 3, "regulamin konkursu dla dziennikarzy")])
    hits = search(svc, "rehabilitacja dzieci", k=3)
    assert hits[0].chunk.chunk_id == "d1_1"
    assert hits[0].chunk.page == 1 and hits[0].chunk.facets["archetype"] == "inny"


def test_doc_filter_and_current_flag(svc):
    put(svc, [mk("A", 1, "turnusy rehabilitacyjne"), mk("B", 1, "turnusy rehabilitacyjne")])
    assert {h.chunk.doc_id for h in search(svc, "turnusy rehabilitacyjne", k=5)} == {"A", "B"}
    assert {h.chunk.doc_id for h in search(svc, "turnusy rehabilitacyjne", k=5, doc_id="A")} == {"A"}
    svc.vectors.set_current("A", False)  # aktualizacja payloadu, bez ponownego liczenia embeddingów
    assert {h.chunk.doc_id for h in search(svc, "turnusy rehabilitacyjne", k=5)} == {"B"}
    assert {h.chunk.doc_id for h in search(svc, "turnusy rehabilitacyjne", k=5, current_only=False)} == {"A", "B"}


def test_topic_filter(svc):
    put(svc, [mk("A", 1, "zawór ciśnienie", topics=["produkcja"]), mk("A", 2, "zawór ciśnienie", topics=["finanse"])])
    assert [h.chunk.chunk_id for h in search(svc, "zawór", k=5, topics=["finanse"])] == ["A_2"]


def test_upsert_is_idempotent_and_delete_doc_removes_all(svc):
    c = [mk("A", 1, "tekst pierwszy"), mk("A", 2, "tekst drugi")]
    put(svc, c)
    put(svc, c)
    assert svc.vectors.count() == 2
    svc.vectors.delete_doc("A")
    assert svc.vectors.count() == 0


def test_get_many_and_doc_chunks_order(svc):
    put(svc, [mk("A", i, f"fragment numer {i}") for i in (3, 1, 2)])
    assert [c.seq for c in svc.vectors.doc_chunks("A")] == [1, 2, 3]
    got = svc.vectors.get_many(["A_1", "A_3", "nie_ma"])
    assert set(got) == {"A_1", "A_3"}


def test_empty_sparse_query_still_works(svc):
    put(svc, [mk("A", 1, "turnusy")])
    hits = svc.vectors.search(svc.embedder.embed_query("turnusy"), ([], []), k=3)
    assert hits and isinstance(hits[0].score, float) and np.isfinite(hits[0].score)
