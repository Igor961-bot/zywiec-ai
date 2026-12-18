"""Wspólne fixtury testów. Testy NIGDY nie dotykają sieci: adresy modeli są puste, a LLM/embedder/reranker to atrapy.
Prawdziwe są magazyny (SQLite, DuckDB, Qdrant w pamięci) — dzięki temu testujemy własny kod, nie mocki."""
import os
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="zdl_tests_")
os.environ.update({"DATA_DIR": _TMP, "LLM_BASE_URL": "", "EMBED_BASE_URL": "", "RERANK_URL": "", "QDRANT_URL": "",
                   "ENRICH_MODE": "auto", "TABLE_SQLITE_MIN_ROWS": "2"})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from app.services import Services, set_services  # noqa: E402
from app.store.catalog import Catalog  # noqa: E402
from app.store.ir_store import IRStore  # noqa: E402
from app.store.sql_store import SqlStore  # noqa: E402
from app.store.vector_store import VectorStore  # noqa: E402
from app.text_utils import stems  # noqa: E402

DIM = 64


def _vec(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for s in stems(text):
        v[zlib.crc32(s.encode()) % DIM] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n else v


class FakeEmbedder:
    dim = DIM
    available = True

    def __init__(self):
        self.stats = {"requests": 0, "cache_hits": 0, "truncated": 0}

    def embed_passages(self, texts):
        self.stats["requests"] += 1
        return np.vstack([_vec(t) for t in texts]) if texts else np.zeros((0, DIM), dtype=np.float32)

    def embed_query(self, q):
        return _vec(q)


class FakeReranker:
    available = True

    def __init__(self):
        self.force_score: float | None = None  # wymuszenie niskiej pewności w teście

    def rerank(self, query, documents, top_n=None):
        q = set(stems(query))
        out = []
        for i, d in enumerate(documents):
            ds = set(stems(d))
            s = len(q & ds) / (len(q) or 1)  # pokrycie pytania przez fragment: bimodalne jak cross-encoder (trafny ~1, obcy ~0)
            out.append((i, self.force_score if self.force_score is not None else s))
        return sorted(out, key=lambda x: -x[1])[: top_n or len(documents)]


class FakeLLM:
    available = True

    def __init__(self):
        self.usage: Counter = Counter()
        self.intent = "fakty"
        self.sql_attempts: list[str] = ["SELECT 1"]
        self.calls: list[dict] = []

    def snapshot(self):
        return dict(self.usage)

    def chat_json(self, messages, schema, max_tokens=512, cache=False):
        props = set(schema.get("properties", {}))
        self.calls.append({"kind": "json", "props": props, "messages": messages})
        self.usage["calls"] += 1
        if "archetype" in props:
            return {"title": "Instrukcja testowa", "archetype": "instrukcja_sop", "language": "pl",
                    "summary": "Testowe streszczenie dokumentu.", "topics": ["produkcja", "nie_ma_takiego"],
                    "entities": ["Żywiec"], "period": "", "proposed_topics": []}
        if "propositions" in props:
            return {"propositions": ["Teza testowa."], "questions": ["Pytanie testowe?"], "salience": 0.9}
        if "intent" in props:
            user = messages[-1]["content"]
            q = user.split("Nowe pytanie:")[-1].strip()
            return {"intent": self.intent, "query": q, "topics": []}
        if "sql" in props:
            sql = self.sql_attempts.pop(0) if len(self.sql_attempts) > 1 else self.sql_attempts[0]
            return sql if isinstance(sql, dict) else {"answerable": True, "sql": sql}
        raise AssertionError(f"nieoczekiwany schemat: {props}")

    def chat(self, messages, max_tokens=512, temperature=0.0, **kw):
        self.calls.append({"kind": "chat", "messages": messages})
        self.usage["calls"] += 1
        return "Odpowiedź na podstawie źródła [1]."


@pytest.fixture
def svc(tmp_path):
    s = Services(
        llm=FakeLLM(), embedder=FakeEmbedder(), reranker=FakeReranker(),
        vectors=VectorStore(dim=DIM, client=QdrantClient(":memory:"), collection="test"),
        sql=SqlStore(tmp_path / "t.duckdb"), catalog=Catalog(f"sqlite:///{(tmp_path / 'c.sqlite3').as_posix()}"),
        ir=IRStore(tmp_path / "ir", tmp_path / "raw"),
    )
    set_services(s)
    yield s
    set_services(None)
