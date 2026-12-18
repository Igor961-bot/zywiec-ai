"""Blok 6 (część gęsta) — klient embeddingów OpenAI-kompatybilnych (multilingual-e5-large-instruct).

E5-instruct: zapytania dostają prefiks instrukcji, pasaże — surowy tekst. Limit wejścia to 512 tokenów:
przy błędzie długości tekst jest skracany i ponawiany, żeby ingest nigdy nie padał na pojedynczym chunku.
Wektory są cache'owane po (model, tekst), więc reindeks nie kosztuje wywołań."""
from __future__ import annotations

import hashlib
import re
import threading

import httpx
import numpy as np

from .cache import KVCache
from .config import settings
from .llm_client import LLMError, retry_policy

QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"
_ENGINE_MSG = ("Serwer embeddingów zgłosił awarię silnika (vLLM: „EngineCore encountered an issue”) — to błąd po stronie usługi, "
               "nie danych. Sprawdź logi poda e5; postęp jest zapisany w cache, ingest można wznowić po przywróceniu usługi.")


def _engine_crashed(body: str) -> bool:
    return "EngineCore" in body


class Embedder:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        s = settings
        base = (base_url if base_url is not None else s.embed_base_url).rstrip("/")
        if base and not base.endswith("/v1"):
            base += "/v1"
        self.base_url = base
        self.model = model or s.embed_model
        key = api_key if api_key is not None else s.embed_api_key
        headers = {"Content-Type": "application/json"}
        if key and key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(timeout=s.embed_timeout_s, headers=headers)
        self._cache: KVCache | None = None
        self._lock = threading.Lock()
        self.dim = 1024
        self.stats = {"requests": 0, "cache_hits": 0, "truncated": 0}

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def _cache_store(self) -> KVCache:
        if self._cache is None:
            self._cache = KVCache(settings.cache_dir / "embed.sqlite3")
        return self._cache

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.model}\x00{text}".encode("utf-8")).hexdigest()

    @retry_policy
    def _post(self, texts: list[str]) -> list[list[float]]:
        r = self._http.post(f"{self.base_url}/embeddings", json={"model": self.model, "input": texts})
        r.raise_for_status()
        with self._lock:
            self.stats["requests"] += 1
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def _embed_one_safe(self, text: str) -> list[float]:
        """Pojedynczy tekst; przy przekroczeniu limitu tokenów skracaj do skutku."""
        sanitized = False
        for _ in range(6):
            try:
                return self._post([text])[0]
            except httpx.HTTPStatusError as exc:
                body = exc.response.text
                if _engine_crashed(body):
                    raise LLMError(_ENGINE_MSG) from exc
                if exc.response.status_code == 400 and "maximum context length" in body:
                    text = text[: int(len(text) * 0.75)]
                    with self._lock:
                        self.stats["truncated"] += 1
                    continue
                if exc.response.status_code == 400 and not sanitized:
                    # inny błąd walidacji wejścia: usuń znaki sterujące/niedrukowalne i spróbuj raz jeszcze
                    text, sanitized = re.sub(r"[^\S\n]+|[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]", " ", text).strip() or ".", True
                    continue
                raise LLMError(f"Embeddingi: {exc.response.status_code} {body[:300]} (tekst: {text[:80]!r})") from exc
        raise LLMError("Nie udało się zakodować tekstu nawet po skróceniu")

    def _embed(self, texts: list[str], batch: int | None = None) -> np.ndarray:
        batch = batch or settings.embed_batch  # małe partie: współdzielone GPU z niewielkim budżetem pamięci
        if not self.available:
            raise LLMError("EMBED_BASE_URL nie jest skonfigurowany")
        keys = [self._key(t) for t in texts]
        cached = self._cache_store().get_many(list(dict.fromkeys(keys)))
        out: dict[str, np.ndarray] = {k: np.frombuffer(v, dtype=np.float32) for k, v in cached.items()}
        with self._lock:
            self.stats["cache_hits"] += sum(1 for k in keys if k in out)
        todo = [(k, t) for k, t in dict.fromkeys(zip(keys, texts)) if k not in out]
        for i in range(0, len(todo), batch):
            part = todo[i : i + batch]
            try:
                vecs = self._post([t for _, t in part])
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 400:
                    raise LLMError(f"Embeddingi: {exc.response.status_code} {exc.response.text[:200]}") from exc
                if _engine_crashed(exc.response.text):
                    raise LLMError(_ENGINE_MSG) from exc  # nie zasypuj padniętego serwera kolejnymi żądaniami
                vecs = [self._embed_one_safe(t) for _, t in part]  # któryś tekst za długi
            batch_fresh: dict[str, bytes] = {}
            for (k, _), v in zip(part, vecs):
                arr = np.asarray(v, dtype=np.float32)
                n = float(np.linalg.norm(arr))
                arr = arr / n if n else arr
                out[k] = arr
                batch_fresh[k] = arr.tobytes()
            self._cache_store().set_many(batch_fresh)  # zapis po każdej partii: przerwany ingest wznawia się bez liczenia od zera
        mat = np.vstack([out[k] for k in keys]) if keys else np.zeros((0, self.dim), dtype=np.float32)
        if mat.size:
            self.dim = mat.shape[1]
        return mat

    # ------------------------------------------------------------------ API
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, query: str, task: str = QUERY_TASK) -> np.ndarray:
        return self._embed([f"Instruct: {task}\nQuery: {query}"])[0]


_emb: Embedder | None = None
_emb_lock = threading.Lock()


def get_embedder() -> Embedder:
    global _emb
    with _emb_lock:
        if _emb is None:
            _emb = Embedder()
        return _emb
