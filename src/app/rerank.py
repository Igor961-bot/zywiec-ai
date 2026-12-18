"""Reranker (bge-reranker-v2-m3) — endpoint w formacie Cohere/vLLM `/v1/rerank`.

Wyniki są znormalizowane (sigmoid), więc nadają się do progu „brak odpowiedzi w dokumentach"."""
from __future__ import annotations

import threading

import httpx

from .config import settings
from .llm_client import LLMError, retry_policy


class Reranker:
    def __init__(self, url: str | None = None, model: str | None = None, api_key: str | None = None):
        s = settings
        self.url = (url if url is not None else s.rerank_url).rstrip("/")
        self.model = model or s.rerank_model
        key = api_key if api_key is not None else s.rerank_api_key
        headers = {"Content-Type": "application/json"}
        if key and key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(timeout=60, headers=headers)

    @property
    def available(self) -> bool:
        return bool(self.url)

    @retry_policy
    def _post(self, payload: dict) -> dict:
        r = self._http.post(self.url, json=payload)
        r.raise_for_status()
        return r.json()

    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[tuple[int, float]]:
        """Zwraca [(indeks_dokumentu, wynik)] malejąco wg trafności."""
        if not documents:
            return []
        if not self.available:
            raise LLMError("RERANK_URL nie jest skonfigurowany")
        payload = {"model": self.model, "query": query, "documents": documents, "top_n": top_n or len(documents)}
        try:
            data = self._post(payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Reranker: {exc}") from exc
        res = [(int(r["index"]), float(r["relevance_score"])) for r in data.get("results", [])]
        return sorted(res, key=lambda x: -x[1])


_rr: Reranker | None = None
_rr_lock = threading.Lock()


def get_reranker() -> Reranker:
    global _rr
    with _rr_lock:
        if _rr is None:
            _rr = Reranker()
        return _rr
