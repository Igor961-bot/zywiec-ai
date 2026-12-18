"""Blok 13 — klient LLM (OpenAI-kompatybilne /v1, np. vLLM).

Cechy: retry z backoffem, limit współbieżności (GPU jest współdzielone), wymuszony JSON przez schemat
(`response_format=json_schema`, z fallbackiem na `json_object`), walidacja pydantic, liczniki tokenów
i opcjonalny trwały cache dla wywołań deterministycznych (ingest)."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .cache import KVCache
from .config import settings


class LLMError(RuntimeError):
    pass


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 425, 429, 500, 502, 503, 504)
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


retry_policy = retry(
    retry=retry_if_exception(is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)

_THINK = re.compile(r"<think>.*?</think>", re.S)
M = TypeVar("M", bound=BaseModel)


def _parse_json(text: str) -> dict[str, Any] | None:
    for candidate in (text, (re.search(r"\{.*\}", text, re.S) or [None])[0]):
        if candidate:
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


class LLMClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float | None = None):
        s = settings
        base = (base_url if base_url is not None else s.llm_base_url).rstrip("/")
        if base and not base.endswith("/v1"):
            base += "/v1"
        self.base_url = base
        self._model = model or s.llm_model
        key = api_key if api_key is not None else s.llm_api_key
        headers = {"Content-Type": "application/json"}
        if key and key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(timeout=timeout or s.llm_timeout_s, headers=headers)
        self._sem = threading.BoundedSemaphore(s.llm_max_concurrency)
        self._cache: KVCache | None = None
        self._lock = threading.Lock()
        self.usage: Counter[str] = Counter()

    # ------------------------------------------------------------------ pomocnicze
    @property
    def available(self) -> bool:
        return bool(self.base_url)

    @property
    def model(self) -> str:
        if not self._model:
            r = self._http.get(f"{self.base_url}/models")
            r.raise_for_status()
            self._model = r.json()["data"][0]["id"]
        return self._model

    def _cache_store(self) -> KVCache:
        if self._cache is None:
            self._cache = KVCache(settings.cache_dir / "llm.sqlite3")
        return self._cache

    def _count(self, **kv: int) -> None:
        with self._lock:
            self.usage.update(kv)

    @retry_policy
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._sem:
            r = self._http.post(f"{self.base_url}/chat/completions", json=payload)
        r.raise_for_status()
        return r.json()

    # ------------------------------------------------------------------ API
    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 512, temperature: float = 0.0,
             schema: dict[str, Any] | None = None, thinking: bool | None = None, cache: bool = False,
             accept: Callable[[str], bool] | None = None) -> str:
        """`accept` — walidator odpowiedzi: do cache trafia tylko tekst, który go przeszedł (zła odpowiedź nie utrwala się)."""
        if not self.available:
            raise LLMError("LLM_BASE_URL nie jest skonfigurowany")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": settings.llm_enable_thinking if thinking is None else thinking},
        }
        if schema is not None:
            # Standard OpenAI `json_schema` — egzekwowany przez vLLM (w tej wersji serwera `guided_json` jest po cichu ignorowane).
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}}
        key = ""
        if cache and temperature == 0:
            key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            hit = self._cache_store().get(key)
            if hit is not None:
                self._count(cache_hits=1)
                return hit.decode("utf-8")
        try:
            data = self._post(payload)
        except httpx.HTTPStatusError as exc:
            if schema is not None and exc.response.status_code in (400, 422):
                payload["response_format"] = {"type": "json_object"}  # serwer bez json_schema: poproś o zwykły JSON
                try:
                    data = self._post(payload)
                except httpx.HTTPError as exc2:
                    self._count(errors=1)
                    raise LLMError(f"LLM: {exc2}") from exc2
            else:
                self._count(errors=1)
                raise LLMError(f"LLM: {exc.response.status_code} {exc.response.text[:200]}") from exc
        except httpx.HTTPError as exc:
            self._count(errors=1)
            raise LLMError(f"LLM: {exc}") from exc
        usage = data.get("usage") or {}
        self._count(calls=1, prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0))
        msg = data["choices"][0]["message"]
        text = _THINK.sub("", msg.get("content") or "").strip()
        if not text:
            raise LLMError("LLM zwrócił pustą odpowiedź (możliwe obcięte rozumowanie — zwiększ max_tokens)")
        if key and (accept is None or accept(text)):
            self._cache_store().set(key, text.encode("utf-8"))
        return text

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int = 512,
                  cache: bool = False) -> dict[str, Any]:
        text = self.chat(messages, max_tokens=max_tokens, schema=schema, cache=cache, accept=lambda t: _parse_json(t) is not None)
        parsed = _parse_json(text)
        if parsed is None:  # np. cache sprzed poprawki albo serwer bez json_schema: jedna ponowna próba z odrobiną losowości
            text = self.chat(messages, max_tokens=max_tokens, schema=schema, temperature=0.3, cache=False)
            parsed = _parse_json(text)
        if parsed is None:
            raise LLMError(f"LLM nie zwrócił poprawnego JSON-a: {text[:200]!r}")
        return parsed

    def chat_model(self, messages: list[dict[str, str]], model_cls: type[M], *, max_tokens: int = 512,
                   cache: bool = False) -> M:
        """Odpowiedź walidowana schematem pydantic (ten sam schemat idzie do guided decoding)."""
        raw = self.chat_json(messages, model_cls.model_json_schema(), max_tokens=max_tokens, cache=cache)
        try:
            return model_cls.model_validate(raw)
        except ValidationError as exc:
            raise LLMError(f"Odpowiedź niezgodna ze schematem {model_cls.__name__}: {exc.errors()[:2]}") from exc

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.usage)


_llm: LLMClient | None = None
_llm_lock = threading.Lock()


def get_llm() -> LLMClient:
    global _llm
    with _llm_lock:
        if _llm is None:
            _llm = LLMClient()
        return _llm
