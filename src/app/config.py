"""Konfiguracja backendu loadera. Wszystko z `.env` (klucze opcjonalne, rozsądne domyślne)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent  # katalog `src/`
load_dotenv(BASE_DIR / ".env")

# Zmiana tej wartości zmienia deterministyczne identyfikatory chunków (patrz chunker.py)
# i unieważnia cache wzbogacania.
LOADER_VERSION = "demo-0.2"


def _str(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _int(key: str, default: int) -> int:
    try:
        return int(_str(key, str(default)))
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(_str(key, str(default)))
    except ValueError:
        return default


def _bool(key: str, default: bool) -> bool:
    return _str(key, str(default)).lower() in {"1", "true", "yes", "tak", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM w pętli (profiler, wzbogacanie, routing, odpowiedź) ---
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_s: float
    llm_enable_thinking: bool
    llm_max_concurrency: int
    # --- embeddingi ---
    embed_base_url: str
    embed_model: str
    embed_api_key: str
    embed_timeout_s: float
    embed_max_tokens: int
    embed_batch: int
    tokens_per_word: float
    # --- reranker ---
    rerank_url: str
    rerank_model: str
    rerank_api_key: str
    rerank_min_score: float
    # --- agent ---
    agent_max_steps: int
    compact_max_tokens: int
    final_answer_max_tokens: int
    retrieval_top_k: int
    # --- baza wektorowa ---
    qdrant_url: str
    qdrant_api_key: str
    # --- parsowanie ---
    docling_artifacts_path: str
    docling_ocr: bool
    max_upload_mb: int
    # --- wzbogacanie (blok 4) ---
    enrich_mode: str  # auto | off | all
    enrich_workers: int
    enrich_max_chunks: int  # 0 = bez limitu
    # --- obrazy (na razie pomijane) ---
    vlm_enabled: bool
    vlm_base_url: str
    vlm_model: str
    # --- chunkowanie adaptacyjne (IDI) ---
    chunk_min_words: int
    chunk_max_words: int
    overlap_min_ratio: float
    overlap_max_ratio: float
    table_sqlite_min_rows: int
    # --- ścieżki ---
    data_dir: Path

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def ir_dir(self) -> Path:
        return self.data_dir / "ir"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def parquet_dir(self) -> Path:
        return self.data_dir / "parquet"

    @property
    def catalog_url(self) -> str:
        return os.getenv("CATALOG_URL") or f"sqlite:///{(self.data_dir / 'catalog.sqlite3').as_posix()}"

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "tables.duckdb"

    @property
    def embed_collection(self) -> str:
        return "chunks__" + "".join(c if c.isalnum() else "_" for c in self.embed_model)

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(_str("DATA_DIR", str(BASE_DIR / "data")))
        return cls(
            llm_base_url=_str("LLM_BASE_URL"),
            llm_model=_str("LLM_MODEL"),
            llm_api_key=_str("LLM_API_KEY", "EMPTY"),
            llm_timeout_s=_float("LLM_TIMEOUT_S", 120),
            llm_enable_thinking=_bool("REASONING_ENABLE_THINKING", False),
            llm_max_concurrency=_int("LLM_MAX_CONCURRENCY", 8),
            embed_base_url=_str("EMBED_BASE_URL"),
            embed_model=_str("EMBED_MODEL", "multilingual-e5"),
            embed_api_key=_str("EMBED_API_KEY", "EMPTY"),
            embed_timeout_s=_float("EMBED_TIMEOUT_S", 60),
            embed_max_tokens=_int("EMBED_MAX_TOKENS", 512),
            embed_batch=max(1, _int("EMBED_BATCH", 8)),
            tokens_per_word=_float("TOKENS_PER_WORD", 1.9),
            rerank_url=_str("RERANK_URL"),
            rerank_model=_str("RERANK_MODEL", "bge-reranker-v2"),
            rerank_api_key=_str("RERANK_API_KEY", "dummy"),
            rerank_min_score=_float("RERANK_MIN_SCORE", 0.2),
            agent_max_steps=_int("AGENT_MAX_STEPS", 3),
            compact_max_tokens=_int("COMPACT_MAX_TOKENS", 256),
            final_answer_max_tokens=_int("FINAL_ANSWER_MAX_TOKENS", 900),
            retrieval_top_k=_int("RETRIEVAL_TOP_K", 8),
            qdrant_url=_str("QDRANT_URL"),
            qdrant_api_key=_str("QDRANT_API_KEY"),
            # uwaga: prefiks DOCLING_ jest zarezerwowany przez samą bibliotekę (pusta wartość psuje ścieżkę modeli)
            docling_artifacts_path=_str("PARSER_MODELS_DIR"),
            docling_ocr=_bool("PARSER_OCR", False),
            max_upload_mb=_int("MAX_UPLOAD_MB", 200),
            enrich_mode=_str("ENRICH_MODE", "auto").lower(),
            enrich_workers=_int("ENRICH_WORKERS", 8),
            enrich_max_chunks=_int("ENRICH_MAX_CHUNKS", 0),
            vlm_enabled=_bool("VLM_ENABLED", False),
            vlm_base_url=_str("VLM_BASE_URL"),
            vlm_model=_str("VLM_MODEL"),
            chunk_min_words=_int("CHUNK_MIN_WORDS", 90),
            chunk_max_words=_int("CHUNK_MAX_WORDS", 220),
            overlap_min_ratio=_float("OVERLAP_MIN_RATIO", 0.08),
            overlap_max_ratio=_float("OVERLAP_MAX_RATIO", 0.22),
            table_sqlite_min_rows=_int("TABLE_SQLITE_MIN_ROWS", 4),
            data_dir=data_dir,
        )


settings = Settings.from_env()
