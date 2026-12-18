"""Kontener zależności (modele + magazyny). Produkcyjnie budowany z konfiguracji, w testach podmieniany atrapami
(`set_services`), dzięki czemu potok i agenta da się testować bez sieci i GPU."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


@dataclass
class Services:
    llm: Any
    embedder: Any
    reranker: Any
    vectors: Any
    sql: Any
    catalog: Any
    ir: Any


_svc: Services | None = None
_lock = threading.Lock()


def get_services() -> Services:
    global _svc
    with _lock:
        if _svc is None:
            from .embeddings import get_embedder
            from .llm_client import get_llm
            from .rerank import get_reranker
            from .store.catalog import get_catalog
            from .store.ir_store import IRStore
            from .store.sql_store import get_sql_store
            from .store.vector_store import get_vector_store

            _svc = Services(llm=get_llm(), embedder=get_embedder(), reranker=get_reranker(),
                            vectors=get_vector_store(), sql=get_sql_store(), catalog=get_catalog(), ir=IRStore())
        return _svc


def set_services(svc: Services | None) -> None:
    global _svc
    with _lock:
        _svc = svc
