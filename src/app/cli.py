"""CLI do pracy z loaderem bez frontu:  python -m app.cli ingest <plik> | ask "<pytanie>" [--doc ID] | docs | ..."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="zaindeksuj plik")
    p.add_argument("path")
    p = sub.add_parser("ask", help="zadaj pytanie")
    p.add_argument("question")
    p.add_argument("--doc")
    p = sub.add_parser("search", help="samo wyszukiwanie (bez LLM): hybryda + reranker")
    p.add_argument("query")
    p.add_argument("--doc")
    p.add_argument("-k", type=int, default=8)
    sub.add_parser("docs", help="lista dokumentów w katalogu")
    p = sub.add_parser("reindex", help="odbuduj indeks z magazynu IR")
    p.add_argument("doc")
    p = sub.add_parser("delete", help="usuń dokument ze wszystkich magazynów")
    p.add_argument("doc")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "urllib3", "docling", "RapidOCR"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from .services import get_services

    if args.cmd == "ingest":
        from .ingestion.pipeline import ingest_bytes

        path = Path(args.path)
        _print(ingest_bytes(path.name, path.read_bytes(), progress=lambda s, i: None))
    elif args.cmd == "ask":
        from .agent.orchestrator import AgentOrchestrator

        res = AgentOrchestrator().ask(args.question, session_id="cli", doc_id=args.doc)
        print(res["answer"])
        print("\n--- ślad ---")
        _print(res.get("trace", {}))
    elif args.cmd == "search":
        from .agent.orchestrator import AgentOrchestrator

        for h in AgentOrchestrator().retrieve(args.query, doc_id=args.doc, top_k=args.k)["hits"]:
            print(f"{h['rerank_score']:.3f}  str.{h['page']}  {h['breadcrumb'][:60]}  |  {h['snippet'][:110]!r}")
    elif args.cmd == "docs":
        _print([{k: d[k] for k in ("doc_id", "title", "archetype", "status", "is_current", "version", "n_chunks")}
                for d in get_services().catalog.list(current_only=False)])
    elif args.cmd == "reindex":
        from .ingestion.pipeline import reindex

        _print(reindex(args.doc))
    elif args.cmd == "delete":
        from .ingestion.pipeline import delete_document

        _print({"deleted": delete_document(args.doc)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
