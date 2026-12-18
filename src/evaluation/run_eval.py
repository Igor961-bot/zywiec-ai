"""Ewaluacja jakości wyszukiwania na zestawie wzorcowym (blok 14) — bramka regresji dla każdej zmiany.

    python -m evaluation.run_eval evaluation/golden_krus.jsonl --doc <doc_id> [--min-hit 0.8] [--k 8]

Format wiersza JSONL:
  {"id": "q1", "question": "...", "evidence": ["37 874"], "pages": [41], "answerable": true}
`evidence` — fragmenty tekstu, które MUSZĄ wystąpić w trafnym chunku (odporne na zmianę podziału na chunki);
`answerable: false` — pytanie spoza dokumentu: system powinien odmówić (niski wynik rerankera), a nie zgadywać.
Raport porównuje wariant z rerankerem i sam retrieval hybrydowy, żeby widać było, czy dana warstwa się opłaca."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from app.agent.orchestrator import AgentOrchestrator
from app.config import settings
from app.text_utils import normalize_text


def _norm(s: str) -> str:
    return normalize_text(s).lower().replace("\n", " ")


def load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def relevant(hit_text: str, q: dict) -> bool:
    return all(_norm(e) in _norm(hit_text) for e in q["evidence"])


def evaluate(orch: AgentOrchestrator, questions: list[dict], doc_id: str | None, k: int, use_rerank: bool) -> dict:
    rows, refusals = [], []
    for q in questions:
        r = orch.retrieve(q["question"], doc_id=doc_id, top_k=k, use_rerank=use_rerank)
        scored = r["scored"]
        if not q.get("answerable", True):
            best = scored[0][1] if scored else 0.0
            refusals.append({"id": q["id"], "best": best, "refused": use_rerank and best < settings.rerank_min_score})
            continue
        rank = next((i + 1 for i, (h, _) in enumerate(scored) if relevant(h.chunk.text, q)), None)
        rows.append({"id": q["id"], "rank": rank, "top_page": scored[0][0].chunk.page if scored else None, "pages": q.get("pages")})
    n = len(rows) or 1
    hit = lambda m: sum(1 for r in rows if r["rank"] and r["rank"] <= m) / n  # noqa: E731
    return {"n": len(rows), "hit@1": hit(1), "hit@3": hit(3), f"hit@{k}": hit(k),
            "mrr": statistics.fmean((1 / r["rank"]) if r["rank"] else 0 for r in rows) if rows else 0.0,
            "misses": [r for r in rows if not r["rank"]], "refusals": refusals}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("--doc")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-hit", type=float, default=0.0, help="próg hit@k; poniżej kod wyjścia 1 (bramka CI)")
    args = ap.parse_args()
    qs = load(Path(args.golden))
    orch = AgentOrchestrator()
    results = {name: evaluate(orch, qs, args.doc, args.k, rr) for name, rr in (("hybryda+reranker", True), ("hybryda", False))}
    key = f"hit@{args.k}"
    print(f"{'wariant':<18}{'n':>3}{'hit@1':>8}{'hit@3':>8}{key:>8}{'MRR':>8}")
    for name, r in results.items():
        print(f"{name:<18}{r['n']:>3}{r['hit@1']:>8.2f}{r['hit@3']:>8.2f}{r[key]:>8.2f}{r['mrr']:>8.2f}")
    full = results["hybryda+reranker"]
    for m in full["misses"]:
        print(f"  PUDŁO {m['id']}: strona 1. trafienia {m['top_page']}, oczekiwane strony {m['pages']}")
    for rf in full["refusals"]:
        print(f"  pytanie spoza dokumentu {rf['id']}: najlepszy wynik {rf['best']:.4f} -> {'odmowa OK' if rf['refused'] else 'ZGADUJE (próg za niski?)'}")
    bad_refusals = [r for r in full["refusals"] if not r["refused"]]
    return 0 if full[key] >= args.min_hit and not bad_refusals else 1


if __name__ == "__main__":
    sys.exit(main())
