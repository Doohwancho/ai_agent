"""Retrieval-only evaluation: does the right page come back? No LLM, no cost."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime

from ragbench.config import QUESTIONS_PATH, RESULTS_DIR
from ragbench.data import read_jsonl, write_jsonl
from ragbench.index import DenseRetriever
from ragbench.metrics import average, page_metrics, ranked_pages

KS = (1, 5, 10, 20)
CHUNK_DEPTH = 200  # chunks fetched before collapsing to pages, enough to fill 20 distinct pages


def run(index_name: str = "dense-bge-m3-300") -> dict:
    questions = read_jsonl(QUESTIONS_PATH)
    retriever = DenseRetriever(index_name)

    t0 = time.perf_counter()
    qvecs = retriever.embed_queries([q["question"] for q in questions])
    t_embed = time.perf_counter() - t0
    t0 = time.perf_counter()
    all_hits = retriever.search_vectors(qvecs, CHUNK_DEPTH)
    t_search = time.perf_counter() - t0

    rows = []
    for q, hits in zip(questions, all_hits):
        gold = {(e["doc"], e["page"]) for e in q["evidence"]}
        ranked = ranked_pages(hits)
        m = page_metrics(ranked, gold, KS)
        rows.append(
            {
                "id": q["id"],
                "question_type": q["question_type"],
                **m,
                "gold": sorted(gold),
                "top5": ranked[:5],
            }
        )

    metric_keys = [k for k in rows[0] if k not in {"id", "question_type", "gold", "top5"}]
    summary = {
        "index": index_name,
        "n": len(rows),
        "overall": average([{k: r[k] for k in metric_keys} for r in rows]),
        "by_type": {},
        "latency_ms_per_query": {
            "embed": 1000 * t_embed / len(rows),
            "search": 1000 * t_search / len(rows),
        },
    }
    groups = defaultdict(list)
    for r in rows:
        groups[r["question_type"]].append({k: r[k] for k in metric_keys})
    summary["by_type"] = {t: average(g) for t, g in sorted(groups.items())}

    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-retrieval-{index_name}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "per_question.jsonl", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"saved {out}")
    return summary


def print_summary(s: dict) -> None:
    o = s["overall"]
    print(f"\n[{s['index']}] n={s['n']}")
    print("k    page_recall  page_hit  doc_hit")
    for k in KS:
        print(f"{k:<4} {o[f'page_recall@{k}']:.3f}        {o[f'page_hit@{k}']:.3f}     {o[f'doc_hit@{k}']:.3f}")
    print(f"MRR {o['mrr']:.3f}")
    for t, m in s["by_type"].items():
        print(f"  {t:<18} recall@5={m['page_recall@5']:.3f} recall@20={m['page_recall@20']:.3f}")
    lat = s["latency_ms_per_query"]
    print(f"latency/query: embed {lat['embed']:.1f} ms (batched), search {lat['search']:.1f} ms")
