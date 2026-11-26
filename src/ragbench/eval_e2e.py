"""End-to-end evaluation: retrieve -> answer with citations -> judge.

Reports answer accuracy, retrieval recall on the exact context the LLM saw, citation quality,
latency per stage and cost per query.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import mean, median

from tqdm import tqdm

from ragbench.config import QUESTIONS_PATH, RESULTS_DIR
from ragbench.data import read_jsonl, write_jsonl
from ragbench.generate import answer, judge, parse_citations
from ragbench.index import DenseRetriever
from ragbench.llm import LLM
from ragbench.metrics import ranked_pages


def run(index_name: str = "dense-bge-m3-300", k: int = 10, limit: int | None = None, workers: int = 8) -> dict:
    questions = read_jsonl(QUESTIONS_PATH)[:limit]
    retriever = DenseRetriever(index_name)
    llm = LLM()

    # Retrieval runs on the GPU in this thread; LLM calls run in parallel afterwards.
    retrieved = []
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], k)
        retrieved.append((hits, time.perf_counter() - t0))

    def work(item):
        q, (hits, t_ret) = item
        gold = {(e["doc"], e["page"]) for e in q["evidence"]}
        ctx_pages = set(ranked_pages(hits))
        a = answer(llm, q["question"], hits)
        pred = str(a.data.get("answer", ""))
        j = judge(llm, q["question"], q["answer"], pred)
        cited = parse_citations(a.data)
        return {
            "id": q["id"],
            "question_type": q["question_type"],
            "question": q["question"],
            "gold_answer": q["answer"],
            "answer": pred,
            "answerable": a.data.get("answerable"),
            "verdict": j.data.get("verdict", "error"),
            "judge_reason": j.data.get("reason", j.data.get("error")),
            "context_recall": len(gold & ctx_pages) / len(gold),
            "citation_precision": (len(cited & gold) / len(cited)) if cited else None,
            "citation_recall": len(cited & gold) / len(gold),
            "gold_pages": sorted(gold),
            "cited_pages": sorted(cited),
            "latency_retrieval_s": t_ret,
            "latency_answer_s": a.latency_s,
            "answer_tokens_in": a.input_tokens,
            "answer_tokens_out": a.output_tokens,
            "cost_answer_usd": a.cost_usd,
            "cost_judge_usd": j.cost_usd,
        }

    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(work, zip(questions, retrieved)), total=len(questions), desc="e2e"))

    summary = summarize(rows, index_name, k, llm.s.model)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-e2e-{index_name}-k{k}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "per_question.jsonl", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved {out}")
    return summary


def summarize(rows: list[dict], index_name: str, k: int, model: str) -> dict:
    verdicts = Counter(r["verdict"] for r in rows)
    n = len(rows)
    by_type = {}
    for t in sorted({r["question_type"] for r in rows}):
        g = [r for r in rows if r["question_type"] == t]
        by_type[t] = {"n": len(g), "accuracy": sum(r["verdict"] == "correct" for r in g) / len(g)}
    cited = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    lat = [r["latency_retrieval_s"] + r["latency_answer_s"] for r in rows]
    return {
        "config": {"index": index_name, "k_chunks": k, "llm": model},
        "n": n,
        "accuracy": verdicts["correct"] / n,
        "verdicts": dict(verdicts),
        "context_page_recall": mean(r["context_recall"] for r in rows),
        "citation_precision": mean(cited) if cited else None,
        "citation_recall": mean(r["citation_recall"] for r in rows),
        "by_type": by_type,
        "latency_s": {"median": median(lat), "p90": sorted(lat)[int(0.9 * (n - 1))]},
        "cost_usd_per_query": {
            "answer": mean(r["cost_answer_usd"] for r in rows),
            "judge": mean(r["cost_judge_usd"] for r in rows),
        },
        "tokens_per_query": {
            "in": mean(r["answer_tokens_in"] for r in rows),
            "out": mean(r["answer_tokens_out"] for r in rows),
        },
    }
