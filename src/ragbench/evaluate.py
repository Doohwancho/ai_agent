"""Run one pipeline config over the question set.

Retrieval metrics are always computed (page recall/hit, doc hit, MRR on the ranked pages and
recall of the exact context). With `answer=True` the LLM also answers with citations and a judge
grades the answer. Each run writes per_question.jsonl + summary.json and appends one row to
results/runs.csv so runs line up in a single table.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import mean, median

from tqdm import tqdm

from ragbench.config import QUESTIONS_PATH, RESULTS_DIR
from ragbench.data import read_jsonl, write_jsonl
from ragbench.generate import answer, judge, parse_citations
from ragbench.guide import guide_enabled, run_tag
from ragbench.llm import LLM
from ragbench.metrics import average, page_metrics
from ragbench.pipeline import Pipeline, PipelineConfig, config_to_dict

KS = (1, 5, 10, 20)
RUNS_CSV = RESULTS_DIR / "runs.csv"
CSV_FIELDS = [
    "time", "name", "answer", "n", "page_recall@1", "page_recall@5", "page_recall@10", "page_recall@20",
    "doc_hit@1", "mrr", "context_recall", "accuracy", "correct", "refused", "incorrect",
    "citation_precision", "citation_recall", "latency_median_s", "latency_p90_s", "cost_per_query_usd",
]


def evaluate(
    cfg: PipelineConfig,
    answer_questions: bool = False,
    limit: int | None = None,
    workers: int = 8,
    pipeline: Pipeline | None = None,
    questions: list[dict] | None = None,
    tag: str = "",
) -> dict:
    questions = (questions or read_jsonl(QUESTIONS_PATH))[:limit]
    needs_llm = answer_questions or cfg.route or cfg.rerank
    llm = LLM() if needs_llm else None
    pipe = pipeline or Pipeline(cfg, llm)

    def work(q: dict) -> dict:
        t0 = time.perf_counter()
        r = pipe.retrieve(q["question"])
        t_retrieval = time.perf_counter() - t0
        gold = {(e["doc"], e["page"]) for e in q["evidence"]}
        ctx_pages = {(c.doc, c.page) for c in r.context}
        row = {
            "id": q["id"],
            "question_type": q["question_type"],
            **page_metrics(r.ranked_pages, gold, KS),
            "context_recall": len(gold & ctx_pages) / len(gold),
            "gold_pages": sorted(gold),
            "top5": r.ranked_pages[:5],
            "routed_docs": r.routed_docs,
            "latency_retrieval_s": t_retrieval,
            "stage_latency_s": r.latency_s,
            "cost_retrieval_usd": r.cost_usd,
        }
        if answer_questions:
            a = answer(llm, q["question"], r.context)
            pred = str(a.data.get("answer", ""))
            j = judge(llm, q["question"], q["answer"], pred)
            cited = parse_citations(a.data)
            row.update(
                {
                    "question": q["question"],
                    "gold_answer": q["answer"],
                    "answer": pred,
                    "answerable": a.data.get("answerable"),
                    "verdict": j.data.get("verdict", "error"),
                    "judge_reason": j.data.get("reason", j.data.get("error")),
                    "citation_precision": (len(cited & gold) / len(cited)) if cited else None,
                    "citation_recall": len(cited & gold) / len(gold),
                    "cited_pages": sorted(cited),
                    "latency_answer_s": a.latency_s,
                    "cost_answer_usd": a.cost_usd,
                    "cost_judge_usd": j.cost_usd,
                }
            )
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(work, questions), total=len(questions), desc=cfg.name))
    if answer_questions:
        tag = run_tag() + tag
    return finish(rows, cfg.name, {**config_to_dict(cfg), "guide": guide_enabled()}, answer_questions, tag)


def finish(rows: list[dict], name: str, config: dict, answered: bool, tag: str = "") -> dict:
    summary = summarize(rows, name, config, answered)
    stamp = datetime.now()
    out = RESULTS_DIR / f"{stamp:%Y%m%d-%H%M%S}-{'e2e' if answered else 'retrieval'}-{safe(name)}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "per_question.jsonl", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    append_csv(summary, stamp, answered, tag)
    print_summary(summary)
    print(f"saved {out}")
    return summary


def safe(name: str) -> str:
    return name.replace("+", "_")


def summarize(rows: list[dict], name: str, config: dict, answered: bool) -> dict:
    n = len(rows)
    metric_keys = [k for k in rows[0] if k.startswith(("page_", "doc_hit", "mrr"))]
    lat = [r["latency_retrieval_s"] + r.get("latency_answer_s", 0) for r in rows]
    s = {
        "config": config,
        "name": name,
        "n": n,
        "retrieval": average([{k: r[k] for k in metric_keys} for r in rows]),
        "context_recall": mean(r["context_recall"] for r in rows),
        "latency_s": {"median": median(lat), "p90": sorted(lat)[int(0.9 * (n - 1))]},
        "cost_usd_per_query": {"retrieval": mean(r["cost_retrieval_usd"] for r in rows)},
    }
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    s["by_type"] = {t: {"page_recall@5": mean(r["page_recall@5"] for r in g)} for t, g in sorted(by_type.items())}
    if answered:
        v = Counter(r["verdict"] for r in rows)
        cited = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
        s["accuracy"] = v["correct"] / n
        s["verdicts"] = dict(v)
        s["citation_precision"] = mean(cited) if cited else None
        s["citation_recall"] = mean(r["citation_recall"] for r in rows)
        s["cost_usd_per_query"]["answer"] = mean(r["cost_answer_usd"] for r in rows)
        s["cost_usd_per_query"]["judge"] = mean(r["cost_judge_usd"] for r in rows)
        for t, g in by_type.items():
            s["by_type"][t]["accuracy"] = sum(r["verdict"] == "correct" for r in g) / len(g)
        with_gold = [r for r in rows if r["context_recall"] > 0]
        without = [r for r in rows if r["context_recall"] == 0]
        s["accuracy_given_gold_in_context"] = (
            sum(r["verdict"] == "correct" for r in with_gold) / len(with_gold) if with_gold else None
        )
        s["accuracy_given_gold_missing"] = (
            sum(r["verdict"] == "correct" for r in without) / len(without) if without else None
        )
    return s


def append_csv(s: dict, stamp: datetime, answered: bool, tag: str) -> None:
    r = s["retrieval"]
    cost = s["cost_usd_per_query"]
    v = s.get("verdicts", {})
    row = {
        "time": f"{stamp:%Y-%m-%d %H:%M}",
        "name": s["name"] + tag,
        "answer": answered,
        "n": s["n"],
        **{f"page_recall@{k}": round(r[f"page_recall@{k}"], 3) for k in KS},
        "doc_hit@1": round(r["doc_hit@1"], 3),
        "mrr": round(r["mrr"], 3),
        "context_recall": round(s["context_recall"], 3),
        "accuracy": round(s["accuracy"], 3) if answered else "",
        "correct": v.get("correct", ""),
        "refused": v.get("refused", ""),
        "incorrect": v.get("incorrect", ""),
        "citation_precision": round(s["citation_precision"], 3) if answered and s["citation_precision"] else "",
        "citation_recall": round(s["citation_recall"], 3) if answered else "",
        "latency_median_s": round(s["latency_s"]["median"], 2),
        "latency_p90_s": round(s["latency_s"]["p90"], 2),
        # Judge cost is evaluation overhead, not serving cost, so it is left out here.
        "cost_per_query_usd": round(cost.get("retrieval", 0) + cost.get("answer", 0), 5),
    }
    RUNS_CSV.parent.mkdir(exist_ok=True)
    new = not RUNS_CSV.exists()
    with RUNS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def print_summary(s: dict) -> None:
    r = s["retrieval"]
    line = (
        f"[{s['name']}] recall@1={r['page_recall@1']:.3f} @5={r['page_recall@5']:.3f} @10={r['page_recall@10']:.3f} "
        f"@20={r['page_recall@20']:.3f} doc_hit@1={r['doc_hit@1']:.3f} mrr={r['mrr']:.3f} ctx_recall={s['context_recall']:.3f}"
    )
    if "accuracy" in s:
        line += f" | accuracy={s['accuracy']:.3f} {s['verdicts']}"
    line += f" | latency median {s['latency_s']['median']:.2f}s | cost/query ${sum(s['cost_usd_per_query'].values()):.5f}"
    print(line)
