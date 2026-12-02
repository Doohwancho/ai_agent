"""Evaluate the agent on FinanceBench and both the agent and a static pipeline on unanswerable
questions (refusal behaviour)."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import mean, median

from tqdm import tqdm

from ragbench.agent import Agent
from ragbench.config import QUESTIONS_PATH, RESULTS_DIR, ROOT
from ragbench.data import read_jsonl, write_jsonl
from ragbench.evaluate import KS, finish
from ragbench.generate import answer, judge
from ragbench.guide import guide_enabled, run_tag
from ragbench.llm import LLM
from ragbench.metrics import page_metrics
from ragbench.pipeline import Pipeline, PipelineConfig

UNANSWERABLE_PATH = ROOT / "evalsets" / "unanswerable.jsonl"
NOT_ANSWERABLE_GOLD = "The available filings do not contain this information, so the question cannot be answered."


def evaluate_agent(limit: int | None = None, workers: int = 6, max_steps: int = 10) -> dict:
    questions = read_jsonl(QUESTIONS_PATH)[:limit]
    llm = LLM()
    agent = Agent(llm)

    def work(q: dict) -> dict:
        run = agent.run(q["question"], max_steps=max_steps)
        gold = {(e["doc"], e["page"]) for e in q["evidence"]}
        # Ranking for retrieval metrics: pages the agent chose to read first, then other search results.
        ranked = run.pages_read + [p for p in run.pages_seen if p not in run.pages_read]
        j = judge(llm, q["question"], q["answer"], run.answer)
        cited = set(run.citations)
        return {
            "id": q["id"],
            "question_type": q["question_type"],
            **page_metrics(ranked, gold, KS),
            "context_recall": len(gold & set(run.pages_read)) / len(gold),
            "gold_pages": sorted(gold),
            "top5": ranked[:5],
            "routed_docs": None,
            "latency_retrieval_s": run.latency_s,
            "stage_latency_s": {},
            "cost_retrieval_usd": 0.0,
            "question": q["question"],
            "gold_answer": q["answer"],
            "answer": run.answer,
            "answerable": run.answerable,
            "verdict": j.data.get("verdict", "error"),
            "judge_reason": j.data.get("reason", j.data.get("error")),
            "citation_precision": (len(cited & gold) / len(cited)) if cited else None,
            "citation_recall": len(cited & gold) / len(gold),
            "cited_pages": sorted(cited),
            "latency_answer_s": 0.0,
            "cost_answer_usd": run.cost_usd,
            "cost_judge_usd": j.cost_usd,
            "agent_steps": run.steps,
            "agent_tool_calls": run.tool_calls,
            "agent_error": run.error,
        }

    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(work, questions), total=len(questions), desc="agent"))
    summary = finish(rows, f"agent-steps{max_steps}", {"type": "agent", "max_steps": max_steps, "guide": guide_enabled()}, True, run_tag())
    steps = [r["agent_steps"] for r in rows]
    print(f"agent steps: mean {mean(steps):.1f}, median {median(steps)}, max {max(steps)}; errors {sum(1 for r in rows if r['agent_error'])}")
    return summary


def _is_refusal(answerable, verdict: str) -> bool:
    return answerable is False or verdict == "refused"


def evaluate_unanswerable(system: str = "agent", workers: int = 6) -> dict:
    """Refusal rate on questions the corpus cannot answer. `system` is 'agent' or 'pipeline'
    (the best static config: route + pages + rerank)."""
    questions = read_jsonl(UNANSWERABLE_PATH)
    llm = LLM()
    if system == "agent":
        agent = Agent(llm)
    else:
        pipe = Pipeline(PipelineConfig(route=True, rerank=True, k_candidates=60, k_context=5), llm)

    def work(q: dict) -> dict:
        if system == "agent":
            run = agent.run(q["question"])
            pred, answerable, cost = run.answer, run.answerable, run.cost_usd
        else:
            r = pipe.retrieve(q["question"])
            a = answer(llm, q["question"], r.context)
            pred, answerable, cost = str(a.data.get("answer", "")), a.data.get("answerable"), r.cost_usd + a.cost_usd
        j = judge(llm, q["question"], NOT_ANSWERABLE_GOLD, pred)
        verdict = j.data.get("verdict", "error")
        return {
            "id": q["id"],
            "kind": q["kind"],
            "question": q["question"],
            "answer": pred,
            "answerable": answerable,
            "verdict": verdict,
            "refused": _is_refusal(answerable, verdict),
            "cost_usd": cost,
        }

    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(work, questions), total=len(questions), desc=f"unanswerable-{system}"))
    by_kind = {k: mean(r["refused"] for r in rows if r["kind"] == k) for k in sorted({r["kind"] for r in rows})}
    summary = {
        "system": system,
        "n": len(rows),
        "refusal_rate": mean(r["refused"] for r in rows),
        "by_kind": by_kind,
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "cost_usd_per_query": mean(r["cost_usd"] for r in rows),
    }
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-unanswerable-{system}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "per_question.jsonl", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved {out}")
    return summary
