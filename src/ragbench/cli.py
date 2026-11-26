"""Command line entry point: `uv run ragbench <command>`."""

from __future__ import annotations

import argparse


def add_pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="dense")
    p.add_argument("--route", action="store_true", help="LLM picks candidate filings first")
    p.add_argument("--context", choices=["chunks", "pages"], default="chunks")
    p.add_argument("--rerank", action="store_true", help="LLM reranks candidate pages")
    p.add_argument("--candidates", type=int, default=30, help="chunks fetched from the retriever")
    p.add_argument("--k", type=int, default=10, help="chunks or pages given to the LLM")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")


def pipeline_config(args):
    from ragbench.pipeline import PipelineConfig

    return PipelineConfig(
        retriever=args.retriever,
        route=args.route,
        context=args.context,
        rerank=args.rerank,
        k_candidates=args.candidates,
        k_context=args.k,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragbench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download questions + PDFs and parse pages")
    p = sub.add_parser("index", help="chunk pages, embed with BGE-M3, build FAISS")
    p.add_argument("--size", type=int, default=300)
    p.add_argument("--overlap", type=int, default=50)
    p = sub.add_parser("eval", help="evaluate one pipeline config (add --answer for LLM answers + judge)")
    add_pipeline_args(p)
    p.add_argument("--answer", action="store_true", help="also answer with the LLM and judge (costs money)")
    p = sub.add_parser("eval-agent", help="agentic RAG on FinanceBench (LLM answers + judge)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=10)
    p = sub.add_parser("eval-unanswerable", help="refusal rate on questions the corpus cannot answer")
    p.add_argument("--system", choices=["agent", "pipeline"], default="agent")
    sub.add_parser("dev-keys", help="generate local API keys per user (hashes go in the ACL policy)")
    args = parser.parse_args()

    if args.cmd == "prepare":
        from ragbench.data import prepare

        prepare()
    elif args.cmd == "index":
        from ragbench.index import build_index

        build_index(f"dense-bge-m3-{args.size}", args.size, args.overlap)
    elif args.cmd == "eval":
        from ragbench.evaluate import evaluate

        evaluate(pipeline_config(args), args.answer, args.limit)
    elif args.cmd == "eval-agent":
        from ragbench.eval_agent import evaluate_agent

        evaluate_agent(args.limit, max_steps=args.max_steps)
    elif args.cmd == "eval-unanswerable":
        from ragbench.eval_agent import evaluate_unanswerable

        evaluate_unanswerable(args.system)
    elif args.cmd == "dev-keys":
        from ragbench.acl import DEV_KEYS_PATH, make_dev_keys

        make_dev_keys()
        print(f"wrote {DEV_KEYS_PATH} (git-ignored) and updated key hashes in the policy")
