"""Command line entry point: `uv run ragbench <command>`."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragbench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download questions + PDFs and parse pages")
    p = sub.add_parser("index", help="chunk pages, embed with BGE-M3, build FAISS")
    p.add_argument("--size", type=int, default=300)
    p.add_argument("--overlap", type=int, default=50)
    p = sub.add_parser("eval-retrieval", help="page-level retrieval metrics (no LLM)")
    p.add_argument("--index", default="dense-bge-m3-300")
    p = sub.add_parser("eval-e2e", help="retrieve, answer with citations, judge (uses the LLM API)")
    p.add_argument("--index", default="dense-bge-m3-300")
    p.add_argument("--k", type=int, default=10, help="chunks given to the LLM")
    p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()

    if args.cmd == "prepare":
        from ragbench.data import prepare

        prepare()
    elif args.cmd == "index":
        from ragbench.index import build_index

        build_index(f"dense-bge-m3-{args.size}", args.size, args.overlap)
    elif args.cmd == "eval-retrieval":
        from ragbench.eval_retrieval import run

        run(args.index)
    elif args.cmd == "eval-e2e":
        from ragbench.eval_e2e import run

        run(args.index, args.k, args.limit)
