"""Retrieval metrics at the page level.

A ranked list of chunks is collapsed to a ranked list of distinct (doc, page) pairs,
keeping each page's best rank. k always counts pages, not chunks.
"""

from __future__ import annotations

from statistics import mean
from typing import Iterable

Page = tuple[str, int]


def ranked_pages(hits: Iterable) -> list[Page]:
    seen: set[Page] = set()
    out: list[Page] = []
    for h in hits:
        key = (h.doc, h.page)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def page_metrics(ranked: list[Page], gold: set[Page], ks: Iterable[int] = (1, 5, 10, 20)) -> dict:
    gold_docs = {d for d, _ in gold}
    m: dict[str, float] = {}
    for k in ks:
        top = ranked[:k]
        found = gold.intersection(top)
        m[f"page_recall@{k}"] = len(found) / len(gold)
        m[f"page_hit@{k}"] = float(bool(found))
        m[f"doc_hit@{k}"] = float(any(d in gold_docs for d, _ in top))
    first = next((i for i, p in enumerate(ranked) if p in gold), None)
    m["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    return m


def average(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: mean(r[k] for r in rows) for k in keys}
