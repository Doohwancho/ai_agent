"""Configurable retrieval pipeline: [route] -> search -> [page expansion] -> [LLM rerank] -> context.

Every stage records its latency, tokens and cost so runs can be compared on one table.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from ragbench.config import PAGES_PATH
from ragbench.data import read_jsonl
from ragbench.llm import LLM
from ragbench.retrievers import BM25Search, ChunkStore, DenseSearch, HybridSearch

PAGE_CHAR_LIMIT = 6000  # one 10-K page is usually 2-5k characters


@dataclass(frozen=True)
class PipelineConfig:
    retriever: str = "dense"  # dense | bm25 | hybrid
    route: bool = False  # LLM picks candidate filings from the catalog of document names
    context: str = "chunks"  # chunks | pages (parent-page expansion)
    rerank: bool = False  # LLM scores candidate pages (implies page context)
    k_candidates: int = 30  # chunks fetched from the retriever
    k_context: int = 10  # chunks (chunk context) or pages (page context) given to the LLM
    rerank_weight: float = 0.7  # final = (1-w) * retrieval score + w * LLM score

    @property
    def name(self) -> str:
        parts = [self.retriever]
        if self.route:
            parts.append("route")
        parts.append("pages" if self.context == "pages" or self.rerank else "chunks")
        if self.rerank:
            parts.append("rerank")
        parts.append(f"c{self.k_candidates}-k{self.k_context}")
        return "+".join(parts)


@dataclass
class ContextItem:
    doc: str
    page: int
    text: str
    score: float


@dataclass
class Retrieval:
    ranked_pages: list[tuple[str, int]]
    context: list[ContextItem]
    routed_docs: list[str] | None = None
    routed_company_missing: str | None = None  # router saw a company with no filing in the catalog
    latency_s: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


ROUTER_SYSTEM = """You select which company filings could contain the answer to a question.
Document names look like COMPANY_YEAR_FORM, for example 3M_2018_10K, AMCOR_2023Q2_10Q,
PEPSICO_2023_8K_dated-2023-05-05, AMCOR_2023Q4_EARNINGS.

Rules:
- Pick only names from the catalog, spelled exactly.
- Match the company. If the question names a fiscal year or quarter, prefer filings for that period;
  a 10-K for year Y also covers comparisons with Y-1 and Y-2.
- If the period is unclear, include all filings of that company.
- "company" is the company the question asks about, as written in the question, or null if the
  question names no company.
- If the question names a company that has no filing in the catalog, return an empty docs list.

Reply in json: {"company": "NAME OR null", "docs": ["NAME", ...]}"""

RERANK_SYSTEM = """You judge how useful each page is for answering a question about a company filing.
Score each page from 0 to 10:
10 = contains the exact figures or statements needed; 5 = related but incomplete; 0 = irrelevant.

Reply in json: {"scores": [{"page_id": 1, "score": 7}, ...]} with one entry per page."""


def _norm_name(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def company_docs(company: str, catalog: list[str]) -> set[str]:
    """Filings whose company part matches `company`, ignoring case, spaces and punctuation.

    Document names are COMPANY_YEAR..., e.g. JOHNSON_JOHNSON_2022_10K. Names of 3+ characters also
    match as a prefix in either direction ("JPMorgan Chase" matches JPMORGAN_*); shorter names
    ("3M") must match exactly, so "AM" does not pick up AMD or AMCOR.
    """
    want = _norm_name(company)
    out = set()
    for doc in catalog:
        m = re.match(r"(.+?)_\d{4}", doc)
        have = _norm_name(m.group(1) if m else doc.split("_")[0])
        if not want or not have:
            continue
        if want == have or (min(len(want), len(have)) >= 3 and (want.startswith(have) or have.startswith(want))):
            out.add(doc)
    return out


class Pipeline:
    def __init__(
        self,
        cfg: PipelineConfig,
        llm: LLM | None = None,
        store: ChunkStore | None = None,
        encoder=None,
        pages: dict | None = None,
        dense: DenseSearch | None = None,
        bm25: BM25Search | None = None,
    ):
        self.cfg = cfg
        self.store = store or ChunkStore()
        self.llm = llm
        uses_dense = cfg.retriever in ("dense", "hybrid")
        uses_bm25 = cfg.retriever in ("bm25", "hybrid")
        self.dense = (dense or DenseSearch(self.store, encoder)) if uses_dense else None
        self.bm25 = (bm25 or BM25Search(self.store)) if uses_bm25 else None
        if cfg.retriever == "dense":
            self.search = self.dense
        elif cfg.retriever == "bm25":
            self.search = self.bm25
        elif cfg.retriever == "hybrid":
            self.search = HybridSearch(self.dense, self.bm25)
        else:
            raise ValueError(cfg.retriever)
        self.pages = pages
        if self.pages is None and (cfg.context == "pages" or cfg.rerank):
            self.pages = {(p["doc"], p["page"]): p["text"] for p in read_jsonl(PAGES_PATH)}
        if (cfg.route or cfg.rerank) and llm is None:
            raise ValueError("routing and reranking need an LLM")

    # --- stages -------------------------------------------------------------------------

    def route(self, question: str, out: Retrieval, allowed_docs: set[str] | None) -> set[str] | None:
        catalog = sorted(allowed_docs) if allowed_docs is not None else self.store.docs
        user = "Catalog:\n" + "\n".join(catalog) + f"\n\nQuestion: {question}"
        r = self.llm.json_call(ROUTER_SYSTEM, user, max_tokens=1000, thinking=False)
        self._account(out, r)
        if "error" in r.data:
            # The router call failed: search everything the user may see rather than nothing.
            out.routed_docs = None
            return allowed_docs
        picked = [d for d in r.data.get("docs") or [] if d in set(catalog)]
        out.routed_docs = picked
        if picked:
            return set(picked)
        company = r.data.get("company")
        if isinstance(company, str) and company.strip() and company.strip().lower() != "null":
            # The LLM router sometimes names the company but returns no filings even when they
            # exist, so check the catalog by name before concluding the company is missing.
            by_name = company_docs(company, catalog)
            if by_name:
                out.routed_docs = sorted(by_name)
                return by_name
            # A named company with no filing here (or none this user may see): search nothing,
            # so the answerer refuses instead of answering from another company's pages.
            out.routed_company_missing = company.strip()
            return set()
        # No company named in the question: fall back to everything the user may see.
        return allowed_docs

    def rerank(self, question: str, items: list[ContextItem], out: Retrieval) -> list[ContextItem]:
        if not items:
            return items
        batches = [items[i : i + 4] for i in range(0, len(items), 4)]

        def score(batch):
            blocks = [f"[page_id {i}] {it.doc} page_index={it.page}\n{it.text[:PAGE_CHAR_LIMIT]}" for i, it in enumerate(batch, 1)]
            user = f"Question: {question}\n\n" + "\n\n".join(blocks)
            r = self.llm.json_call(RERANK_SYSTEM, user, max_tokens=500, thinking=False)
            got = {}
            for s in r.data.get("scores", []):
                try:
                    got[int(s["page_id"])] = float(s["score"]) / 10
                except (KeyError, TypeError, ValueError):
                    continue
            return r, [got.get(i, 0.0) for i in range(1, len(batch) + 1)]

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(score, batches))
        llm_scores = []
        for r, s in results:
            self._account(out, r)
            llm_scores.extend(s)

        base = [it.score for it in items]
        lo, hi = min(base), max(base)
        w = self.cfg.rerank_weight
        rescored = []
        for it, ls in zip(items, llm_scores):
            norm = (it.score - lo) / (hi - lo) if hi > lo else 1.0
            rescored.append(ContextItem(it.doc, it.page, it.text, (1 - w) * norm + w * ls))
        return sorted(rescored, key=lambda x: -x.score)

    def _account(self, out: Retrieval, r) -> None:
        out.cost_usd += r.cost_usd
        out.tokens_in += r.input_tokens
        out.tokens_out += r.output_tokens

    # --- main ---------------------------------------------------------------------------

    def retrieve(self, question: str, allowed_docs: set[str] | None = None) -> Retrieval:
        """`allowed_docs` is a hard filter (ACL). Routing can only narrow it further."""
        out = Retrieval(ranked_pages=[], context=[])
        docs = allowed_docs
        if self.cfg.route:
            t0 = time.perf_counter()
            docs = self.route(question, out, allowed_docs)
            out.latency_s["route"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        hits = self.search.search(question, self.cfg.k_candidates, docs)
        out.latency_s["search"] = time.perf_counter() - t0
        chunks = [(self.store.chunks[i], s) for i, s in hits]

        if self.cfg.context == "chunks" and not self.cfg.rerank:
            out.context = [ContextItem(c["doc"], c["page"], c["text"], s) for c, s in chunks[: self.cfg.k_context]]
            seen = []
            for c, _ in chunks:
                if (c["doc"], c["page"]) not in seen:
                    seen.append((c["doc"], c["page"]))
            out.ranked_pages = seen
            return out

        # Parent-page expansion: each page takes the score of its best chunk.
        pages: dict[tuple[str, int], float] = {}
        for c, s in chunks:
            key = (c["doc"], c["page"])
            if key not in pages:
                pages[key] = s
        items = [ContextItem(d, p, self.pages[(d, p)], s) for (d, p), s in pages.items()]

        if self.cfg.rerank:
            t0 = time.perf_counter()
            items = self.rerank(question, items, out)
            out.latency_s["rerank"] = time.perf_counter() - t0

        out.ranked_pages = [(it.doc, it.page) for it in items]
        out.context = [
            ContextItem(it.doc, it.page, it.text[:PAGE_CHAR_LIMIT], it.score) for it in items[: self.cfg.k_context]
        ]
        return out


def config_from_dict(d: dict) -> PipelineConfig:
    return PipelineConfig(**d)


def config_to_dict(cfg: PipelineConfig) -> dict:
    return asdict(cfg)
