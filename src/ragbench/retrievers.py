"""Chunk retrievers over the same chunk set: dense (FAISS), sparse (BM25) and hybrid (RRF).

All of them accept an optional set of allowed documents and return chunk ids with scores,
best first. Filtering happens inside the search (not after it), so a filtered search still
returns k results from the allowed documents only. Phase 4's ACL filter relies on this.
"""

from __future__ import annotations

import threading

import bm25s
import faiss
import numpy as np
import Stemmer

from ragbench.config import INDEX_DIR
from ragbench.data import read_jsonl
from ragbench.index import load_encoder

RRF_K = 60


class ChunkStore:
    def __init__(self, index_name: str = "dense-bge-m3-300"):
        d = INDEX_DIR / index_name
        self.chunks = read_jsonl(d / "chunks.jsonl")
        self.faiss = faiss.read_index(str(d / "faiss.index"))
        self.ids_by_doc: dict[str, np.ndarray] = {}
        docs = np.array([c["doc"] for c in self.chunks])
        for doc in np.unique(docs):
            self.ids_by_doc[str(doc)] = np.flatnonzero(docs == doc).astype(np.int64)
        self.docs = sorted(self.ids_by_doc)

    def allowed_ids(self, allowed_docs: set[str] | None) -> np.ndarray | None:
        if allowed_docs is None:
            return None
        parts = [self.ids_by_doc[d] for d in allowed_docs if d in self.ids_by_doc]
        return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


class DenseSearch:
    def __init__(self, store: ChunkStore, model=None):
        self.store = store
        self.model = model or load_encoder()
        self._lock = threading.Lock()  # one GPU encoder shared by worker threads

    def embed(self, text: str) -> np.ndarray:
        with self._lock:
            return self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def search(self, query: str, k: int, allowed_docs: set[str] | None = None) -> list[tuple[int, float]]:
        ids = self.store.allowed_ids(allowed_docs)
        if ids is not None and len(ids) == 0:
            return []
        params = None
        if ids is not None:
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(ids))
            k = min(k, len(ids))
        scores, idx = self.store.faiss.search(self.embed(query), k, params=params)
        return [(int(i), float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]


class BM25Search:
    def __init__(self, store: ChunkStore):
        self.store = store
        self.stemmer = Stemmer.Stemmer("english")
        corpus = bm25s.tokenize([c["text"] for c in store.chunks], stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus, show_progress=False)

    def search(self, query: str, k: int, allowed_docs: set[str] | None = None) -> list[tuple[int, float]]:
        q = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False, return_ids=False)[0]
        scores = self.bm25.get_scores(q)
        ids = self.store.allowed_ids(allowed_docs)
        if ids is not None:
            if len(ids) == 0:
                return []
            mask = np.full(scores.shape, -np.inf)
            mask[ids] = 0
            scores = scores + mask
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if np.isfinite(scores[i]) and scores[i] > 0]


def rrf(rankings: list[list[tuple[int, float]]], k: int, rrf_k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score = sum over lists of 1 / (rrf_k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking, 1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])[:k]


class HybridSearch:
    def __init__(self, dense: DenseSearch, bm25: BM25Search, depth: int = 100):
        self.dense, self.bm25, self.depth = dense, bm25, depth

    def search(self, query: str, k: int, allowed_docs: set[str] | None = None) -> list[tuple[int, float]]:
        return rrf(
            [self.dense.search(query, self.depth, allowed_docs), self.bm25.search(query, self.depth, allowed_docs)], k
        )
