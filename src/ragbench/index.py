"""Build and load a dense FAISS index over page chunks (BGE-M3, cosine similarity)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from ragbench.chunking import chunk_page
from ragbench.config import INDEX_DIR, PAGES_PATH
from ragbench.data import read_jsonl, write_jsonl

EMBED_MODEL = "BAAI/bge-m3"


def load_encoder(model_name: str = EMBED_MODEL):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()
    model.max_seq_length = 512
    return model


def build_index(name: str = "dense-bge-m3-300", size: int = 300, overlap: int = 50, batch_size: int = 32) -> Path:
    out = INDEX_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    model = load_encoder()
    tok = model.tokenizer

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False)

    def decode(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=True)

    chunks: list[dict] = []
    for p in read_jsonl(PAGES_PATH):
        chunks.extend(chunk_page(p["doc"], p["page"], p["text"], encode, decode, size, overlap))
    print(f"chunks={len(chunks)}")

    t0 = time.perf_counter()
    vecs = model.encode(
        [c["text"] for c in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    secs = time.perf_counter() - t0
    print(f"embedded in {secs:.0f}s")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out / "faiss.index"))
    write_jsonl(out / "chunks.jsonl", chunks)
    (out / "meta.json").write_text(
        json.dumps(
            {"model": EMBED_MODEL, "chunk_tokens": size, "overlap": overlap, "chunks": len(chunks), "embed_seconds": round(secs, 1)},
            indent=2,
        )
    )
    return out


@dataclass
class Hit:
    doc: str
    page: int
    chunk: int
    text: str
    score: float


class DenseRetriever:
    def __init__(self, name: str = "dense-bge-m3-300", model=None):
        d = INDEX_DIR / name
        self.index = faiss.read_index(str(d / "faiss.index"))
        self.chunks = read_jsonl(d / "chunks.jsonl")
        self.model = model or load_encoder()

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self.model.encode(queries, batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def search_vectors(self, qvecs: np.ndarray, k: int) -> list[list[Hit]]:
        scores, ids = self.index.search(qvecs, k)
        out = []
        for row_s, row_i in zip(scores, ids):
            out.append([Hit(**self.chunks[i], score=float(s)) for s, i in zip(row_s, row_i) if i >= 0])
        return out

    def search(self, query: str, k: int = 30) -> list[Hit]:
        return self.search_vectors(self.embed_queries([query]), k)[0]
