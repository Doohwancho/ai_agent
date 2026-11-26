import numpy as np
import pytest

from ragbench.retrievers import BM25Search, rrf


class FakeStore:
    """Same interface as ChunkStore, built from an in-memory chunk list."""

    def __init__(self, chunks):
        self.chunks = chunks
        docs = np.array([c["doc"] for c in chunks])
        self.ids_by_doc = {str(d): np.flatnonzero(docs == d).astype(np.int64) for d in np.unique(docs)}
        self.docs = sorted(self.ids_by_doc)

    def allowed_ids(self, allowed_docs):
        if allowed_docs is None:
            return None
        parts = [self.ids_by_doc[d] for d in allowed_docs if d in self.ids_by_doc]
        return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


CHUNKS = [
    {"doc": "ACME_2022_10K", "page": 0, "chunk": 0, "text": "capital expenditures were 1,577 million"},
    {"doc": "ACME_2022_10K", "page": 1, "chunk": 0, "text": "revenue grew in every segment"},
    {"doc": "SECRET_2022_10K", "page": 0, "chunk": 0, "text": "capital expenditures were 9,999 million confidential"},
    {"doc": "OTHER_2021_10K", "page": 3, "chunk": 0, "text": "dividends paid to shareholders"},
]


@pytest.fixture(scope="module")
def bm25():
    return BM25Search(FakeStore(CHUNKS))


def test_bm25_finds_keyword_match(bm25):
    hits = bm25.search("capital expenditures", k=4)
    assert {CHUNKS[i]["doc"] for i, _ in hits} == {"ACME_2022_10K", "SECRET_2022_10K"}


def test_bm25_filter_excludes_other_docs_even_when_they_match_best(bm25):
    hits = bm25.search("capital expenditures confidential 9,999", k=4, allowed_docs={"ACME_2022_10K"})
    assert hits and all(CHUNKS[i]["doc"] == "ACME_2022_10K" for i, _ in hits)


def test_bm25_empty_allowed_set_returns_nothing(bm25):
    assert bm25.search("capital expenditures", k=4, allowed_docs=set()) == []
    assert bm25.search("capital expenditures", k=4, allowed_docs={"NOT_A_DOC"}) == []


def test_rrf_rewards_agreement():
    a = [(1, 0.9), (2, 0.8), (3, 0.7)]
    b = [(3, 5.0), (1, 4.0), (4, 3.0)]
    fused = [cid for cid, _ in rrf([a, b], k=4)]
    assert fused[0] == 1  # ranked 1st and 2nd beats ranked 3rd and 1st
    assert set(fused) == {1, 2, 3, 4}
