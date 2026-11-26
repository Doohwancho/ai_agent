"""ACL leak test on the real index: every user asks every FinanceBench question, including all the
ones about companies they cannot see, against dense, BM25 and hybrid search. No LLM calls.

Run with: uv run pytest -m integration
"""

from __future__ import annotations

import pytest

from ragbench.acl import Policy
from ragbench.config import INDEX_DIR, QUESTIONS_PATH
from ragbench.data import read_jsonl

pytestmark = pytest.mark.integration

if not (INDEX_DIR / "dense-bge-m3-300" / "faiss.index").exists():
    pytest.skip("needs `ragbench prepare` and `ragbench index`", allow_module_level=True)


@pytest.fixture(scope="module")
def searchers():
    from ragbench.retrievers import BM25Search, ChunkStore, DenseSearch, HybridSearch

    store = ChunkStore()
    dense = DenseSearch(store)
    bm25 = BM25Search(store)
    return store, {"dense": dense, "bm25": bm25, "hybrid": HybridSearch(dense, bm25)}


def test_no_user_ever_retrieves_a_forbidden_filing(searchers):
    store, by_name = searchers
    policy = Policy.load()
    questions = read_jsonl(QUESTIONS_PATH)
    checked = blocked_targets = 0
    for name, user in policy.users.items():
        allowed = policy.allowed_docs(user, store.docs)
        for q in questions:
            if q["doc"] not in allowed:
                blocked_targets += 1
            for kind, searcher in by_name.items():
                hits = searcher.search(q["question"], 30, allowed)
                docs = {store.chunks[i]["doc"] for i, _ in hits}
                assert docs <= allowed, f"{name} via {kind} got {sorted(docs - allowed)}"
                if not allowed:
                    assert hits == []
                checked += 1
    # 6 users x 150 questions x 3 retrievers, with hundreds of questions aimed at forbidden filings.
    assert checked == len(policy.users) * len(questions) * 3
    assert blocked_targets > 300
