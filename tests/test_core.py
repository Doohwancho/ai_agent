from types import SimpleNamespace

import pytest

from ragbench.chunking import chunk_page
from ragbench.data import _norm, check_page_alignment
from ragbench.metrics import page_metrics, ranked_pages


def _words(text):
    return text.split()


def _join(ids):
    return " ".join(ids)


def test_chunks_overlap_and_keep_page():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_page("D", 7, text, _words, _join, size=4, overlap=1)
    assert [c["text"] for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert {(c["doc"], c["page"]) for c in chunks} == {("D", 7)}
    assert [c["chunk"] for c in chunks] == [0, 1, 2]


def test_short_and_empty_pages():
    assert chunk_page("D", 0, "", _words, _join) == []
    assert [c["text"] for c in chunk_page("D", 0, "a b", _words, _join, size=4, overlap=1)] == ["a b"]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_page("D", 0, "a b c", _words, _join, size=2, overlap=2)


def _hit(doc, page):
    return SimpleNamespace(doc=doc, page=page)


def test_ranked_pages_dedupes_by_best_rank():
    hits = [_hit("A", 1), _hit("A", 1), _hit("B", 2), _hit("A", 1), _hit("A", 3)]
    assert ranked_pages(hits) == [("A", 1), ("B", 2), ("A", 3)]


def test_page_metrics():
    ranked = [("A", 1), ("B", 2), ("A", 3)]
    m = page_metrics(ranked, {("A", 3), ("A", 9)}, ks=(1, 3))
    assert m["page_recall@1"] == 0 and m["page_hit@1"] == 0
    assert m["doc_hit@1"] == 1  # right document, wrong page
    assert m["page_recall@3"] == 0.5 and m["page_hit@3"] == 1
    assert m["mrr"] == pytest.approx(1 / 3)


def test_alignment_ignores_non_ascii_differences():
    assert _norm("“Overview”\xa0Item 7") == _norm("Overview Item 7")
    q = [{"evidence": [{"doc": "D", "page": 1, "page_text": "Revenue was $5"}]}]
    pages = [{"doc": "D", "page": 0, "text": "cover"}, {"doc": "D", "page": 1, "text": "Revenue\xa0was $5 ☒"}]
    assert check_page_alignment(q, pages)[0] == 1
