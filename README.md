# ragbench

Long-PDF enterprise RAG, measured page by page.

Dataset: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) open sample: 150 questions over 84 SEC filings (12,013 pages). Every question has gold evidence pages, so retrieval and generation are scored separately.

## Roadmap
1. **Baseline + eval harness** (this branch): PyMuPDF page parsing, 300-token chunks per page, BGE-M3 dense embeddings, FAISS, LLM answer with page citations, LLM judge.
2. Retrieval improvements, one at a time on the same table: BM25 hybrid, parent-page context, LLM reranking.
3. Agentic RAG: query rewriting, multi-step search, refusal on unanswerable questions.
4. Enterprise: per-document ACL with leak tests, FastAPI, Docker, tracing.

## Setup
```bash
uv sync                      # PyTorch CUDA 12.8 wheels (RTX 50xx)
cp .env.example .env         # add LLM_API_KEY (DeepSeek by default)
uv run ragbench prepare      # questions, 84 PDFs, page text -> data/
uv run ragbench index        # chunk + embed + FAISS
uv run ragbench eval-retrieval
uv run ragbench eval-e2e     # uses the LLM API; --limit N for a cheap trial
uv run pytest
```

## Metrics
| Metric | Meaning |
|---|---|
| page_recall@k | share of gold evidence pages among the top-k distinct retrieved pages |
| page_hit@k | at least one gold page in the top k |
| doc_hit@k | the right filing in the top k (separates "wrong year/company" from "wrong page") |
| accuracy | LLM judge says the answer matches the gold answer |
| context_page_recall | gold pages present in the exact context the LLM saw |
| citation precision / recall | cited pages vs gold pages |
| latency, cost per query | measured per stage; cost from token usage and the prices in `.env` |

Notes:
- Gold `evidence_page_num` is 0-based and matches PyMuPDF page indexes; `prepare` verifies this (189/189 evidence pages matched).
- The judge is the same LLM as the answerer, so its labels need spot-checking against human review.
- FinanceBench is CC-BY-NC-4.0. PDFs and parsed data stay in `data/` and are not committed.

## Results
See [`results/RESULTS.md`](results/RESULTS.md).
