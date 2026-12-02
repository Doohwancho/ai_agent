# ragbench

Long-PDF enterprise RAG, measured page by page, with document-level access control.

Dataset: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) open sample: 150 questions over 84 SEC filings
(12,013 pages, 40,263 chunks). Every question has gold evidence pages, so retrieval and generation are scored separately.
Results and analysis: [`results/RESULTS.md`](results/RESULTS.md). Every run is a row in [`results/runs.csv`](results/runs.csv).

## What is in here
| Phase | What | Where |
|---|---|---|
| 1. Baseline + eval | PyMuPDF page parsing, 300-token chunks per page, BGE-M3 + FAISS, answer with page citations, LLM judge, latency and cost per query | `data.py`, `chunking.py`, `index.py`, `generate.py`, `evaluate.py` |
| 2. Retrieval | BM25 (bm25s), hybrid via RRF, LLM document routing, parent-page expansion, LLM page reranking | `retrievers.py`, `pipeline.py` |
| 3. Agentic RAG | Tool-calling agent (list_documents / search / read_page / submit_answer), refusal on unanswerable questions, 30-question unanswerable set | `agent.py`, `eval_agent.py`, `evalsets/` |
| 4. Enterprise | Deny-by-default document ACL enforced inside search, routing, reranking, agent tools and citations; fail-closed check; FastAPI with API keys; per-request traces; Docker | `acl.py`, `service.py`, `api.py`, `tracing.py`, `Dockerfile` |

## Financial conventions guide
`prompts/finance_conventions.md` holds general calculation rules (attributable net income, EBITDA without
content amortization, quick ratio, fiscal-year naming, ...). It is appended to the answering prompts of the
pipeline and the agent, never to the judge. It holds formulas only, no per-question answers.
Turn it off with `RAGBENCH_GUIDE=0` to compare; run names get a `+guide` suffix when it is on.

## Setup
```bash
uv sync                      # PyTorch CUDA 12.8 wheels (RTX 50xx); CPU works too, just slower to index
cp .env.example .env         # add LLM_API_KEY (DeepSeek by default, any OpenAI-compatible API works)
uv run ragbench prepare      # questions, 84 PDFs, page text -> data/
uv run ragbench index        # chunk + embed + FAISS (about 6 minutes on an RTX 5060 laptop)
```

## Experiments
```bash
uv run ragbench eval --retriever dense                      # retrieval only, free
uv run ragbench eval --retriever hybrid --route             # routing uses the LLM (cheap)
uv run ragbench eval --route --rerank --candidates 60 --k 5 # best retrieval config
uv run ragbench eval --route --rerank --candidates 60 --k 5 --answer   # + answers and judge
uv run ragbench eval-agent                                  # agentic RAG
uv run ragbench eval-unanswerable --system agent            # refusal rate (or --system pipeline)
```
Add `--limit N` for a cheap trial.

## Serving
```bash
uv run ragbench dev-keys     # local API key per demo user -> config/dev_api_keys.json (git-ignored)
uv run uvicorn ragbench.api:app --port 8000
curl -X POST localhost:8000/ask -H "X-API-Key: <key>" -H "content-type: application/json" \
     -d '{"question": "What is the FY2018 capital expenditure for 3M?", "mode": "pipeline"}'
```
Endpoints: `GET /health`, `GET /documents` (what this user may see), `POST /ask` (`mode`: `pipeline` or `agent`),
`GET /traces/{id}` (owner or admin only). Users and groups: `config/acl_policy.json`.

Docker (CPU image; mounts `data/` read-only, so build the index on the host first):
```bash
HF_CACHE_DIR=~/.cache/huggingface docker compose up --build
```

## Access control
- Groups grant filings by company prefix; users without a grant see nothing.
- The allowed set is a filter *inside* FAISS (`IDSelectorBatch`) and BM25 scoring, so a filtered search still
  returns k results, all allowed. The router only sees allowed names; the agent's tools are bound to the set;
  citations outside it are dropped.
- After retrieval the service checks the context again and refuses to answer (HTTP 500, no names echoed)
  if anything forbidden got through.
- Tests: `tests/test_acl_leaks.py` uses an adversarial fake LLM that routes to, reranks, reads and cites a
  forbidden filing; asserts the filing and a secret string never reach results, prompts, tool results, API
  responses or traces. `tests/test_acl_integration.py` (`uv run pytest -m integration -o addopts=""`) runs
  every FinanceBench question for every user against dense, BM25 and hybrid search on the real index
  (2,700 searches).

## Metrics
| Metric | Meaning |
|---|---|
| page_recall@k | share of gold evidence pages among the top-k distinct retrieved pages |
| doc_hit@k | the right filing in the top k (separates "wrong filing" from "wrong page") |
| context recall | gold pages inside what the answerer actually sees |
| accuracy | LLM judge says the answer matches the gold answer |
| citation precision / recall | cited pages vs gold pages |
| refusal rate | share of unanswerable questions the system declines |
| latency, cost per query | measured per stage; cost from token usage and the prices in `.env` (peak rates, so an upper bound) |

Notes:
- Gold `evidence_page_num` is 0-based and matches PyMuPDF page indexes; `prepare` verifies this (189/189).
- The judge is the same LLM as the answerer; its labels need a human spot check.
- FinanceBench is CC-BY-NC-4.0. PDFs and parsed data stay in `data/` and are not committed.
- Traces store the question text; treat `traces/` as sensitive in a real deployment.
