# Results

All runs: FinanceBench open sample, 150 questions, 84 filings, 12,013 pages, 40,263 chunks.
k counts distinct pages. Raw outputs live in the timestamped folders next to this file.

## 1. Retrieval (no LLM)

| Run | recall@1 | recall@5 | recall@10 | recall@20 | hit@5 | doc_hit@1 | doc_hit@5 | MRR | query latency |
|---|---|---|---|---|---|---|---|---|---|
| Dense BGE-M3, 300-tok chunks / 50 overlap (2026-11-26) | 0.177 | 0.337 | 0.417 | 0.583 | 0.367 | 0.633 | 0.907 | 0.275 | 7 ms (GPU embed, batched) + 0.6 ms FAISS |

By question type (recall@5 / recall@20):
- domain-relevant: 0.190 / 0.320
- metrics-generated: 0.400 / 0.750
- novel-generated: 0.420 / 0.680

Observations:
- The right filing is ranked first for 63% of questions, but a gold page only for 19%. Most misses are "right filing, wrong page", not "wrong company".
- When the filing is wrong, it is usually a sibling (same company, different year or form), since 84 filings include several years per company.
- `domain-relevant` questions are generic analyst questions with few distinctive words, and they retrieve worst.

## 2. End to end

LLM `deepseek-flash` (thinking on by default) answers from the top 10 chunks; the same model judges against the gold answer.
Cost uses peak-hour cache-miss prices ($0.30 in / $1.20 out per 1M tokens), so it is an upper bound.

| Run | accuracy | correct / refused / incorrect | context page recall | citation precision / recall | latency median / p90 | cost per query (answer + judge) |
|---|---|---|---|---|---|---|
| Dense BGE-M3, top-10 chunks (2026-11-26) | **0.407** | 61 / 75 / 14 | 0.397 | 0.328 / 0.340 | 3.0 s / 6.0 s | $0.0016 + $0.0002 |

Accuracy by type: domain-relevant 0.30, metrics-generated 0.46, novel-generated 0.46.

Accuracy by whether a gold page reached the LLM:

| Context | n | correct | refused | incorrect |
|---|---|---|---|---|
| gold page in context | 66 | 45 (68%) | 15 | 6 |
| gold page not in context | 84 | 16 (19%) | 60 | 8 |

Observations:
- Retrieval is the bottleneck: when the gold page is in context, 68% are correct; when it is not, the model mostly refuses instead of guessing (60 of 84).
- Low incorrect rate (9%) means the refusal instruction works; the next gains should come from getting gold pages into context.
- Judge labels need a human pass. Example: for Boeing's effective tax rate the answer gave (0.6)% and 14.8% and was marked incorrect for sign differences with the gold answer (0.62% and -14.76%); which side is right has not been checked against the filing yet.

## 3. Retrieval improvements (phase 2, no answers yet)

Same 150 questions, retrieval only. `route` = the LLM picks filings from the catalog of document names
(question text + names only). `pages` = parent-page expansion (each page scored by its best chunk).
`rerank` = LLM scores candidate pages 0-10, final = 0.3 x retrieval score + 0.7 x LLM score.
`cN-kM` = N candidate chunks, M chunks (chunk context) or pages (page context) given to the answerer.
Context recall = gold pages inside what the answerer would see. Cost is LLM spend for retrieval only.

| Config | recall@1 | recall@5 | recall@10 | recall@20 | doc_hit@1 | MRR | context recall | latency median | retrieval cost/query |
|---|---|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.177 | 0.337 | 0.417 | 0.583 | 0.633 | 0.275 | 0.397 (10 chunks) | 0.34 s | $0 |
| bm25 | 0.090 | 0.120 | 0.157 | 0.187 | 0.220 | 0.119 | 0.157 | 0.01 s | $0 |
| hybrid (RRF) | 0.100 | 0.200 | 0.290 | 0.423 | 0.380 | 0.181 | 0.273 | 0.33 s | $0 |
| dense + route | 0.210 | 0.393 | 0.543 | 0.730 | 0.840 | 0.339 | 0.507 (10 chunks) | 0.94 s | $0.0004 |
| bm25 + route | 0.133 | 0.263 | 0.373 | 0.510 | 0.820 | 0.231 | 0.327 | 0.85 s | $0.0004 |
| hybrid + route | 0.197 | 0.407 | 0.530 | 0.630 | 0.867 | 0.327 | 0.467 | 0.89 s | $0.0004 |
| dense + route + pages, c30-k5 | 0.220 | 0.400 | 0.577 | 0.753 | 0.867 | 0.348 | 0.400 (5 pages) | 0.94 s | $0.0004 |
| dense + route + pages + rerank, c30-k5 | 0.467 | 0.740 | 0.752 | 0.752 | 0.880 | 0.629 | 0.740 (5 pages) | 2.86 s | $0.0070 |
| **dense + route + pages + rerank, c60-k5** | **0.517** | **0.842** | **0.871** | **0.881** | **0.887** | **0.713** | **0.842 (5 pages)** | 4.04 s | $0.0122 |

Observations:
- **Hybrid did not help.** BM25 alone is weak here (questions are long and phrased differently from filings;
  every 10-K shares the same vocabulary), and RRF with it pulls dense results down. Same conclusion as the
  Enterprise RAG Challenge winner, now measured on this data.
- **Routing to the right filing** is cheap ($0.0004) and lifts doc_hit@1 from 0.63 to 0.84 and context recall
  from 0.40 to 0.51. The router's set contained the gold filing for 144 of 150 questions (avg 1.4 filings picked).
- **LLM reranking is the biggest lever**: recall@5 0.40 -> 0.74 at 30 candidates. Recall@10/20 stop at 0.75,
  the ceiling set by the candidate pool; 60 candidates raise the ceiling to 0.88 and recall@5 to 0.84.
- Cost of the best config is about $0.012/query and 4 s of latency, mostly reranking (one call per 4 pages).
- End-to-end accuracy for these configs is pending: the DeepSeek balance ran out mid-run (402).

## 4. Access control tests (phase 4)

No LLM needed. 38 unit tests (`uv run pytest`) plus one integration test on the real index.

| Test | What it proves |
|---|---|
| 18 pipeline configs (dense/BM25/hybrid x route on/off x chunks/pages/rerank) | a query written to hit a forbidden filing returns only allowed filings; router catalog and rerank prompts never contain the forbidden filing or its secret text |
| control test | without the ACL the same query ranks the forbidden filing first, so the attack is real |
| agent | list/search/read/cite attempts on a forbidden filing return nothing forbidden in any tool result; forbidden citations are dropped |
| API | 401 without a valid key; a user with no grants gets no LLM call; responses and traces stay clean; traces are private to their owner |
| fail closed | if a forbidden page ever reaches the context, the request returns 500 before the answer model is called |
| integration (real index) | 6 users x 150 questions x 3 retrievers = 2,700 searches, no forbidden filing returned |

The tests also caught one issue, now fixed: `read_page` echoed the denied document name in its error message.
