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
- End-to-end accuracy for these configs: section 5.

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

## 5. End to end: pipeline vs agent (2026-11-26)

150 questions, `deepseek-flash` answers, same model judges. Cost uses peak prices (upper bound; these runs
were off-peak, so actual spend was about half: the whole section cost about $0.85).

| System | accuracy | correct / refused / incorrect | context recall | acc. when gold page in context | cost/query | latency median |
|---|---|---|---|---|---|---|
| dense, top-10 chunks (baseline) | 0.407 | 61 / 75 / 14 | 0.397 | 0.68 (n=66) | $0.0016 | 3.0 s |
| dense + route, top-10 chunks | 0.520 | 78 / 56 / 16 | 0.510 | - | $0.0023 | 7.9 s* |
| dense + route + pages + rerank, c60-k5 | 0.807 | 121 / 9 / 20 | 0.849 | 0.86 (n=131) | $0.0143 | 23.9 s* |
| **agent** (list / search / read_page, max 10 steps) | **0.873** | **131 / 1 / 18** | 0.850 | 0.90 (n=130) | $0.0107 | 11.7 s* |

\* Batch latency: 8 questions shared a limit of 4 concurrent LLM calls, so queueing is included.
Single-request latency still needs a separate measurement.

Accuracy by question type:

| System | domain-relevant | metrics-generated | novel-generated |
|---|---|---|---|
| route + rerank | 0.72 | 0.94 | 0.76 |
| agent | 0.82 | 0.96 | 0.84 |

Agent: 5.6 steps on average (max 11), 0 errors.

### Unanswerable questions (30: 15 companies not in the corpus, 15 periods not covered)

| System | refusal rate | company not in corpus | period not covered | cost/query |
|---|---|---|---|---|
| route + rerank pipeline | 0.967 (29/30) | 14/15 | 15/15 | $0.0173 |
| agent | **1.000 (30/30)** | 15/15 | 15/15 | $0.0029 |

The pipeline's one miss: "Starbucks FY2019 revenue" was answered "$0". The router correctly found no Starbucks
filing, but an empty route falls back to the full catalog, so unrelated pages reached the answerer.
Fixed in section 6.

### Takeaways
- Retrieval was the bottleneck. Routing + reranking doubled accuracy (0.41 -> 0.81) by raising context recall
  from 0.40 to 0.85. With the gold page in context the answerer is right 86-90% of the time.
- The agent beat the best static pipeline on accuracy (+6.6 points), on unanswerable questions, and on cost
  (it reads a few pages instead of reranking 40), at the price of more LLM round trips.
- Remaining errors: 18-20 incorrect answers, mostly on the judgement-heavy types. Some may be judge or gold-label
  disagreements (see the Boeing tax-rate example above); a human review of the incorrect set is the next check.

## 6. Fix: empty routes (2026-12-01)

**Bug.** An empty route always fell back to searching every filing, so "Starbucks FY2019 revenue" (no Starbucks
filing exists) was answered "$0" from other companies' pages.

**Why not just refuse on an empty route.** Two answerable questions route empty because they name no company
(e.g. "Were there any board member nominees who had substantially more votes against...?"). Refusing on every
empty route would lose them.

**Fix.** The router now also returns the company named in the question:
- filings matched -> search them;
- a company is named but the router returned no filings -> look the name up in the catalog in code
  (case, spaces and punctuation ignored); if filings exist, search them, otherwise retrieve nothing and refuse
  without calling the answerer;
- no company named, or the router call failed -> search everything the user may see (as before).

The catalog lookup was added after a first version of the fix refused an answerable Pfizer question: the router
named "Pfizer" but returned an empty list, although Pfizer filings exist. Because the router only sees filings
the user may access, a company outside the user's ACL is also treated as "no filing".

| Run (route + pages + rerank, c60-k5) | accuracy | correct / refused / incorrect | refusal on 30 unanswerable |
|---|---|---|---|
| before the fix | 0.807 | 121 / 9 / 20 | 29 / 30 |
| first fix (refuse when a named company has no routed filing) | 0.807 | 121 / 10 / 19 | 30 / 30 |
| **final fix (+ catalog name lookup)** | **0.813** | 122 / 8 / 20 | **30 / 30** |

**Run-to-run noise.** Between the first two rows, 12 of 150 verdicts changed although only one question's routing
changed: routing, reranking and answering are all LLM calls and are not deterministic. Differences of about
+-3 points between single runs of the same config are noise; comparing configs properly needs repeated runs.
