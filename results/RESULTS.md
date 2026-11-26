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
