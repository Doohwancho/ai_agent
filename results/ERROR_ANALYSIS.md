# Error analysis (2026-12-02)

Incorrect answers from the latest agent run (18) and route + rerank pipeline run (20): 25 questions in total.
Each was classified by Claude from the question, gold answer, both system answers, the judge's reason and, for
disputed items, the source page. **The classification is Claude's judgement and still needs a human pass.**

| Category | Agent | Pipeline | Meaning |
|---|---|---|---|
| concept or reasoning error | 2 | 2 | system genuinely wrong: concept, calculation or over-interpretation |
| wrong line, document or period | 2 | 2 | right document found, but the wrong line, filing or period used |
| retrieval miss | 0 | 3 | gold page never reached the answerer |
| definition / interpretation | 10 | 6 | both answers defensible; gold follows one definition (ending vs average inventory, attributable net income...) |
| judge error | 0 | 2 | system answer matches the filing and the gold; the judge marked it wrong |
| gold or question problem | 4 | 5 | gold answer looks wrong against the filing, or the question is ambiguous |
| **total incorrect** | **18** | **20** | |

Reading: only 4 of the agent's 18 incorrect answers are clear system errors (concept, wrong line or period).
10 are definition or interpretation differences and 4 point at the gold data or the question.
The pipeline has 7 clear system errors (3 retrieval misses, 2 wrong line or period, 2 reasoning) vs the agent's 4.
So 87.3% is the agent's accuracy under strict grading; clear system errors are about 3% of questions.

## Per question

| id | agent | pipeline | reason | confidence |
|---|---|---|---|---|
| 00005 | definition / interpretation | definition / interpretation | Working capital definition: total current assets minus liabilities ($2,278M) vs gold's operating-only $831M; conclusion matches | medium |
| 00080 | definition / interpretation | refused | Working capital definition ($12.4B vs gold $1.6B); pipeline refused, not incorrect | medium |
| 00283 | refused | gold or question problem | Source: ~$700M total, ~90% incurred -> ~$70M left; gold 77.78 looks like 700/9. Pipeline's $70M is right; agent missed the page and refused | high |
| 00299 | definition / interpretation | correct | Segment interpretation: agent excluded Corporate (mentioned it) and answered Commercial Banking | medium |
| 00460 | correct | wrong line, document or period | Pipeline read the Best Buy-banner line (930->907) instead of the domestic total (982->969) | high |
| 00521 | wrong line, document or period | correct | Fiscal-year naming: Ulta's FY2022 ends Jan 2023 (doc named 2023); agent concluded FY2023 data was missing | high |
| 00540 | definition / interpretation | retrieval miss | Agent used average inventory (12x); gold uses ending inventory (10,069/1,055 = 9.5x). Pipeline missed the cost-of-sales page | high |
| 00585 | correct | judge error | Boeing tax-rate sign convention: pipeline matches the filing's (0.6)% and 14.8%; the judge marked the sign | medium |
| 00601 | gold or question problem | gold or question problem | Question names no company (gold assumes Ulta); both systems answered about Amcor | high |
| 00651 | wrong line, document or period | wrong line, document or period | Period confusion: gold uses Q4 2022 guidance (3.5%); pipeline used the raised Aug 2023 guidance; agent hedged | medium |
| 00669 | correct | retrieval miss | Pipeline did not retrieve the page with the drivers (p33) | high |
| 00678 | concept or reasoning error | correct | Over-interpretation: right numbers (4.8% -> 5.3%) but concluded 'No, not meaningful' | high |
| 00790 | definition / interpretation | definition / interpretation | Subjective: gold says capital-intensive via ROA; systems say no via capex and PP&E share | medium |
| 00799 | definition / interpretation | definition / interpretation | Quick-ratio definition: 0.53 -> 0.57 vs gold 0.67 -> 0.69; direction (improved) matches | medium |
| 00807 | definition / interpretation | definition / interpretation | Quick-ratio definition (0.85 vs 0.96) plus a judgement call on health | medium |
| 01009 | correct | concept or reasoning error | Framing: pipeline listed countries, gold expects segment regions; facts right, intent missed | medium |
| 01028 | correct | retrieval miss | Pipeline did not retrieve the geographic-regions page (p154) | high |
| 01328 | gold or question problem | gold or question problem | Question asks for restructuring costs 'directly outlined in the income statement, else 0'; the $411M is in the notes (p77), so 0 is defensible | medium |
| 01902 | definition / interpretation | definition / interpretation | 'Best by top line': gold uses growth (Entertainment +9%), systems used revenue size (Computing) | medium |
| 01911 | gold or question problem | gold or question problem | Source: pre-tax income $904M + interest $595M -> EBIT positive; gold's 'negative EBIT, ratio 0' does not match | medium |
| 02119 | definition / interpretation | correct | Liquidation value: agent led with book value ($82), gold uses tangible book ($66.56), which the agent mentioned | medium |
| 02419 | gold or question problem | gold or question problem | Upjohn spin-off completed Nov 2020 (Viatris); gold 'spinning off as of Q2 2023' looks wrong | high |
| 04458 | concept or reasoning error | concept or reasoning error | Concept error: added $3.4B content amortization to EBITDA (56.8%); operating income + D&A of PP&E gives 5.4% | high |
| 05718 | correct | judge error | $389M = $0.389B vs gold $0.40B is rounding; the judge failed the pipeline but passed the agent's same figure | high |
| 10420 | definition / interpretation | definition / interpretation | Net income line: systems used total net loss (505) -> -1.42%; gold uses AES-attributable (546) -> -1.53% ~ -0.02 | high |

## What this suggests

1. **Financial definitions are the largest bucket.** A short conventions guide in the answer prompt (net income
   attributable to the company, EBITDA = operating income + D&A of PP&E and intangibles, a stated quick-ratio
   definition, always say which definition was used) targets the definition items and the Netflix concept error.
   Risk: tuning to these 150 questions; a held-out set is needed before claiming a real gain.
2. **Answer verification** (re-read the cited page and recompute) targets wrong-line and concept errors.
3. **Fiscal-year mapping** (company fiscal year vs document name) targets the Ulta-type error.
4. **Gold-label issues** (Pfizer x2, MGM) should be reported as dataset caveats rather than tuned for.

## Status (2026-12-02)
Suggestion 1 is implemented as `prompts/finance_conventions.md` and is **not measured yet**.
Caveat for measuring it: the rules were written after reading errors from all 150 questions, so a gain on
these same questions is partly expected. A fair check needs questions the rules were not derived from
(a held-out split decided before looking at its errors, or new questions).
