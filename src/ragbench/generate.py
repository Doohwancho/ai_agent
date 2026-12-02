"""Answer generation with page citations, and an LLM judge that grades answers against gold."""

from __future__ import annotations

from typing import Sequence

from ragbench.guide import with_guide
from ragbench.llm import LLM, LLMResult

ANSWER_SYSTEM = """You answer questions about company financial filings using ONLY the provided excerpts.
Each excerpt is labelled with its document and page_index.

Rules:
- Use only facts in the excerpts. Do not use outside knowledge.
- Show any calculation briefly in "reasoning".
- If the excerpts do not contain enough information, set "answerable" to false and say so in "answer".
- Cite every excerpt you relied on with its exact doc and page_index.

Reply in json with exactly this shape:
{"reasoning": "short working", "answer": "final answer", "answerable": true,
 "citations": [{"doc": "3M_2018_10K", "page_index": 59}]}"""

JUDGE_SYSTEM = """You grade an answer to a financial question against a gold answer.

Verdicts:
- "correct": the answer states the same fact or number as the gold answer. Allow small rounding
  differences (within about 1%) and different but equivalent units or formatting.
  Extra correct detail is fine. For yes/no or qualitative questions, the conclusion must match.
- "incorrect": wrong number, wrong conclusion, or a hedge that does not commit to the gold fact.
- "refused": the answer says the information is not available or declines to answer.

Reply in json: {"verdict": "correct" | "incorrect" | "refused", "reason": "one sentence"}"""


def format_context(hits: Sequence) -> str:
    """`hits` are context items with doc, page and text attributes."""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[excerpt {i}] doc={h.doc} page_index={h.page}\n{h.text}")
    return "\n\n".join(blocks)


NO_CONTEXT_ANSWER = "No relevant filing was found for this question in the available documents."


def answer(llm: LLM, question: str, hits: Sequence) -> LLMResult:
    if not hits:
        # Nothing retrieved (e.g. the company has no filing): refuse without an LLM call.
        return LLMResult({"answer": NO_CONTEXT_ANSWER, "answerable": False, "citations": []}, 0, 0, 0.0, 0.0)
    user = f"Excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return llm.json_call(with_guide(ANSWER_SYSTEM), user)


def judge(llm: LLM, question: str, gold: str, predicted: str) -> LLMResult:
    user = f"Question: {question}\n\nGold answer: {gold}\n\nAnswer to grade: {predicted}"
    return llm.json_call(JUDGE_SYSTEM, user, max_tokens=4000)


def parse_citations(data: dict) -> set[tuple[str, int]]:
    out = set()
    for c in data.get("citations") or []:
        try:
            out.add((str(c["doc"]), int(c["page_index"])))
        except (KeyError, TypeError, ValueError):
            continue
    return out
