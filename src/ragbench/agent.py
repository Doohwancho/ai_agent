"""Agentic RAG: the model plans its own searches and page reads, then submits an answer.

Tools: list_documents, search, read_page, submit_answer. Every tool is bound to the caller's
`allowed_docs`, so a document outside the ACL can never be listed, searched, read or cited.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from openai import APIStatusError

from ragbench.config import PAGES_PATH
from ragbench.data import read_jsonl
from ragbench.guide import with_guide
from ragbench.llm import LLM
from ragbench.retrievers import ChunkStore, DenseSearch

PAGE_CHAR_LIMIT = 6000
MAX_STEPS = 10

SYSTEM = """You are a financial analyst answering questions from a company's SEC filings.
You can only see filings through the tools. Never use outside knowledge for facts or numbers.

How to work:
1. Find the right filing(s): call list_documents with the company name. Document names are
   COMPANY_YEAR_FORM (e.g. 3M_2018_10K). A 10-K for year Y also reports Y-1 and Y-2.
2. Call search with focused queries (the line item or topic, not the whole question).
   Rewrite and search again if results look off. Restrict docs to the filings you chose.
3. Call read_page on the most promising pages before answering. Snippets are not enough
   for numbers: read the full page.
4. Do the calculation yourself and call submit_answer with the pages you used as citations.

If the filings available to you do not contain the information (wrong company, missing period,
or the fact is simply not reported), call submit_answer with answerable=false and say what is
missing. Do not guess."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List available filing names, optionally only those whose name contains `company` (case-insensitive).",
            "parameters": {
                "type": "object",
                "properties": {"company": {"type": "string", "description": "e.g. 3M, AMCOR, BESTBUY"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Semantic search over filing pages. Returns pages with a snippet of the best matching passage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "docs": {"type": "array", "items": {"type": "string"}, "description": "restrict to these filing names"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read the full text of one page.",
            "parameters": {
                "type": "object",
                "properties": {"doc": {"type": "string"}, "page_index": {"type": "integer"}},
                "required": ["doc", "page_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final answer. Call exactly once.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "answerable": {"type": "boolean"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"doc": {"type": "string"}, "page_index": {"type": "integer"}},
                            "required": ["doc", "page_index"],
                        },
                    },
                },
                "required": ["answer", "answerable", "citations"],
            },
        },
    },
]


@dataclass
class AgentRun:
    answer: str = ""
    answerable: bool | None = None
    citations: list[tuple[str, int]] = field(default_factory=list)
    pages_read: list[tuple[str, int]] = field(default_factory=list)
    pages_seen: list[tuple[str, int]] = field(default_factory=list)  # search results, in order
    tool_calls: list[dict] = field(default_factory=list)
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    error: str | None = None


class Agent:
    def __init__(self, llm: LLM, store: ChunkStore | None = None, encoder=None, pages: dict | None = None):
        self.llm = llm
        self.store = store or ChunkStore()
        self.dense = DenseSearch(self.store, encoder)
        self.pages = pages or {(p["doc"], p["page"]): p["text"] for p in read_jsonl(PAGES_PATH)}

    # --- tools (all ACL-bound) ----------------------------------------------------------

    def _visible(self, allowed: set[str] | None) -> list[str]:
        return self.store.docs if allowed is None else sorted(d for d in self.store.docs if d in allowed)

    def tool_list_documents(self, allowed, company: str | None = None) -> dict:
        docs = self._visible(allowed)
        if company:
            key = "".join(company.upper().split())
            docs = [d for d in docs if key in d.upper()]
        return {"documents": docs}

    def tool_search(self, allowed, run: AgentRun, query: str, docs: list[str] | None = None) -> dict:
        visible = set(self._visible(allowed))
        scope = visible if not docs else visible & set(docs)
        if not scope:
            return {"results": [], "note": "none of the requested documents are available"}
        hits = self.dense.search(query, 40, scope)
        results, seen = [], set()
        for cid, score in hits:
            c = self.store.chunks[cid]
            key = (c["doc"], c["page"])
            if key in seen:
                continue
            seen.add(key)
            if key not in run.pages_seen:
                run.pages_seen.append(key)
            results.append({"doc": c["doc"], "page_index": c["page"], "score": round(score, 3), "snippet": c["text"][:400]})
            if len(results) == 8:
                break
        return {"results": results}

    def tool_read_page(self, allowed, run: AgentRun, doc: str, page_index: int) -> dict:
        if doc not in set(self._visible(allowed)):
            # Same reply for "forbidden" and "does not exist", and no echo of the name.
            return {"error": "that document is not available"}
        text = self.pages.get((doc, int(page_index)))
        if text is None:
            return {"error": f"{doc} has no page_index {page_index}"}
        key = (doc, int(page_index))
        if key not in run.pages_read:
            run.pages_read.append(key)
        return {"doc": doc, "page_index": int(page_index), "text": text[:PAGE_CHAR_LIMIT]}

    # --- loop ---------------------------------------------------------------------------

    def run(self, question: str, allowed_docs: set[str] | None = None, max_steps: int = MAX_STEPS) -> AgentRun:
        run = AgentRun()
        t0 = time.perf_counter()
        visible = set(self._visible(allowed_docs))
        messages = [{"role": "system", "content": with_guide(SYSTEM)}, {"role": "user", "content": question}]
        s = self.llm.s
        done = False
        try:
            for step in range(max_steps + 1):
                if step == max_steps:
                    messages.append({"role": "user", "content": "Step limit reached. Call submit_answer now with what you have."})
                resp = self.llm.chat(messages=messages, tools=TOOLS, max_tokens=8000)
                run.steps += 1
                if resp.usage:
                    run.tokens_in += resp.usage.prompt_tokens
                    run.tokens_out += resp.usage.completion_tokens
                msg = resp.choices[0].message
                # Keep reasoning_content: DeepSeek needs it echoed back on tool-call turns.
                messages.append(msg.model_dump(exclude_none=True))
                if not msg.tool_calls:
                    run.answer = msg.content or ""
                    break
                for call in msg.tool_calls:
                    name = call.function.name
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    run.tool_calls.append({"name": name, "args": args})
                    if name == "submit_answer":
                        run.answer = str(args.get("answer", ""))
                        run.answerable = args.get("answerable")
                        for c in args.get("citations") or []:
                            try:
                                key = (str(c["doc"]), int(c["page_index"]))
                            except (KeyError, TypeError, ValueError):
                                continue
                            # A citation outside the ACL is dropped, never echoed back.
                            if key[0] in visible:
                                run.citations.append(key)
                        result = {"ok": True}
                        done = True
                    elif name == "list_documents":
                        result = self.tool_list_documents(allowed_docs, args.get("company"))
                    elif name == "search":
                        result = self.tool_search(allowed_docs, run, str(args.get("query", "")), args.get("docs"))
                    elif name == "read_page":
                        try:
                            result = self.tool_read_page(allowed_docs, run, str(args.get("doc", "")), int(args.get("page_index", -1)))
                        except (TypeError, ValueError):
                            result = {"error": "page_index must be an integer"}
                    else:
                        result = {"error": f"unknown tool {name}"}
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
                if done:
                    break
        except APIStatusError as e:
            # Billing, auth and permission errors affect every question: stop instead of scoring zeros.
            if e.status_code in (401, 402, 403):
                raise
            run.error = f"{type(e).__name__}: {e}"
        except Exception as e:  # keep the run's partial trace for the eval instead of crashing the batch
            run.error = f"{type(e).__name__}: {e}"
        run.cost_usd = s.cost(run.tokens_in, run.tokens_out)
        run.latency_s = time.perf_counter() - t0
        return run
