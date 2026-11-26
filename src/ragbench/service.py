"""Request handling shared by the API and tests: ACL -> retrieve/agent -> answer -> checks -> trace."""

from __future__ import annotations

from dataclasses import dataclass

from ragbench.acl import Policy, User
from ragbench.agent import Agent
from ragbench.generate import answer, parse_citations
from ragbench.llm import LLM
from ragbench.pipeline import Pipeline, PipelineConfig
from ragbench.tracing import Trace

BEST_CONFIG = PipelineConfig(retriever="dense", route=True, rerank=True, k_candidates=60, k_context=5)


class AccessViolation(RuntimeError):
    """A forbidden document reached the context. Raised instead of answering (fail closed)."""


@dataclass
class Answer:
    answer: str
    answerable: bool | None
    citations: list[dict]
    trace: dict


class RAGService:
    def __init__(self, policy: Policy, pipeline: Pipeline, agent: Agent | None, llm: LLM, all_docs: list[str]):
        self.policy = policy
        self.pipeline = pipeline
        self.agent = agent
        self.llm = llm
        self.all_docs = all_docs

    @classmethod
    def from_disk(cls, cfg: PipelineConfig = BEST_CONFIG) -> "RAGService":
        from ragbench.config import PAGES_PATH
        from ragbench.data import read_jsonl
        from ragbench.retrievers import ChunkStore, DenseSearch

        llm = LLM()
        store = ChunkStore()
        dense = DenseSearch(store)
        pages = {(p["doc"], p["page"]): p["text"] for p in read_jsonl(PAGES_PATH)}
        pipeline = Pipeline(cfg, llm, store=store, pages=pages, dense=dense)
        agent = Agent(llm, store=store, encoder=dense.model, pages=pages)
        return cls(Policy.load(), pipeline, agent, llm, store.docs)

    def visible_docs(self, user: User) -> set[str]:
        return self.policy.allowed_docs(user, self.all_docs)

    def ask(self, user: User, question: str, mode: str = "pipeline") -> Answer:
        allowed = self.visible_docs(user)
        trace = Trace("ask", user.name, {"mode": mode, "question": question, "allowed_docs": len(allowed)})
        try:
            if not allowed:
                trace.attributes["outcome"] = "no_access"
                return Answer("You do not have access to any documents.", False, [], trace.save())
            if mode == "agent":
                if self.agent is None:
                    raise ValueError("agent mode is not available")
                result = self._ask_agent(question, allowed, trace)
            else:
                result = self._ask_pipeline(question, allowed, trace)
            trace.attributes["outcome"] = "answered" if result.answerable else "refused"
            result.trace = trace.save()
            return result
        except Exception as e:
            trace.attributes["outcome"] = "error"
            trace.attributes["error"] = f"{type(e).__name__}: {e}"
            trace.save()
            raise

    def _ask_pipeline(self, question: str, allowed: set[str], trace: Trace) -> Answer:
        with trace.span("retrieve", config=self.pipeline.cfg.name) as attrs:
            r = self.pipeline.retrieve(question, allowed_docs=allowed)
            attrs.update(
                stage_latency_s={k: round(v, 3) for k, v in r.latency_s.items()},
                routed_docs=r.routed_docs,
                context_pages=[[c.doc, c.page] for c in r.context],
                cost_usd=round(r.cost_usd, 6),
                tokens_in=r.tokens_in,
                tokens_out=r.tokens_out,
            )
        # Defense in depth: the filter is applied inside search, and checked again here.
        leaked = {c.doc for c in r.context} - allowed
        if leaked:
            raise AccessViolation(f"context contained forbidden documents: {sorted(leaked)}")
        with trace.span("answer", model=self.llm.s.model) as attrs:
            a = answer(self.llm, question, r.context)
            attrs.update(tokens_in=a.input_tokens, tokens_out=a.output_tokens, cost_usd=round(a.cost_usd, 6))
        citations = [c for c in parse_citations(a.data) if c[0] in allowed]
        trace.attributes["cost_usd"] = round(r.cost_usd + a.cost_usd, 6)
        return Answer(
            str(a.data.get("answer", "")),
            a.data.get("answerable"),
            [{"doc": d, "page_index": p} for d, p in sorted(citations)],
            {},
        )

    def _ask_agent(self, question: str, allowed: set[str], trace: Trace) -> Answer:
        with trace.span("agent") as attrs:
            run = self.agent.run(question, allowed_docs=allowed)
            attrs.update(
                steps=run.steps,
                tool_calls=run.tool_calls,
                pages_read=[list(p) for p in run.pages_read],
                tokens_in=run.tokens_in,
                tokens_out=run.tokens_out,
                cost_usd=round(run.cost_usd, 6),
                error=run.error,
            )
        leaked = {d for d, _ in run.pages_read} - allowed
        if leaked:
            raise AccessViolation(f"agent read forbidden documents: {sorted(leaked)}")
        trace.attributes["cost_usd"] = round(run.cost_usd, 6)
        citations = [c for c in run.citations if c[0] in allowed]
        return Answer(run.answer, run.answerable, [{"doc": d, "page_index": p} for d, p in sorted(set(citations))], {})
