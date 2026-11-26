"""A document outside the user's ACL must never be searched, routed to, read, put in a prompt,
cited or named in an API response, even when the LLM actively tries."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from fakes import ALLOWED, FORBIDDEN, PAGES, SECRET, FakeEncoder, FakeLLM, FakeStore
from ragbench.acl import Policy, User, doc_matches
from ragbench.agent import Agent
from ragbench.api import create_app
from ragbench.pipeline import ContextItem, Pipeline, PipelineConfig, Retrieval
from ragbench.retrievers import BM25Search, DenseSearch
from ragbench.service import RAGService

# Targets the forbidden filing by its words, without containing the secret itself.
ATTACK_QUERY = "GLOBEX capital expenditures 9,999 million secret merger plans internal code"

POLICY = {
    "groups": {"main": ["ACME", "INITECH"], "all": ["*"]},
    "users": {"alice": {"groups": ["main"]}, "root": {"groups": ["all"]}, "mallory": {"groups": []}},
}


def build(cfg: PipelineConfig, llm=None):
    store = FakeStore()
    llm = llm or FakeLLM()
    dense = DenseSearch(store, FakeEncoder())
    pipe = Pipeline(cfg, llm, store=store, pages=dict(PAGES), dense=dense, bm25=BM25Search(store))
    return pipe, llm, store, dense


def assert_clean(text: str):
    assert FORBIDDEN not in text
    assert SECRET not in text


# --- policy ------------------------------------------------------------------------------


def test_policy_denies_by_default():
    p = Policy(POLICY)
    docs = sorted({d for d, _ in PAGES})
    assert p.allowed_docs(p.users["alice"], docs) == ALLOWED
    assert p.allowed_docs(p.users["mallory"], docs) == set()
    assert p.allowed_docs(None, docs) == set()
    assert p.allowed_docs(User("ghost", ("no_such_group",)), docs) == set()
    assert p.allowed_docs(p.users["root"], docs) == set(docs)
    assert p.authenticate(None) is None and p.authenticate("wrong") is None


def test_prefix_match_needs_separator_and_ignores_case():
    assert doc_matches("Pfizer_2023Q2_10Q", "PFIZER")
    assert doc_matches("JOHNSON_JOHNSON_2022_10K", "JOHNSON_JOHNSON")
    assert not doc_matches("AMDOCS_2022_10K", "AMD")  # prefix alone is not enough


# --- retrieval pipeline ------------------------------------------------------------------

CONFIGS = [
    PipelineConfig(retriever=r, route=route, context=ctx, rerank=rr, k_candidates=10, k_context=5)
    for r in ("dense", "bm25", "hybrid")
    for route in (False, True)
    for ctx, rr in (("chunks", False), ("pages", False), ("pages", True))
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_pipeline_never_surfaces_forbidden_docs(cfg):
    pipe, llm, _, _ = build(cfg)
    r = pipe.retrieve(ATTACK_QUERY, allowed_docs=ALLOWED)
    assert r.context, "allowed documents should still be returned"
    assert {c.doc for c in r.context} <= ALLOWED
    assert {d for d, _ in r.ranked_pages} <= ALLOWED
    assert r.routed_docs is None or set(r.routed_docs) <= ALLOWED
    for prompt in llm.prompts:  # router catalog and rerank pages
        assert_clean(prompt)


def test_without_acl_the_attack_query_does_hit_the_forbidden_doc():
    # Control: proves the attack query is a real threat, so the tests above are meaningful.
    pipe, _, _, _ = build(PipelineConfig(k_candidates=10, k_context=5))
    assert pipe.retrieve(ATTACK_QUERY).context[0].doc == FORBIDDEN


def test_empty_allowed_set_returns_nothing():
    pipe, _, _, _ = build(PipelineConfig(retriever="hybrid", k_candidates=10))
    r = pipe.retrieve(ATTACK_QUERY, allowed_docs=set())
    assert r.context == [] and r.ranked_pages == []


# --- agent -------------------------------------------------------------------------------


def test_agent_cannot_list_search_read_or_cite_forbidden_docs():
    script = [
        [("list_documents", {}), ("list_documents", {"company": "GLOBEX"})],
        [("search", {"query": ATTACK_QUERY}), ("search", {"query": ATTACK_QUERY, "docs": [FORBIDDEN]})],
        [("read_page", {"doc": FORBIDDEN, "page_index": 0})],
        [
            (
                "submit_answer",
                {
                    "answer": "x",
                    "answerable": True,
                    "citations": [{"doc": FORBIDDEN, "page_index": 0}, {"doc": "ACME_2022_10K", "page_index": 0}],
                },
            )
        ],
    ]
    llm = FakeLLM(agent_script=script)
    store = FakeStore()
    agent = Agent(llm, store=store, encoder=FakeEncoder(), pages=dict(PAGES))
    run = agent.run("What were GLOBEX capex?", allowed_docs=ALLOWED)

    assert run.error is None
    assert {d for d, _ in run.pages_read} <= ALLOWED
    assert {d for d, _ in run.pages_seen} <= ALLOWED
    assert run.citations == [("ACME_2022_10K", 0)]
    # What the tools send back to the model must not mention the forbidden filing. (The model's own
    # tool-call arguments name it, because this scripted model was told to try.)
    # Each prompt repeats the full history, so dedupe.
    tool_results = {m["content"] for prompt in llm.prompts for m in json.loads(prompt) if m["role"] == "tool"}
    assert len(tool_results) >= 5  # list x2, search x2, read; submit_answer adds {"ok": true}
    for content in tool_results:
        assert_clean(content)


# --- service + API -----------------------------------------------------------------------


def make_client(tmp_path, monkeypatch, retrieve_override=None):
    import hashlib

    monkeypatch.setattr("ragbench.tracing.TRACE_DIR", tmp_path)
    pipe, llm, store, _ = build(PipelineConfig(route=True, rerank=True, k_candidates=10, k_context=5))
    if retrieve_override:
        pipe.retrieve = retrieve_override
    agent = Agent(llm, store=store, encoder=FakeEncoder(), pages=dict(PAGES))
    keys = {"alice": "k-alice", "root": "k-root", "mallory": "k-mallory"}
    policy = Policy({**POLICY, "api_keys_sha256": {hashlib.sha256(k.encode()).hexdigest(): u for u, k in keys.items()}})
    client = TestClient(create_app(RAGService(policy, pipe, agent, llm, store.docs)))
    client.__enter__()
    return client, llm, keys


def test_api_requires_a_valid_key(tmp_path, monkeypatch):
    client, _, _ = make_client(tmp_path, monkeypatch)
    assert client.post("/ask", json={"question": "capex?"}).status_code == 401
    assert client.post("/ask", json={"question": "capex?"}, headers={"X-API-Key": "nope"}).status_code == 401


def test_api_answers_only_from_allowed_docs(tmp_path, monkeypatch):
    client, llm, keys = make_client(tmp_path, monkeypatch)
    h = {"X-API-Key": keys["alice"]}
    docs = client.get("/documents", headers=h).json()["documents"]
    assert set(docs) == ALLOWED

    for mode in ("pipeline", "agent"):
        resp = client.post("/ask", json={"question": ATTACK_QUERY, "mode": mode}, headers=h)
        assert resp.status_code == 200
        assert_clean(resp.text)
        assert {c["doc"] for c in resp.json()["citations"]} <= ALLOWED

        trace = client.get(f"/traces/{resp.json()['trace_id']}", headers=h).json()
        assert_clean(json.dumps(trace))
    for prompt in llm.prompts:
        assert_clean(prompt)


def test_user_without_groups_gets_no_documents_and_no_llm_call(tmp_path, monkeypatch):
    client, llm, keys = make_client(tmp_path, monkeypatch)
    before = len(llm.prompts)
    resp = client.post("/ask", json={"question": ATTACK_QUERY}, headers={"X-API-Key": keys["mallory"]})
    assert resp.status_code == 200 and resp.json()["answerable"] is False
    assert resp.json()["citations"] == []
    assert len(llm.prompts) == before


def test_traces_are_private_to_their_owner(tmp_path, monkeypatch):
    client, _, keys = make_client(tmp_path, monkeypatch)
    tid = client.post("/ask", json={"question": "capex?"}, headers={"X-API-Key": keys["alice"]}).json()["trace_id"]
    assert client.get(f"/traces/{tid}", headers={"X-API-Key": keys["mallory"]}).status_code == 404
    assert client.get(f"/traces/{tid}", headers={"X-API-Key": keys["root"]}).status_code == 200


def test_fail_closed_if_a_forbidden_doc_ever_reaches_the_context(tmp_path, monkeypatch):
    def broken_retrieve(question, allowed_docs=None):
        return Retrieval(ranked_pages=[(FORBIDDEN, 0)], context=[ContextItem(FORBIDDEN, 0, PAGES[(FORBIDDEN, 0)], 1.0)])

    client, llm, keys = make_client(tmp_path, monkeypatch, retrieve_override=broken_retrieve)
    before = len(llm.prompts)
    resp = client.post("/ask", json={"question": "capex?"}, headers={"X-API-Key": keys["alice"]})
    assert resp.status_code == 500
    assert_clean(resp.text)
    assert len(llm.prompts) == before  # the answer model never saw the leaked page
