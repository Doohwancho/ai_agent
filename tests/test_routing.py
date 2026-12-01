"""Routing outcomes: matched filings, a named company with no filing, no company named, router failure."""

import pytest

from fakes import ALLOWED, PAGES, FakeEncoder, FakeLLM, FakeStore
from ragbench.generate import answer
from ragbench.pipeline import Pipeline, PipelineConfig
from ragbench.retrievers import DenseSearch

CFG = PipelineConfig(route=True, k_candidates=10, k_context=5)


def run(router_reply, allowed=None):
    store = FakeStore()
    llm = FakeLLM(router_reply=router_reply)
    pipe = Pipeline(CFG, llm, store=store, pages=dict(PAGES), dense=DenseSearch(store, FakeEncoder()))
    return pipe.retrieve("What were capital expenditures in 2022?", allowed_docs=allowed), llm


def test_matched_filing_narrows_the_search():
    r, _ = run({"company": "ACME", "docs": ["ACME_2022_10K"]})
    assert r.context and {c.doc for c in r.context} == {"ACME_2022_10K"}


def test_named_company_without_a_filing_retrieves_nothing_and_refuses_without_llm():
    r, llm = run({"company": "Starbucks", "docs": []})
    assert r.context == [] and r.routed_company_missing == "Starbucks"
    calls = len(llm.prompts)
    a = answer(llm, "What was Starbucks revenue?", r.context)
    assert a.data["answerable"] is False and a.cost_usd == 0
    assert len(llm.prompts) == calls


@pytest.mark.parametrize("reply", [{"company": None, "docs": []}, {"company": "null", "docs": []}, {"docs": []}])
def test_no_company_named_falls_back_to_all_allowed(reply):
    r, _ = run(reply, allowed=ALLOWED)
    assert r.context and {c.doc for c in r.context} <= ALLOWED


def test_router_failure_falls_back_to_all_allowed():
    r, _ = run({"error": "invalid JSON after retries"}, allowed=ALLOWED)
    assert r.context and r.routed_docs is None


def test_company_the_user_cannot_see_is_treated_as_missing():
    # The router only sees allowed names, so a forbidden company looks like "no filing".
    r, _ = run({"company": "GLOBEX", "docs": []}, allowed=ALLOWED)
    assert r.context == []


def test_router_names_an_existing_company_but_returns_no_docs():
    # Seen on real data: the router said "Pfizer" with an empty list although Pfizer filings exist.
    r, _ = run({"company": "Acme Inc", "docs": []})
    assert r.context and {c.doc for c in r.context} == {"ACME_2022_10K"}


@pytest.mark.parametrize(
    "company,expected",
    [
        ("Pfizer", {"PFIZER_2021_10K", "Pfizer_2023Q2_10Q"}),
        ("Johnson & Johnson", {"JOHNSON_JOHNSON_2022_10K"}),
        ("JPMorgan Chase", {"JPMORGAN_2022_10K"}),
        ("3M", {"3M_2018_10K"}),
        ("Coca-Cola", {"COCACOLA_2021_10K"}),
        ("Best Buy", {"BESTBUY_2023_10K"}),
        ("Starbucks", set()),
        ("AM", set()),
    ],
)
def test_company_docs_matches_names_loosely(company, expected):
    from ragbench.pipeline import company_docs

    catalog = ["PFIZER_2021_10K", "Pfizer_2023Q2_10Q", "JOHNSON_JOHNSON_2022_10K", "JPMORGAN_2022_10K",
               "3M_2018_10K", "COCACOLA_2021_10K", "BESTBUY_2023_10K", "AMD_2022_10K", "AMCOR_2023_10K"]
    assert company_docs(company, catalog) == expected
