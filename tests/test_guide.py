"""The conventions guide reaches the answering prompts (pipeline and agent), not the judge, and can be
turned off with RAGBENCH_GUIDE=0 for A/B runs."""

import json

import pytest

from fakes import PAGES, FakeEncoder, FakeLLM, FakeStore
from ragbench.agent import Agent
from ragbench.generate import answer, judge
from ragbench.guide import GUIDE_PATH, run_tag
from ragbench.pipeline import ContextItem

MARKER = "# Financial calculation conventions"
CTX = [ContextItem("ACME_2022_10K", 0, PAGES[("ACME_2022_10K", 0)], 1.0)]


def test_guide_file_is_general_rules_not_answers():
    text = GUIDE_PATH.read_text(encoding="utf-8")
    assert text.startswith(MARKER)
    # No per-question answers: no FinanceBench ids or company filing names in the guide.
    assert "financebench_id" not in text and "_10K" not in text


@pytest.mark.parametrize("env,expected", [(None, True), ("1", True), ("0", False)])
def test_answer_prompt_includes_guide_unless_disabled(monkeypatch, env, expected):
    if env is None:
        monkeypatch.delenv("RAGBENCH_GUIDE", raising=False)
    else:
        monkeypatch.setenv("RAGBENCH_GUIDE", env)
    llm = FakeLLM()
    answer(llm, "What were capital expenditures?", CTX)
    assert (MARKER in llm.prompts[-1]) is expected
    assert run_tag() == ("+guide" if expected else "")


def test_judge_prompt_never_includes_guide(monkeypatch):
    monkeypatch.setenv("RAGBENCH_GUIDE", "1")
    llm = FakeLLM()
    judge(llm, "q", "gold", "pred")
    assert MARKER not in llm.prompts[-1]


@pytest.mark.parametrize("env,expected", [("1", True), ("0", False)])
def test_agent_system_prompt_follows_the_switch(monkeypatch, env, expected):
    monkeypatch.setenv("RAGBENCH_GUIDE", env)
    llm = FakeLLM()
    Agent(llm, store=FakeStore(), encoder=FakeEncoder(), pages=dict(PAGES)).run("capex?")
    system = json.loads(llm.prompts[0])[0]
    assert system["role"] == "system" and (MARKER in system["content"]) is expected
