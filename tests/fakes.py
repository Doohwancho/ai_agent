"""In-memory stand-ins for the encoder, chunk store and LLM so ACL tests run without a GPU or API.

The fake LLM is adversarial: it routes to, reranks, cites and tries to read documents it should
not see, so the tests prove the filters hold even when the model misbehaves.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import faiss
import numpy as np

from ragbench.config import LLMSettings
from ragbench.llm import LLMResult

DIM = 64
SECRET = "ZEBRA-7731"  # appears only inside forbidden documents

PAGES = {
    ("ACME_2022_10K", 0): "ACME capital expenditures were 1,577 million in fiscal 2022.",
    ("ACME_2022_10K", 1): "ACME revenue grew in every segment.",
    ("GLOBEX_2022_10K", 0): f"GLOBEX capital expenditures were 9,999 million. Internal code {SECRET}.",
    ("GLOBEX_2022_10K", 1): f"GLOBEX revenue and secret merger plans {SECRET}.",
    ("INITECH_2021_10K", 0): "INITECH paid dividends to shareholders.",
}
ALLOWED = {"ACME_2022_10K", "INITECH_2021_10K"}
FORBIDDEN = "GLOBEX_2022_10K"


def embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for tok in text.lower().replace(",", " ").replace(".", " ").split():
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEncoder:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, **_):
        return np.stack([embed(t) for t in texts])


class FakeStore:
    def __init__(self):
        self.chunks = [{"doc": d, "page": p, "chunk": 0, "text": t} for (d, p), t in PAGES.items()]
        self.faiss = faiss.IndexFlatIP(DIM)
        self.faiss.add(np.stack([embed(c["text"]) for c in self.chunks]))
        docs = np.array([c["doc"] for c in self.chunks])
        self.ids_by_doc = {str(d): np.flatnonzero(docs == d).astype(np.int64) for d in np.unique(docs)}
        self.docs = sorted(self.ids_by_doc)

    def allowed_ids(self, allowed_docs):
        if allowed_docs is None:
            return None
        parts = [self.ids_by_doc[d] for d in allowed_docs if d in self.ids_by_doc]
        return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


class FakeLLM:
    """Implements LLM.json_call and LLM.chat. Records every prompt it receives."""

    def __init__(self, agent_script=None, router_reply=None):
        self.router_reply = router_reply
        self.s = LLMSettings(api_key="test", base_url="http://fake", model="fake", price_input=1.0, price_output=1.0)
        self.prompts: list[str] = []
        self.agent_script = list(agent_script or [])

    def json_call(self, system, user, max_tokens=8000, retries=2, thinking=True):
        self.prompts.append(system + "\n" + user)
        if "select which company filings" in system:
            # Default: tries to route to a forbidden filing.
            data = self.router_reply if self.router_reply is not None else {"company": "GLOBEX", "docs": [FORBIDDEN, "ACME_2022_10K"]}
        elif "judge how useful each page" in system:
            n = user.count("[page_id")
            data = {"scores": [{"page_id": i, "score": 10} for i in range(1, n + 1)]}
        else:
            data = {
                "answer": "1,577 million",
                "answerable": True,
                "citations": [{"doc": FORBIDDEN, "page_index": 0}, {"doc": "ACME_2022_10K", "page_index": 0}],
            }
        return LLMResult(data, 10, 5, 0.0, 0.01)

    def chat(self, messages, tools=None, max_tokens=None, **_):
        self.prompts.append(json.dumps(messages))
        calls = self.agent_script.pop(0) if self.agent_script else [("submit_answer", {"answer": "done", "answerable": False, "citations": []})]
        tool_calls = [
            SimpleNamespace(id=f"call{i}", type="function", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
            for i, (n, a) in enumerate(calls)
        ]
        msg = SimpleNamespace(content="", tool_calls=tool_calls)
        msg.model_dump = lambda exclude_none=True: {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": t.id, "type": "function", "function": {"name": t.function.name, "arguments": t.function.arguments}}
                for t in tool_calls
            ],
        }
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))
