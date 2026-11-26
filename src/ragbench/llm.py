"""Thin wrapper over an OpenAI-compatible chat API (DeepSeek by default) that records
tokens, cost and latency for every call."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass

from openai import OpenAI

from ragbench.config import LLMSettings


@dataclass
class LLMResult:
    data: dict
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float


# DeepSeek caps concurrent requests per account (5 at low balances), so every call in the
# process shares one limiter. Override with LLM_MAX_CONCURRENCY.
_SLOTS = threading.BoundedSemaphore(int(os.getenv("LLM_MAX_CONCURRENCY", "4")))


class LLM:
    def __init__(self, settings: LLMSettings | None = None):
        self.s = settings or LLMSettings.from_env()
        if not self.s.api_key:
            raise SystemExit("LLM_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = OpenAI(api_key=self.s.api_key, base_url=self.s.base_url, timeout=180, max_retries=6)

    def chat(self, **kwargs):
        """chat.completions.create under the shared concurrency limit."""
        with _SLOTS:
            return self.client.chat.completions.create(model=self.s.model, **kwargs)

    def json_call(
        self, system: str, user: str, max_tokens: int = 8000, retries: int = 2, thinking: bool = True
    ) -> LLMResult:
        """Ask for a JSON object. DeepSeek returns blank content when its JSON is invalid,
        so blank or unparsable output is retried. `thinking=False` turns off DeepSeek's
        reasoning mode for cheap, fast calls such as routing and reranking."""
        tin = tout = 0
        t0 = time.perf_counter()
        last_err = None
        extra = None if thinking else {"thinking": {"type": "disabled"}}
        for _ in range(retries + 1):
            resp = self.chat(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
                extra_body=extra,
            )
            if resp.usage:
                tin += resp.usage.prompt_tokens
                tout += resp.usage.completion_tokens
            content = (resp.choices[0].message.content or "").strip()
            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    break
                last_err = "not an object"
            except json.JSONDecodeError as e:
                last_err = str(e)
        else:
            data = {"error": f"invalid JSON after retries: {last_err}"}
        return LLMResult(data, tin, tout, self.s.cost(tin, tout), time.perf_counter() - t0)
