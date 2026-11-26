"""Paths and settings shared by every stage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root holding data/, config/, results/. Set RAGBENCH_ROOT when the package is installed elsewhere (Docker).
ROOT = Path(os.getenv("RAGBENCH_ROOT") or Path(__file__).resolve().parents[2])
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
PAGES_PATH = DATA_DIR / "pages.jsonl"
INDEX_DIR = DATA_DIR / "index"
RESULTS_DIR = ROOT / "results"

PDF_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{doc}.pdf"


@dataclass(frozen=True)
class LLMSettings:
    """OpenAI-compatible chat endpoint. Defaults target DeepSeek."""

    api_key: str | None
    base_url: str
    model: str
    # USD per 1M tokens. Check the provider's pricing page; these feed the cost column only.
    price_input: float
    price_output: float

    @classmethod
    def from_env(cls) -> "LLMSettings":
        return cls(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("LLM_MODEL", "deepseek-flash"),
            price_input=float(os.getenv("LLM_PRICE_INPUT_PER_M", "0.30")),
            price_output=float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "1.20")),
        )

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_input + output_tokens * self.price_output) / 1_000_000
