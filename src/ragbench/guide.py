"""Financial calculation conventions appended to the answering prompts.

The guide is general (formulas and reading rules), never per-question answers. It was written from
the error analysis in results/ERROR_ANALYSIS.md. Set RAGBENCH_GUIDE=0 to turn it off so runs with
and without it can be compared.
"""

from __future__ import annotations

import os

from ragbench.config import ROOT

GUIDE_PATH = ROOT / "prompts" / "finance_conventions.md"


def guide_enabled() -> bool:
    return os.getenv("RAGBENCH_GUIDE", "1") != "0"


def with_guide(system: str) -> str:
    """Return `system` with the conventions guide appended when enabled."""
    if not guide_enabled():
        return system
    return system + "\n\n" + GUIDE_PATH.read_text(encoding="utf-8").strip()


def run_tag() -> str:
    """Suffix for run names so results/runs.csv shows whether the guide was on."""
    return "+guide" if guide_enabled() else ""
