"""Download FinanceBench questions and the PDFs they reference, then parse PDFs page by page."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import requests
from tqdm import tqdm

from ragbench.config import DATA_DIR, PAGES_PATH, PDF_DIR, PDF_URL, QUESTIONS_PATH


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare_questions() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("PatronusAI/financebench", split="train")
    rows = []
    for r in ds:
        rows.append(
            {
                "id": r["financebench_id"],
                "doc": r["doc_name"],
                "question": r["question"],
                "answer": r["answer"],
                "question_type": r["question_type"],
                "question_reasoning": r["question_reasoning"],
                # Gold evidence keeps the dataset's own page number; parse_pdfs() checks which
                # numbering it uses against the parsed text.
                "evidence": [
                    {
                        "doc": e["doc_name"],
                        "page": e["evidence_page_num"],
                        "text": e["evidence_text"],
                        "page_text": e["evidence_text_full_page"],
                    }
                    for e in r["evidence"]
                ],
            }
        )
    write_jsonl(QUESTIONS_PATH, rows)
    return rows


def download_pdfs(docs: list[str]) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for doc in tqdm(sorted(docs), desc="pdfs"):
        path = PDF_DIR / f"{doc}.pdf"
        if path.exists() and path.stat().st_size > 0:
            continue
        resp = requests.get(PDF_URL.format(doc=doc), timeout=120)
        resp.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(resp.content)
        tmp.replace(path)


def parse_pdfs(docs: list[str]) -> list[dict]:
    """One row per page. `page` is 0-based, matching PyMuPDF's page index."""
    rows = []
    for doc in tqdm(sorted(docs), desc="parse"):
        with pymupdf.open(PDF_DIR / f"{doc}.pdf") as pdf:
            for i, page in enumerate(pdf):
                rows.append({"doc": doc, "page": i, "text": page.get_text("text")})
    write_jsonl(PAGES_PATH, rows)
    return rows


def _norm(s: str) -> str:
    # The dataset's page text drops non-ASCII characters (curly quotes, checkboxes, nbsp),
    # so compare ASCII letters and digits only.
    return "".join(ch for ch in s.lower() if ch.isascii() and ch.isalnum())


def check_page_alignment(questions: list[dict], pages: list[dict]) -> dict:
    """Compare each gold page's full text with our parsed pages at offsets -1, 0, +1.

    Tells us whether the dataset's `evidence_page_num` is 0-based like PyMuPDF.
    """
    by_key = {(p["doc"], p["page"]): _norm(p["text"]) for p in pages}
    counts = {-1: 0, 0: 0, 1: 0, "none": 0}
    for q in questions:
        for e in q["evidence"]:
            gold = _norm(e["page_text"])[:400]
            matched = False
            for off in (0, -1, 1):
                text = by_key.get((e["doc"], e["page"] + off))
                if text is not None and gold and gold[:200] in text:
                    counts[off] += 1
                    matched = True
                    break
            if not matched:
                counts["none"] += 1
    return counts


def prepare() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    questions = prepare_questions()
    docs = sorted({q["doc"] for q in questions} | {e["doc"] for q in questions for e in q["evidence"]})
    print(f"questions={len(questions)} docs={len(docs)}")
    download_pdfs(docs)
    pages = parse_pdfs(docs)
    print(f"pages={len(pages)}")
    print("gold page alignment (offset -> evidence count):", check_page_alignment(questions, pages))
