"""Split each page into overlapping token windows. Chunks never cross a page boundary,
so every chunk keeps exactly one (doc, page) for citation and evaluation."""

from __future__ import annotations

from typing import Callable


def chunk_page(
    doc: str,
    page: int,
    text: str,
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    size: int = 300,
    overlap: int = 50,
) -> list[dict]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    ids = encode(text)
    if not ids:
        return []
    step = size - overlap
    chunks = []
    start = 0
    while True:
        window = ids[start : start + size]
        body = decode(window).strip()
        if body:
            chunks.append({"doc": doc, "page": page, "chunk": len(chunks), "text": body})
        if start + size >= len(ids):
            break
        start += step
    return chunks
