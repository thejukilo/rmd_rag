"""Split Documents into overlapping, citable Chunks.

A simple character-window chunker with overlap. It tries to break on paragraph
boundaries so chunks stay readable. Each chunk keeps its source provenance
(title, uri, type, images) so any retrieved chunk can be cited and rendered.
"""
from __future__ import annotations

from typing import List

from ..models import Chunk, Document


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # Prefer to end on a paragraph or sentence boundary near `end`.
        if end < n:
            window = text[start:end]
            for sep in ("\n\n", "\n", ". "):
                idx = window.rfind(sep)
                if idx > size * 0.5:  # only if reasonably far in
                    end = start + idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def chunk_documents(
    documents: List[Document], size: int, overlap: int
) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in documents:
        parts = _split_text(doc.text, size, overlap)
        for i, part in enumerate(parts):
            chunks.append(
                Chunk(
                    id="{sid}#{i}".format(sid=doc.source.id, i=i),
                    source_id=doc.source.id,
                    source_type=doc.source.type,
                    title=doc.source.title,
                    uri=doc.source.uri,
                    text=part,
                    images=doc.source.images,
                    meta=doc.source.meta,
                )
            )
    return chunks
