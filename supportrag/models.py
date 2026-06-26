"""Core data structures shared across ingestion, retrieval, and generation."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


@dataclass
class Source:
    """A single origin document: one case, KB article, chat thread, or doc."""
    id: str
    type: str            # case | kb | chat | doc
    title: str
    uri: str = ""        # link back to the system of record (or file path)
    images: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """A Source plus its full extracted text, prior to chunking."""
    source: Source
    text: str


@dataclass
class Chunk:
    """A retrievable unit of text with the provenance needed to cite it."""
    id: str
    source_id: str
    source_type: str
    title: str
    uri: str
    text: str
    images: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_payload(d: Dict[str, Any]) -> "Chunk":
        return Chunk(**d)


@dataclass
class Retrieved:
    """A chunk returned from search, with its similarity score."""
    chunk: Chunk
    score: float


@dataclass
class Answer:
    """A grounded answer plus the exact sources it was allowed to draw on."""
    text: str
    sources: List[Retrieved] = field(default_factory=list)
    grounded: bool = True   # False when no usable context was found
