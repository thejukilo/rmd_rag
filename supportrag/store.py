"""Vector stores.

  * InMemoryStore -> pure-python cosine search, persisted to a JSON file.
                     Zero dependencies; fine for the prototype and tests.
  * QdrantStore   -> local on-disk Qdrant (no server). Production-shaped;
                     swap in by setting SUPPORTRAG_STORE=qdrant.

Both share the same tiny interface: upsert(chunks, vectors) and search(vec, k).
"""
from __future__ import annotations

import json
import math
import os
from typing import List, Tuple

from .config import Config
from .models import Chunk


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


class InMemoryStore:
    def __init__(self, cfg: Config):
        os.makedirs(cfg.index_path, exist_ok=True)
        self.path = os.path.join(cfg.index_path, "memory_index.json")
        self._records: List[dict] = []  # {"vec": [...], "payload": {...}}
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                self._records = json.load(f)

    def reset(self) -> None:
        self._records = []
        self._flush()

    def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        for chunk, vec in zip(chunks, vectors):
            self._records.append({"vec": vec, "payload": chunk.to_payload()})
        self._flush()

    def search(self, vector: List[float], k: int) -> List[Tuple[Chunk, float]]:
        scored = [
            (Chunk.from_payload(r["payload"]), _cosine(vector, r["vec"]))
            for r in self._records
        ]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._records)

    def _flush(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._records, f)


class QdrantStore:
    """Local on-disk Qdrant. Lazily imports qdrant_client so the dev path
    never requires it to be installed."""

    COLLECTION = "support_chunks"

    def __init__(self, cfg: Config):
        from qdrant_client import QdrantClient  # lazy import

        os.makedirs(cfg.index_path, exist_ok=True)
        self._qc_mod = __import__("qdrant_client.models", fromlist=["models"])
        self.client = QdrantClient(path=os.path.join(cfg.index_path, "qdrant"))
        self._dim = None  # set on first upsert

    def _ensure_collection(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self.client.collection_exists(self.COLLECTION):
            return
        self.client.create_collection(
            collection_name=self.COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def reset(self) -> None:
        if self.client.collection_exists(self.COLLECTION):
            self.client.delete_collection(self.COLLECTION)

    def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        from qdrant_client.models import PointStruct

        if not vectors:
            return
        self._ensure_collection(len(vectors[0]))
        points = [
            PointStruct(id=i, vector=vec, payload=chunk.to_payload())
            for i, (chunk, vec) in enumerate(
                zip(chunks, vectors), start=self._next_id()
            )
        ]
        self.client.upsert(collection_name=self.COLLECTION, points=points)

    def search(self, vector: List[float], k: int) -> List[Tuple[Chunk, float]]:
        if not self.client.collection_exists(self.COLLECTION):
            return []
        hits = self.client.search(
            collection_name=self.COLLECTION, query_vector=vector, limit=k
        )
        return [(Chunk.from_payload(h.payload), h.score) for h in hits]

    def count(self) -> int:
        if not self.client.collection_exists(self.COLLECTION):
            return 0
        return self.client.count(self.COLLECTION).count

    def _next_id(self) -> int:
        return self.count()


def make_store(cfg: Config):
    if cfg.store == "qdrant":
        return QdrantStore(cfg)
    return InMemoryStore(cfg)
