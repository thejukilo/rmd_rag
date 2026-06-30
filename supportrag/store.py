"""Vector stores.

  * InMemoryStore -> pure-python cosine search, persisted to a JSON file.
                     Zero dependencies; fine for the prototype and tests.
  * QdrantStore   -> local on-disk Qdrant (no server). Production-shaped;
                     swap in by setting SUPPORTRAG_STORE=qdrant.

Both share the same tiny interface: upsert(chunks, vectors) and search(vec, k).
"""
from __future__ import annotations

import hashlib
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

    @staticmethod
    def _point_id(chunk_id: str) -> int:
        # Deterministic 60-bit id from the chunk id so re-ingesting the same
        # chunk overwrites rather than duplicates -> idempotent / resumable.
        return int(hashlib.md5(chunk_id.encode("utf-8")).hexdigest()[:15], 16)

    def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        from qdrant_client.models import PointStruct

        if not vectors:
            return
        self._ensure_collection(len(vectors[0]))
        points = [
            PointStruct(id=self._point_id(chunk.id), vector=vec,
                        payload=chunk.to_payload())
            for chunk, vec in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.COLLECTION, points=points)

    def search(self, vector: List[float], k: int) -> List[Tuple[Chunk, float]]:
        if not self.client.collection_exists(self.COLLECTION):
            return []
        # qdrant-client >=1.10 replaced .search() with .query_points(); fall back
        # to .search() for older clients.
        if hasattr(self.client, "query_points"):
            hits = self.client.query_points(
                collection_name=self.COLLECTION, query=vector, limit=k
            ).points
        else:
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


class FaissStore:
    """In-process FAISS index — fast opens (mmap) and ~20ms exact cosine search
    over hundreds of thousands of vectors, no server/Docker needed. This is the
    serving store at scale (local-mode Qdrant degrades past ~20k points).

    Vectors are L2-normalized so inner product == cosine. Payloads live in a
    sidecar JSONL, index-aligned with the FAISS row order."""

    def __init__(self, cfg: Config):
        import faiss          # pip install faiss-cpu
        import numpy as np
        self._faiss = faiss
        self._np = np
        self.dir = os.path.join(cfg.index_path, "faiss")
        os.makedirs(self.dir, exist_ok=True)
        self.ipath = os.path.join(self.dir, "index.faiss")
        self.ppath = os.path.join(self.dir, "payloads.jsonl")
        self.index = None
        self.payloads: List[dict] = []
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.ipath):
            try:
                self.index = self._faiss.read_index(
                    self.ipath, self._faiss.IO_FLAG_MMAP)
            except Exception:  # noqa: BLE001 - mmap unsupported -> full read
                self.index = self._faiss.read_index(self.ipath)
        if os.path.exists(self.ppath):
            with open(self.ppath, encoding="utf-8") as f:
                self.payloads = [json.loads(line) for line in f if line.strip()]

    def reset(self) -> None:
        self.index = None
        self.payloads = []
        for p in (self.ipath, self.ppath):
            if os.path.exists(p):
                os.remove(p)

    def _norm(self, vectors):
        a = self._np.asarray(vectors, dtype="float32")
        if a.ndim == 1:
            a = a.reshape(1, -1)
        n = self._np.linalg.norm(a, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return a / n

    def upsert(self, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        if not vectors:
            return
        a = self._norm(vectors)
        if self.index is None:
            self.index = self._faiss.IndexFlatIP(a.shape[1])
        self.index.add(a)
        with open(self.ppath, "a", encoding="utf-8") as f:
            for c in chunks:
                payload = c.to_payload()
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self.payloads.append(payload)
        self._dirty = True

    def save(self) -> None:
        if self.index is not None and self._dirty:
            self._faiss.write_index(self.index, self.ipath)
            self._dirty = False

    def search(self, vector: List[float], k: int) -> List[Tuple[Chunk, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        scores, idxs = self.index.search(self._norm(vector), k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if 0 <= idx < len(self.payloads):
                out.append((Chunk.from_payload(self.payloads[idx]), float(score)))
        return out

    def count(self) -> int:
        return self.index.ntotal if self.index is not None else 0

    # --- case <-> image cross-linking (built once from payloads) ----------- #
    def _build_links(self) -> None:
        from collections import defaultdict
        self._imgs_by_case = defaultdict(list)
        self._case_by_id = {}
        for i, pl in enumerate(self.payloads):
            st = pl.get("source_type")
            meta = pl.get("meta") or {}
            if st == "image":
                cid = meta.get("case_id")
                if cid:
                    self._imgs_by_case[str(cid)].append(i)
            elif st == "case":
                sid = pl.get("source_id", "")
                cid = sid[len("case:"):] if sid.startswith("case:") else None
                if cid and cid not in self._case_by_id:
                    self._case_by_id[cid] = i

    def images_for_case(self, case_id: str, limit: int = 2) -> List[Chunk]:
        if not hasattr(self, "_imgs_by_case"):
            self._build_links()
        return [Chunk.from_payload(self.payloads[i])
                for i in self._imgs_by_case.get(str(case_id), [])[:limit]]

    def case_chunk(self, case_id: str):
        if not hasattr(self, "_case_by_id"):
            self._build_links()
        i = self._case_by_id.get(str(case_id))
        return Chunk.from_payload(self.payloads[i]) if i is not None else None


def make_store(cfg: Config):
    if cfg.store == "faiss":
        return FaissStore(cfg)
    if cfg.store == "qdrant":
        return QdrantStore(cfg)
    return InMemoryStore(cfg)
