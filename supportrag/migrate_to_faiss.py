"""One-time migration: copy every vector+payload from the slow local-mode Qdrant
into a FAISS index. No re-embedding — we reuse the vectors already computed.

    SUPPORTRAG_INDEX_PATH=data/.index python -m supportrag.migrate_to_faiss
"""
from __future__ import annotations

import os
import sys
import time

from .config import Config
from .models import Chunk
from .store import FaissStore, QdrantStore


def main() -> int:
    index_path = os.environ.get("SUPPORTRAG_INDEX_PATH", os.path.join("data", ".index"))
    src = QdrantStore(Config(store="qdrant", index_path=index_path))
    total_src = src.count()
    print("source qdrant: %d points" % total_src, flush=True)

    dst = FaissStore(Config(store="faiss", index_path=index_path))
    dst.reset()

    offset = None
    moved = 0
    t0 = time.time()
    while True:
        points, offset = src.client.scroll(
            collection_name=QdrantStore.COLLECTION, limit=5000,
            offset=offset, with_vectors=True, with_payload=True)
        if not points:
            break
        chunks, vecs = [], []
        for p in points:
            if p.vector is None:
                continue
            chunks.append(Chunk.from_payload(p.payload))
            vecs.append(p.vector)
        dst.upsert(chunks, vecs)
        moved += len(chunks)
        print("  migrated %d/%d (%.0fs)" % (moved, total_src, time.time() - t0),
              flush=True)
        if offset is None:
            break
    dst.save()
    print("DONE: faiss index has %d vectors -> %s" % (dst.count(), dst.dir),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
