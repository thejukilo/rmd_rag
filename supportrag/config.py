"""Runtime configuration, driven entirely by environment variables.

Defaults are chosen so the project runs end-to-end with ZERO external
dependencies (backend=dev, store=memory). Flip SUPPORTRAG_BACKEND=ollama and
SUPPORTRAG_STORE=qdrant once Ollama + qdrant-client are installed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # "dev"  -> fake, deterministic, no network (for plumbing/tests)
    # "ollama" -> real local models served by Ollama (zero egress)
    backend: str = _env("SUPPORTRAG_BACKEND", "dev")

    # "memory" -> pure-python cosine search, persisted to JSON
    # "qdrant" -> local Qdrant (on-disk, no server needed)
    store: str = _env("SUPPORTRAG_STORE", "memory")

    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    chat_model: str = _env("SUPPORTRAG_CHAT_MODEL", "qwen2.5vl:7b")
    embed_model: str = _env("SUPPORTRAG_EMBED_MODEL", "bge-m3")

    # Default points at the committed synthetic corpus. Point this at
    # "data/raw" (git-ignored) once collectors have pulled real exports.
    data_dir: str = _env("SUPPORTRAG_DATA_DIR", os.path.join("data", "samples"))
    index_path: str = _env("SUPPORTRAG_INDEX_PATH", os.path.join("data", ".index"))

    embed_batch: int = int(_env("SUPPORTRAG_EMBED_BATCH", "256"))
    top_k: int = int(_env("SUPPORTRAG_TOP_K", "5"))
    chunk_size: int = int(_env("SUPPORTRAG_CHUNK_SIZE", "900"))
    chunk_overlap: int = int(_env("SUPPORTRAG_CHUNK_OVERLAP", "150"))

    # Below this retrieval score, a chunk is treated as irrelevant. Keeping
    # weak matches out of context is half the battle against hallucination.
    min_score: float = float(_env("SUPPORTRAG_MIN_SCORE", "0.15"))


def load_config() -> Config:
    return Config()
