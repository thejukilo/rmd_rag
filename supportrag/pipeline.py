"""End-to-end RAG pipeline: ingest -> retrieve -> grounded answer.

Covers all three user stories:
  * ask()        : text question (incl. pasted problem reports)  [stories 1 & 3]
  * ask_image()  : image + optional question                     [story 2]
"""
from __future__ import annotations

import base64
import os
from typing import List, Optional

from .backends import make_chat, make_embeddings
from .config import Config
from .ingest.chunk import chunk_documents
from .ingest.loaders import load_all
from .models import Answer, Retrieved
from .prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    build_vision_user_prompt,
)
from .store import make_store


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.embeddings = make_embeddings(cfg)
        self.chat = make_chat(cfg)
        self.store = make_store(cfg)

    # --------------------------- ingestion --------------------------------- #
    def ingest(self, reset: bool = True) -> int:
        if reset and hasattr(self.store, "reset"):
            self.store.reset()
            # Re-create a fresh store handle after reset for clean state.
            self.store = make_store(self.cfg)
            if hasattr(self.store, "reset"):
                self.store.reset()

        documents = load_all(self.cfg.data_dir)
        chunks = chunk_documents(
            documents, self.cfg.chunk_size, self.cfg.chunk_overlap
        )
        if not chunks:
            return 0
        # Embed in batches so large corpora don't hit one huge request/timeout;
        # write to the store once at the end (one index flush).
        texts = [c.text for c in chunks]
        batch = self.cfg.embed_batch
        vectors = []
        for i in range(0, len(texts), batch):
            vectors.extend(self.embeddings.embed_texts(texts[i:i + batch]))
            print("  embedded %d/%d chunks" % (min(i + batch, len(texts)),
                                               len(texts)), end="\r")
        print()
        self.store.upsert(chunks, vectors)
        return len(chunks)

    # --------------------------- retrieval --------------------------------- #
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Retrieved]:
        k = k or self.cfg.top_k
        qvec = self.embeddings.embed_texts([query])[0]
        hits = self.store.search(qvec, k)
        return [
            Retrieved(chunk=chunk, score=score)
            for chunk, score in hits
            if score >= self.cfg.min_score
        ]

    # --------------------------- generation -------------------------------- #
    def ask(self, question: str, k: Optional[int] = None) -> Answer:
        results = self.retrieve(question, k)
        user_prompt = build_user_prompt(question, results)
        text = self.chat.generate(SYSTEM_PROMPT, user_prompt)
        return Answer(text=text, sources=results, grounded=bool(results))

    def ask_image(
        self,
        image_path: str,
        question: str = "",
        k: Optional[int] = None,
    ) -> Answer:
        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("ascii")

        # Retrieval query: the engineer's words, or a generic equipment probe.
        # (A future enhancement is to caption the image first, then retrieve on
        #  the caption — see README "Roadmap".)
        query = question or "instrument equipment identification troubleshooting"
        results = self.retrieve(query, k)
        user_prompt = build_vision_user_prompt(question, results)
        text = self.chat.generate(
            SYSTEM_PROMPT, user_prompt, images_b64=[img_b64]
        )
        return Answer(text=text, sources=results, grounded=bool(results))


def render_answer(answer: Answer) -> str:
    """Format an Answer for the terminal: prose + a sources/citations block."""
    out = [answer.text.strip(), ""]
    if not answer.sources:
        out.append("Sources: none (answer not grounded — treat with caution).")
        return "\n".join(out)

    out.append("Sources:")
    for i, r in enumerate(answer.sources, start=1):
        c = r.chunk
        line = "  [S{n}] {title}  ({type}, score={score:.2f})".format(
            n=i, title=c.title, type=c.source_type, score=r.score
        )
        out.append(line)
        if c.uri:
            out.append("        {uri}".format(uri=c.uri))
        for img in c.images:
            out.append("        image: {img}".format(img=img))
    return "\n".join(out)
