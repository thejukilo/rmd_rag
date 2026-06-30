"""Embedding and chat backends.

Two implementations of each, behind a tiny protocol, so the rest of the system
never knows whether it's talking to a real local model or a fake one:

  * Ollama* -> real local models (zero egress), via Ollama's HTTP API.
  * Fake*   -> deterministic, dependency-free; used for `backend=dev`, tests,
               and proving the pipeline before any model is downloaded.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from typing import List, Optional

from .config import Config

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Tiny stopword set so the dev embeddings don't score documents as "similar"
# purely because they share filler words. Only affects FakeEmbeddings; the real
# bge-m3 model handles this semantically.
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it of on or the to "
    "what when where which who why with you your this that these those my me "
    "can could should would will have has had not no".split()
)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(text: str) -> List[str]:
    return [t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1]


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


# --------------------------------------------------------------------------- #
# Ollama HTTP helpers (stdlib only — no `requests` dependency)
# --------------------------------------------------------------------------- #
def _ollama_post(url: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #
class OllamaEmbeddings:
    def __init__(self, cfg: Config):
        self.url = cfg.ollama_url.rstrip("/") + "/api/embed"
        self.model = cfg.embed_model
        self._dim = 1024  # bge-m3; refined after first success

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        # Ollama 400s on empty/whitespace input -> substitute a placeholder so
        # the chunk still gets a (near-meaningless) vector and alignment holds.
        clean = [t if t and t.strip() else " " for t in texts]
        try:
            out = _ollama_post(self.url, {"model": self.model, "input": clean})
            embs = out["embeddings"]
            if len(embs) == len(clean):
                self._dim = len(embs[0]) if embs and embs[0] else self._dim
                return embs
        except Exception:  # noqa: BLE001 - fall through to split/skip
            pass
        # Recursive bisection: a too-large batch or one poison input self-heals.
        if len(clean) == 1:
            print("  [embed-skip] un-embeddable chunk (%d chars) -> zero vector"
                  % len(clean[0]))
            return [[0.0] * self._dim]
        mid = len(clean) // 2
        return self.embed_texts(texts[:mid]) + self.embed_texts(texts[mid:])


class FakeEmbeddings:
    """Hashed bag-of-words -> fixed-dim vector. Shared words => higher cosine.

    Good enough to retrieve the right document in tests; meaningless otherwise.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in _content_tokens(text):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        return _l2_normalize(vec)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]


# --------------------------------------------------------------------------- #
# Chat backends
# --------------------------------------------------------------------------- #
class OllamaChat:
    def __init__(self, cfg: Config):
        self.url = cfg.ollama_url.rstrip("/") + "/api/chat"
        self.model = cfg.chat_model

    def generate(
        self, system: str, user: str, images_b64: Optional[List[str]] = None
    ) -> str:
        user_msg = {"role": "user", "content": user}
        if images_b64:
            user_msg["images"] = images_b64  # Ollama accepts base64 images here
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                user_msg,
            ],
            "stream": False,
            # Low temperature: we want grounded recall, not creativity.
            "options": {"temperature": 0.1},
        }
        out = _ollama_post(self.url, payload)
        return out["message"]["content"]


class FakeChat:
    """Deterministic extractive 'answerer'.

    It does not reason. It pulls the lines out of the CONTEXT block that the
    pipeline built and echoes them back with their [S#] citations, or returns
    the refusal text when no context was supplied. This exercises the exact
    grounding/citation/refusal path the real model will follow.
    """

    NO_CONTEXT_MARKER = "(no relevant sources found)"

    def generate(
        self, system: str, user: str, images_b64: Optional[List[str]] = None
    ) -> str:
        if self.NO_CONTEXT_MARKER in user:
            return (
                "I don't have information about that in the available sources. "
                "Please escalate to a senior engineer or add the relevant "
                "documentation to the knowledge base."
            )

        # Extract context lines that carry a [S#] citation tag.
        cited_lines = [
            ln.strip()
            for ln in user.splitlines()
            if re.search(r"\[S\d+\]", ln) and ln.strip()
        ]
        head = cited_lines[:4]
        body = "\n".join("- " + ln for ln in head)
        note = ""
        if images_b64:
            note = (
                "\n\n(Note: running in dev/mock mode — image was received but "
                "not actually analysed. Switch SUPPORTRAG_BACKEND=ollama with a "
                "vision model for real image understanding.)"
            )
        return (
            "Based on the available sources:\n" + body +
            "\n\nAlways verify against the cited source before acting." + note
        )


# --------------------------------------------------------------------------- #
# Factories
# --------------------------------------------------------------------------- #
def make_embeddings(cfg: Config):
    if cfg.backend == "ollama":
        return OllamaEmbeddings(cfg)
    return FakeEmbeddings()


def make_chat(cfg: Config):
    if cfg.backend == "ollama":
        return OllamaChat(cfg)
    return FakeChat()
