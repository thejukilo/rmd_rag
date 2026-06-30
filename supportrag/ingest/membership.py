"""Per-instrument tagging for the unified KB.

The cobas family shares most RDKM articles, so `kb/` stores each article once.
The collector `article_membership.py` recorded, for every article, the full set
of products it belongs to in `_manifests/article_products.json`:

    { "<section>-<id>": [<product_id>, ...], ... }

This helper turns that into instrument *names* so any KB chunk can be filtered/
scoped to "8800 only" etc. at retrieval time. Error-codes are not in the index
(they're cross-instrument) and simply come back untagged.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

# RDKM product id -> human instrument name (the 5-strong cobas family).
PRODUCT_NAMES: Dict[int, str] = {
    11064: "cobas 6800",
    398332: "cobas 6800 v2",
    212573: "cobas 8800",
    398333: "cobas 8800 v2",
    335713: "cobas 5800",
}

# kb filename -> "<section>-<id>" key (sections are single lowercase tokens).
_KB_KEY_RE = re.compile(r"^([a-z]+)-(\d+)-")


def normalize_instrument(name: Optional[str]) -> str:
    """Canonical instrument tag so tags from cases ('cobas 8800 V2'), KB
    membership ('cobas 8800 v2'), and reports all match for filtering."""
    if not name:
        return ""
    return re.sub(r"\s+", " ", name.strip()).lower()


# --- instrument matching / detection for query-time scoping --------------------
_MODEL_RE = re.compile(r"\b(5800|6800|8800)\b")


def model_of(text: str) -> Optional[tuple]:
    """(model_number, has_v2) from a string, or None if no cobas model found."""
    if not text:
        return None
    low = text.lower()
    m = _MODEL_RE.search(low)
    if not m:
        return None
    return (m.group(1), "v2" in low)


def instrument_matches(tags: List[str], want: str) -> bool:
    """Does any instrument tag satisfy the requested instrument?

    '8800'    -> matches base 8800 and 8800 v2 (inclusive, generic number).
    '8800 v2' -> matches only 8800 v2 (explicit v2 required)."""
    w = model_of(want)
    if not w:
        return False
    wnum, want_v2 = w
    for t in tags:
        tm = model_of(t)
        if not tm:
            continue
        tnum, tv2 = tm
        if tnum == wnum and (not want_v2 or tv2):
            return True
    return False


def passes_instrument(tags: List[str], want: Optional[str]) -> bool:
    """Filter predicate: no filter -> keep all; untagged chunks (cross-instrument
    error-codes, chat) are kept; a chunk is dropped only when it carries tags
    that are all for a *different* instrument."""
    if not want:
        return True
    if not tags:
        return True
    return instrument_matches(tags, want)


# Models a free-text question may mention, longest/most-specific first so
# '8800 v2' wins over '8800'.
_DETECT_ORDER = ["6800 v2", "8800 v2", "5800", "6800", "8800"]


def detect_instrument(text: str) -> Optional[str]:
    """Pull an instrument out of a user's question, if they named one."""
    low = (text or "").lower()
    for token in _DETECT_ORDER:
        if token in low:
            return "cobas " + token
    return None


def kb_key(filename: str) -> Optional[str]:
    m = _KB_KEY_RE.match(os.path.basename(filename))
    return "%s-%s" % (m.group(1), m.group(2)) if m else None


class Membership:
    def __init__(self, index: Dict[str, List[int]],
                 names: Optional[Dict[int, str]] = None) -> None:
        self.index = index
        self.names = names or PRODUCT_NAMES

    @classmethod
    def load(cls, data_dir: str) -> "Membership":
        path = os.path.join(data_dir, "_manifests", "article_products.json")
        index: Dict[str, List[int]] = {}
        if os.path.exists(path):
            try:
                index = json.load(open(path, encoding="utf-8"))
            except (ValueError, OSError):
                index = {}
        return cls(index)

    def instruments_for_key(self, key: Optional[str]) -> List[str]:
        if not key:
            return []
        pids = self.index.get(key) or []
        return [self.names.get(p, str(p)) for p in pids]

    def instruments_for_kb_file(self, filename: str) -> List[str]:
        return self.instruments_for_key(kb_key(filename))
