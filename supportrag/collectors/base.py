"""Shared helpers for collectors: slugs, output paths, and writing normalized
files into the data/raw ingestion contract."""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_len: int = 60) -> str:
    s = _SLUG_RE.sub("-", (text or "").lower()).strip("-")
    if not s:
        s = "item"
    return s[:max_len].strip("-")


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def ensure_dirs(out_dir: str) -> None:
    for sub in ("cases", "kb", "chat", "docs", "images"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_case(out_dir: str, case: Dict[str, Any]) -> str:
    cid = slugify(str(case.get("id") or case.get("title") or "case"))
    path = os.path.join(out_dir, "cases", cid + ".json")
    write_json(path, case)
    return path


def write_thread(out_dir: str, thread: Dict[str, Any]) -> str:
    tid = slugify(str(thread.get("id") or thread.get("title") or "thread"))
    path = os.path.join(out_dir, "chat", tid + ".json")
    write_json(path, thread)
    return path


def write_kb_article(out_dir: str, slug: str, markdown: str) -> str:
    path = os.path.join(out_dir, "kb", slug + ".md")
    write_text(path, markdown)
    return path


def write_manifest(out_dir: str, collector: str, stats: Dict[str, Any]) -> None:
    """Record what a collector run produced (for provenance / debugging)."""
    path = os.path.join(out_dir, "_manifests", collector + ".json")
    write_json(path, stats)
