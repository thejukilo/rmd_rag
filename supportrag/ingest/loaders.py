"""Load each raw source type into a uniform list of Documents.

Supported out of the box (sample-export oriented):
  * cases/*.json  -> support cases (problem + solution)
  * kb/*.md       -> knowledge-base articles (markdown, image refs supported)
  * chat/*.json   -> Google Chat-style threaded exports
  * docs/*.{txt,md,pdf} -> manuals, diagrams-as-text, release notes

PDF parsing is optional: if `pypdf` is not installed the loader logs and skips
PDFs rather than failing the whole ingest.
"""
from __future__ import annotations

import json
import os
import re
from typing import List

from ..models import Document, Source

# Image references inside markdown:  ![alt](path/to/img.png)
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
# Provenance comment written by the KB crawler:  <!-- source-url: https://... -->
_SOURCE_URL_RE = re.compile(r"<!--\s*source-url:\s*(\S+)\s*-->")


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _iter_files(directory: str, exts: tuple) -> List[str]:
    if not os.path.isdir(directory):
        return []
    out = []
    for name in sorted(os.listdir(directory)):
        if name.lower().endswith(exts):
            out.append(os.path.join(directory, name))
    return out


def load_cases(directory: str) -> List[Document]:
    docs: List[Document] = []
    for path in _iter_files(directory, (".json",)):
        data = json.loads(_read(path))
        records = data if isinstance(data, list) else [data]
        for rec in records:
            cid = str(rec.get("id") or os.path.basename(path))
            title = rec.get("title") or rec.get("problem_summary") or "Support case"
            text = "\n".join(
                part for part in [
                    "Problem: " + str(rec.get("problem", "")),
                    "Symptoms: " + str(rec.get("symptoms", "")),
                    "Error codes: " + str(rec.get("error_codes", "")),
                    "Resolution: " + str(rec.get("resolution", "")),
                    "Root cause: " + str(rec.get("root_cause", "")),
                ] if part.split(": ", 1)[1].strip()
            )
            src = Source(
                id="case:" + cid,
                type="case",
                title=title,
                uri=rec.get("uri", path),
                meta={k: rec.get(k) for k in ("instrument", "product", "severity")
                      if rec.get(k)},
            )
            docs.append(Document(source=src, text=text))
    return docs


def load_kb(directory: str) -> List[Document]:
    docs: List[Document] = []
    for path in _iter_files(directory, (".md", ".markdown")):
        text = _read(path)
        # First markdown heading becomes the title.
        m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        title = m.group(1).strip() if m else os.path.basename(path)
        images = _MD_IMG_RE.findall(text)
        # Prefer the original web URL (written by the crawler) for citations,
        # falling back to the local file path.
        url_match = _SOURCE_URL_RE.search(text)
        uri = url_match.group(1) if url_match else path
        src = Source(
            id="kb:" + os.path.splitext(os.path.basename(path))[0],
            type="kb",
            title=title,
            uri=uri,
            images=images,
        )
        docs.append(Document(source=src, text=text))
    return docs


def load_chat(directory: str) -> List[Document]:
    """Expects a list of threads, each: {id, title, messages:[{author,text}]}."""
    docs: List[Document] = []
    for path in _iter_files(directory, (".json",)):
        data = json.loads(_read(path))
        threads = data if isinstance(data, list) else [data]
        for thread in threads:
            tid = str(thread.get("id") or os.path.basename(path))
            title = thread.get("title") or "Engineer chat thread"
            msgs = thread.get("messages", [])
            text = "\n".join(
                "{author}: {text}".format(
                    author=m.get("author", "unknown"), text=m.get("text", "")
                )
                for m in msgs
            )
            src = Source(
                id="chat:" + tid,
                type="chat",
                title=title,
                uri=thread.get("uri", path),
            )
            docs.append(Document(source=src, text=text))
    return docs


def _read_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader  # lazy, optional
    except ImportError:
        print("  [skip] pypdf not installed; skipping PDF:", path)
        return ""
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_docs(directory: str) -> List[Document]:
    docs: List[Document] = []
    for path in _iter_files(directory, (".txt", ".md", ".markdown", ".pdf")):
        if path.lower().endswith(".pdf"):
            text = _read_pdf(path)
            if not text.strip():
                continue
        else:
            text = _read(path)
        title = os.path.splitext(os.path.basename(path))[0]
        src = Source(
            id="doc:" + title,
            type="doc",
            title=title,
            uri=path,
        )
        docs.append(Document(source=src, text=text))
    return docs


def load_all(data_dir: str) -> List[Document]:
    return (
        load_cases(os.path.join(data_dir, "cases"))
        + load_kb(os.path.join(data_dir, "kb"))
        + load_chat(os.path.join(data_dir, "chat"))
        + load_docs(os.path.join(data_dir, "docs"))
    )
