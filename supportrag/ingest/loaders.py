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
from .images import iter_images
from .membership import Membership, normalize_instrument
from .problem_reports import iter_problem_reports, load_problem_reports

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
            fields = [
                ("Instrument", rec.get("instrument")),
                ("Country", rec.get("country")),
                ("Problem", rec.get("problem")),
                ("Symptoms", rec.get("symptoms")),
                ("Error codes", rec.get("error_codes")),
                ("Resolution", rec.get("resolution")),
                ("Root cause", rec.get("root_cause")),
            ]
            parts = ["{k}: {v}".format(k=k, v=str(v).strip())
                     for k, v in fields if v and str(v).strip()]
            # Chatter thread (Smarteeva cases): a list of discussion messages.
            chatter = rec.get("chatter") or []
            if isinstance(chatter, list) and chatter:
                parts.append("Discussion (chatter):\n"
                             + "\n".join("- " + str(m).strip() for m in chatter))
            text = "\n".join(parts)
            meta = {k: rec.get(k) for k in ("instrument", "product", "country",
                                            "severity") if rec.get(k)}
            # Normalize to a list so retrieval can filter uniformly across types.
            inst = rec.get("instrument") or rec.get("product")
            meta["instruments"] = [normalize_instrument(inst)] if inst else []
            src = Source(
                id="case:" + cid,
                type="case",
                title=title,
                uri=rec.get("uri") or path,
                meta=meta,
            )
            docs.append(Document(source=src, text=text))
    return docs


def iter_kb(directory: str, membership: "Membership" = None, only: str = None):
    """Stream KB Documents. ``only`` filters by class: 'articles' (the ~5k
    troubleshooting/parts/etc.) or 'errorcodes' (the ~96k error-code records),
    or None for both. Error-code files are named ``error...``."""
    for path in _iter_files(directory, (".md", ".markdown")):
        is_ec = os.path.basename(path).startswith("error")
        if only == "articles" and is_ec:
            continue
        if only == "errorcodes" and not is_ec:
            continue
        text = _read(path)
        m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        title = m.group(1).strip() if m else os.path.basename(path)
        images = _MD_IMG_RE.findall(text)
        url_match = _SOURCE_URL_RE.search(text)
        uri = url_match.group(1) if url_match else path
        # The crawler appended '/overview' (an SPA sub-route) -> wrong page.
        if uri.rstrip("/").endswith("/overview"):
            uri = uri.rstrip("/")[: -len("/overview")]
        instruments = membership.instruments_for_kb_file(path) if membership else []
        src = Source(
            id="kb:" + os.path.splitext(os.path.basename(path))[0],
            type="errorcode" if is_ec else "kb",
            title=title,
            uri=uri,
            images=images,
            meta={"instruments": instruments},
        )
        yield Document(source=src, text=text)


def load_kb(directory: str, membership: "Membership" = None) -> List[Document]:
    return list(iter_kb(directory, membership))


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
    # A corrupt/encrypted PDF must not kill the whole streaming ingest.
    try:
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:  # noqa: BLE001 - per-file resilience
        print("  [pdf-fail] %s %s" % (os.path.basename(path), str(e)[:70]))
        return ""


# Low-value / reference document types excluded from the troubleshooting index
# (per-lot QC paperwork, assay reference sheets, marketing). Set SUPPORTRAG_DOCS_ALL=1
# to ingest every doc regardless (and SUPPORTRAG_DOCS_ALLLANG=1 to keep non-English).
_DOC_TYPE_DENY = ("method sheet", "certificate of conformity", "package insert",
                  "marketing", "product mailing")


def _doc_keep(document_type, languages) -> bool:
    if os.environ.get("SUPPORTRAG_DOCS_ALL"):
        return True
    dt = (document_type or "").lower()
    if any(bad in dt for bad in _DOC_TYPE_DENY):
        return False
    if not os.environ.get("SUPPORTRAG_DOCS_ALLLANG"):
        langs = [str(l).lower() for l in (languages or [])]
        if langs and "en" not in langs:        # English-only by default
            return False
    return True


def iter_docs(directory: str):
    """Stream manual/PDF Documents. Filters to high-value English service docs
    (via the doc .meta.json) BEFORE the expensive PDF text extraction."""
    for path in _iter_files(directory, (".txt", ".md", ".markdown", ".pdf")):
        meta = {}
        mp = path + ".meta.json"
        if os.path.exists(mp):
            try:
                m = json.loads(_read(mp))
                meta = {k: m.get(k) for k in ("document_type", "languages")
                        if m.get(k)}
            except (ValueError, OSError):
                pass
        if path.lower().endswith(".pdf"):
            if not _doc_keep(meta.get("document_type"), meta.get("languages")):
                continue                        # skip BEFORE extraction
            text = _read_pdf(path)
            if not text.strip():
                continue
        else:
            text = _read(path)
        title = os.path.splitext(os.path.basename(path))[0]
        yield Document(source=Source(
            id="doc:" + title, type="doc", title=title, uri=path, meta=meta),
            text=text)


def load_docs(directory: str) -> List[Document]:
    return list(iter_docs(directory))


# Default ingest set EXCLUDES the 96k error-codes (opt-in via 'errorcodes') and
# is the basis for the first real run. Order is cheap-first so progress shows.
DEFAULT_SOURCES = ("cases", "chat", "reports", "articles", "docs")
ALL_SOURCES = ("cases", "chat", "reports", "articles", "docs", "errorcodes",
               "images")


def iter_documents(data_dir: str, sources=None, limit: int = 0):
    """Stream Documents from the selected sources, one at a time.

    ``sources`` is any subset of ALL_SOURCES; ``limit`` caps *each* source
    (handy for quick smoke runs). This is the memory-safe path the ingest uses
    instead of materializing the whole ~350k-chunk corpus."""
    sources = list(sources or DEFAULT_SOURCES)
    membership = Membership.load(data_dir)
    kb_dir = os.path.join(data_dir, "kb")

    def capped(gen):
        n = 0
        for d in gen:
            yield d
            n += 1
            if limit and n >= limit:
                break

    if "cases" in sources:
        yield from capped(iter(load_cases(os.path.join(data_dir, "cases"))))
    if "chat" in sources:
        yield from capped(iter(load_chat(os.path.join(data_dir, "chat"))))
    if "reports" in sources:
        yield from capped(iter_problem_reports(data_dir, limit=limit))
    if "articles" in sources:
        yield from capped(iter_kb(kb_dir, membership, only="articles"))
    if "docs" in sources:
        yield from capped(iter_docs(os.path.join(data_dir, "docs")))
    if "errorcodes" in sources:
        yield from capped(iter_kb(kb_dir, membership, only="errorcodes"))
    if "images" in sources:
        yield from capped(iter_images(data_dir))


def count_sources(data_dir: str, sources=None) -> int:
    """Fast estimate of the document target for the selected sources, so the
    ingest can show a real percentage. Reports are approximated (~17 docs/ZIP)."""
    import glob
    sources = set(sources or DEFAULT_SOURCES)
    j = lambda *a: os.path.join(data_dir, *a)  # noqa: E731
    n = 0
    if "cases" in sources:
        n += len(glob.glob(j("cases", "*.json")))
    if "chat" in sources:
        n += len(glob.glob(j("chat", "gchat-*.json")))
    if "reports" in sources:
        att = j("cases", "attachments")
        z = 0
        for d in (os.listdir(att) if os.path.isdir(att) else []):
            dp = os.path.join(att, d)
            if os.path.isdir(dp):
                z += sum(1 for f in os.listdir(dp) if f.lower().endswith(".zip"))
        n += z * 17
    if "articles" in sources:
        n += sum(1 for p in glob.glob(j("kb", "*.md"))
                 if not os.path.basename(p).startswith("error"))
    if "errorcodes" in sources:
        n += len(glob.glob(j("kb", "error*.md")))
    if "docs" in sources:
        for mp in glob.glob(j("docs", "*.pdf.meta.json")):
            try:
                d = json.loads(_read(mp))
            except (ValueError, OSError):
                continue
            if _doc_keep(d.get("document_type"), d.get("languages")):
                n += 1
    if "images" in sources:
        n += len(glob.glob(j("**", "*.caption.json"), recursive=True))
    return n


def load_all(data_dir: str) -> List[Document]:
    """Eager full load (default sources). Prefer :func:`iter_documents` at scale."""
    return list(iter_documents(data_dir, sources=DEFAULT_SOURCES))
