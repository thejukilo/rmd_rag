"""Structured parsers for Roche RDKM (rdkm.roche.com) knowledge pages.

rdkm.roche.com is an Angular SPA behind login: content is JavaScript-rendered,
lists lazy-load on scroll, and images are short-lived Azure SAS URLs. A plain
HTTP GET returns an empty shell, so the *fetching* layer must be either the
backend JSON API or a headless browser (Playwright). This module is the
**parser** both routes feed into — given a fully-rendered page's HTML, it
extracts structured data. Standard library only.

Two page kinds:
  * LIST page  (e.g. .../products/11064/components) -> inventory of article
    cards: {product_id, section, id, url, title, desc}
  * ARTICLE page (e.g. .../components/283788/overview) -> the article itself
    (built once we have a saved article page to validate selectors against).

Sections we care about: components, materials, content-groups, documents,
troubleshooting, procedures, backgrounds, error-codes.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

from .base import ensure_dirs, short_hash, slugify, write_manifest, write_text

API_BASE = "https://onekm-web-api-prd.azurewebsites.net/api/v1"
SITE_BASE = "https://rdkm.roche.com"

# section -> search `type` string + article API path + handling kind.
# Confirmed live: components. error-codes & troubleshooting are served by a
# DIFFERENT API (the search `type` filter returns 0), so they're omitted until
# we capture that endpoint. documents are file attachments (PDF), not HTML.
SECTION_MAP = {
    "components":     {"type": "Component",    "path": "components",     "kind": "article"},
    "backgrounds":    {"type": "Background",   "path": "backgrounds",    "kind": "article"},
    "procedures":     {"type": "Procedure",    "path": "procedures",     "kind": "article"},
    "content-groups": {"type": "ContentGroup", "path": "content-group", "kind": "article"},
    "parts":          {"type": "Part",         "path": "parts",          "kind": "article"},
    "documents":      {"type": "Document",     "path": "documents",      "kind": "document"},
}

# Matches an article link: /explore/products/<pid>/<section>/<id>[/overview]
# but NOT a section landing page (no trailing /<id>).
ARTICLE_HREF = re.compile(
    r"/explore/products/(\d+)/([a-z][a-z-]*)/(\d+)(?:/[a-z]+)?/?$"
)


# Trailing SPA "view" segments to drop so a list-card link and an article-page
# link collapse to the same canonical resource URL.
_VIEW_SUFFIX = re.compile(r"/(overview|edit|details|history)$")


def _canonical_url(href: str) -> str:
    parts = urlsplit(href)
    path = _VIEW_SUFFIX.sub("", parts.path.rstrip("/"))
    if parts.scheme and parts.netloc:
        return urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    return path


def _clean(text: str) -> str:
    return " ".join(text.split())


class _ListParser(HTMLParser):
    """Collect article cards from a rendered LIST page.

    Generic across sections: it keys off the article-URL pattern rather than a
    section-specific CSS class, so components / documents / error-codes / etc.
    all parse the same way. A card's short description (the <p> with a
    'card-desc' class right after the title link) is captured when present.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cards: List[Dict[str, str]] = []
        self._href: Optional[str] = None
        self._title_parts: List[str] = []
        self._capturing_title = False
        self._pending_desc_card: Optional[Dict[str, str]] = None
        self._desc_parts: List[str] = []
        self._capturing_desc = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "") or ""
        if tag == "a" and a.get("href") and ARTICLE_HREF.search(a["href"]):
            self._href = a["href"]
            self._title_parts = []
            self._capturing_title = True
        elif (tag == "p" and "card-desc" in cls
              and self._pending_desc_card is not None):
            self._desc_parts = []
            self._capturing_desc = True

    def handle_data(self, data):
        if self._capturing_title:
            self._title_parts.append(data)
        elif self._capturing_desc:
            self._desc_parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._capturing_title:
            self._capturing_title = False
            title = _clean("".join(self._title_parts))
            m = ARTICLE_HREF.search(self._href or "")
            if m and len(title) > 1:
                card = {
                    "product_id": m.group(1),
                    "section": m.group(2),
                    "id": m.group(3),
                    "url": _canonical_url(self._href),
                    "title": title,
                    "desc": "",
                }
                self.cards.append(card)
                self._pending_desc_card = card
            self._href = None
        elif tag == "p" and self._capturing_desc:
            self._capturing_desc = False
            if self._pending_desc_card is not None:
                self._pending_desc_card["desc"] = _clean("".join(self._desc_parts))
                self._pending_desc_card = None


def parse_list_html(html: str) -> List[Dict[str, str]]:  # noqa: D401 (kept below)
    return _parse_list_html(html)


# =========================================================================== #
# Article content: rich HTML (data.description) -> structured markdown
# =========================================================================== #
_VIDEO_EXT = (".mp4", ".webm", ".m3u8", ".mov")


def _media_kind(url: str) -> str:
    low = url.lower().split("?")[0]
    return "video" if low.endswith(_VIDEO_EXT) else "image"


class _MarkdownConverter(HTMLParser):
    """Convert RDKM article HTML into structured markdown + a media list.

    Handles the tags actually used by RDKM content: tables (-> markdown
    tables), images, <video>/<source> and ephox-embedded mp4s, links, lists,
    headings, paragraphs, figure/figcaption. Media (images + videos) are
    registered and referenced by a placeholder the collector rewrites to the
    downloaded local path.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: List[str] = []
        self.media: List[Dict[str, str]] = []
        self._inline: List[str] = []
        self._prefix = ""           # block prefix: "## ", "- ", ""
        # link capture
        self._href = None
        self._link_text: List[str] = []
        self._in_link = False
        # table state
        self._table = None          # {"rows": [...], "header": bool}
        self._row = None
        self._cell = None
        self._cell_header = False
        # figure caption
        self._in_caption = False
        self._caption: List[str] = []
        self._in_video = False

    # -- helpers ----------------------------------------------------------- #
    def _target(self) -> List[str]:
        if self._in_link:
            return self._link_text
        if self._cell is not None:
            return self._cell
        if self._in_caption:
            return self._caption
        return self._inline

    def _emit(self, s: str) -> None:
        self._target().append(s)

    def _register_media(self, url, alt="", title="", kind=None) -> str:
        if not url:
            return ""
        idx = len(self.media)
        self.media.append({
            "url": url, "alt": alt or title or "", "title": title or alt or "",
            "kind": kind or _media_kind(url), "filename": "",
        })
        return "@@MEDIA{i}@@".format(i=idx)

    def _flush_block(self) -> None:
        text = "".join(self._inline).strip()
        if text:
            self.blocks.append(self._prefix + text)
        self._inline = []
        self._prefix = ""

    # -- parser callbacks -------------------------------------------------- #
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self._flush_block()
            self._table = {"rows": [], "header": False}
        elif tag == "tr" and self._table is not None:
            self._row = []
            self._cell_header = False
        elif tag in ("td", "th") and self._table is not None:
            self._cell = []
            if tag == "th":
                self._cell_header = True
        elif tag in ("h1", "h2", "h3", "h4"):
            self._flush_block()
            self._prefix = "#" * int(tag[1]) + " "
        elif tag == "li":
            self._flush_block()
            self._prefix = "- "
        elif tag in ("p", "ul", "ol", "div"):
            # ephox-embedded media (usually video)
            iri = a.get("data-ephox-embed-iri")
            if iri:
                self._flush_block()
                ph = self._register_media(iri, title=a.get("title", ""))
                self.blocks.append("[media]({ph})".format(ph=ph))
            elif tag != "div":
                self._flush_block()
        elif tag == "br":
            self._emit(" " if self._cell is not None else "\n")
        elif tag in ("strong", "b"):
            if self._cell is None:
                self._emit("**")
        elif tag == "a" and a.get("href"):
            self._href = a["href"]
            self._link_text = []
            self._in_link = True
        elif tag == "img" and a.get("src"):
            ph = self._register_media(a["src"], alt=a.get("alt", ""),
                                      title=a.get("title", ""), kind="image")
            self._emit("![{alt}]({ph})".format(alt=a.get("alt", ""), ph=ph))
        elif tag == "video":
            self._in_video = True
        elif tag == "source" and self._in_video and a.get("src"):
            ph = self._register_media(a["src"], kind="video")
            self._emit("[video]({ph})".format(ph=ph))
        elif tag == "figcaption":
            self._in_caption = True
            self._caption = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._table is not None and self._cell is not None:
            cell = "".join(self._cell).strip().replace("\n", " ")
            cell = cell.replace("|", "\\|")
            self._row.append(cell)
            self._cell = None
        elif tag == "tr" and self._table is not None and self._row is not None:
            if self._cell_header:
                self._table["header"] = True
            self._table["rows"].append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self._render_table()
            self._table = None
        elif tag in ("h1", "h2", "h3", "h4", "li", "p"):
            self._flush_block()
        elif tag in ("strong", "b"):
            if self._cell is None:
                self._emit("**")
        elif tag == "a" and self._in_link:
            text = "".join(self._link_text).strip()
            self._in_link = False
            if text:
                self._emit("[{t}]({h})".format(t=text, h=self._href))
            self._href = None
        elif tag == "video":
            self._in_video = False
        elif tag == "figcaption":
            self._in_caption = False
            cap = "".join(self._caption).strip()
            if cap:
                self.blocks.append("*{c}*".format(c=cap))

    def handle_data(self, data):
        if data:
            self._emit(data)

    def _render_table(self) -> None:
        rows = [r for r in self._table["rows"] if r]
        if not rows:
            return
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        header = rows[0] if self._table["header"] else [""] * width
        body = rows[1:] if self._table["header"] else rows
        out = ["| " + " | ".join(header) + " |",
               "| " + " | ".join(["---"] * width) + " |"]
        for r in body:
            out.append("| " + " | ".join(r) + " |")
        self.blocks.append("\n".join(out))

    def result(self) -> str:
        self._flush_block()
        return "\n\n".join(b for b in self.blocks if b.strip())


def html_to_markdown(html: str):
    """Return (markdown, media) for an article's description HTML.

    `media` is a list of {url, alt, title, kind, filename}; markdown contains
    `@@MEDIA<i>@@` placeholders the collector rewrites to local paths after
    downloading each item.
    """
    conv = _MarkdownConverter()
    conv.feed(html or "")
    return conv.result(), conv.media


def _parse_list_html(html: str) -> List[Dict[str, str]]:
    """Return a de-duplicated list of article cards found on a LIST page."""
    p = _ListParser()
    p.feed(html)
    seen = set()
    unique: List[Dict[str, str]] = []
    for card in p.cards:
        key = (card["section"], card["id"])
        if key in seen:
            # Keep the richer record (prefer one that has a description).
            if card["desc"]:
                for u in unique:
                    if (u["section"], u["id"]) == key and not u["desc"]:
                        u["desc"] = card["desc"]
            continue
        seen.add(key)
        unique.append(card)
    return unique


def write_inventory(cards: List[Dict[str, str]], out_dir: str) -> Optional[str]:
    """Persist a list-page inventory to data/raw/_inventory/<pid>_<section>.json."""
    if not cards:
        return None
    pid = cards[0]["product_id"]
    section = cards[0]["section"]
    inv_dir = os.path.join(out_dir, "_inventory")
    os.makedirs(inv_dir, exist_ok=True)
    path = os.path.join(inv_dir, "{pid}_{sec}.json".format(pid=pid, sec=section))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cards, f, ensure_ascii=False, indent=2)
    return path


# =========================================================================== #
# API client + collector orchestration
# =========================================================================== #
class RDKMAuthError(Exception):
    """Raised on HTTP 401 — the Bearer token is missing/expired. Refresh it and
    re-run; already-collected articles are skipped, so the run resumes."""


class RDKMClient:
    """Minimal stdlib client for the RDKM JSON API (bearer-auth)."""

    def __init__(self, token: str, lang: str = "en", timeout: int = 60):
        self.token = token
        self.lang = lang
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": "Bearer " + self.token,
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Referer": SITE_BASE + "/",
        }

    def _request(self, url: str, data: Optional[bytes] = None) -> dict:
        req = urllib.request.Request(url, data=data, headers=self._headers(),
                                     method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise RDKMAuthError("HTTP 401 (token expired/invalid)")
            raise

    def search(self, product_id: int, type_: str, skip: int, take: int) -> dict:
        body = json.dumps({
            "skip": skip, "take": take, "query": "",
            "productIds": [product_id], "types": [type_],
            "preferredLanguage": self.lang, "profiledSearch": False,
            "searchContext": "product",
        }).encode("utf-8")
        return self._request(API_BASE + "/search", body)

    def get_article(self, path: str, article_id) -> dict:
        url = "{base}/{path}/{id}?lang={lang}".format(
            base=API_BASE, path=path, id=article_id, lang=self.lang)
        return self._request(url)

    def get_path(self, path: str) -> dict:
        """GET an arbitrary API path (e.g. a document's `url` field)."""
        url = API_BASE + (path if path.startswith("/") else "/" + path)
        return self._request(url)


def _download_bytes(url: str, timeout: int = 180) -> Optional[bytes]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "supportrag/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        print("    [download-fail]", str(e)[:80])
        return None


def collect_documents(client: RDKMClient, product_id: int, out_dir: str,
                      limit: Optional[int] = None, delay: float = 0.3,
                      skip_existing: bool = True) -> Dict:
    """Download a product's document PDFs.

    Documents are files, not HTML: search -> item with `url` -> GET that
    (-> JSON with a blob URL) -> download the blob. Saved to data/raw/docs/,
    with a sidecar .meta.json carrying title/type/source for citation.
    """
    ensure_dirs(out_dir)
    docs_dir = os.path.join(out_dir, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    spec = SECTION_MAP["documents"]

    written = skipped = failed = 0
    skip, page = 0, 50
    while True:
        res = client.search(product_id, spec["type"], skip, page)
        batch = res.get("items", [])
        if not batch:
            break
        total = res.get("count", {}).get("documents", 0)
        for it in batch:
            ext_id = (it.get("externalId") or "").strip()
            key = ext_id[:12] or str(skip + written)
            if skip_existing and glob.glob(os.path.join(docs_dir, "doc-%s-*" % key)):
                skipped += 1
                continue
            item_url = it.get("url")
            if not item_url:
                failed += 1
                continue
            ext = (it.get("extension") or "pdf").lstrip(".")
            title = it.get("title") or ext_id or "document"
            fname = "doc-{key}-{slug}.{ext}".format(
                key=key, slug=slugify(title), ext=ext)
            try:
                meta = client.get_path(item_url)            # -> {"url": blob}
            except RDKMAuthError:
                raise
            except (urllib.error.URLError, OSError) as e:
                print("    [doc-meta-fail]", str(e)[:70]); failed += 1; continue
            blob = (meta or {}).get("url")
            data = _download_bytes(blob) if blob else None
            if not data:
                failed += 1
                continue
            with open(os.path.join(docs_dir, fname), "wb") as f:
                f.write(data)
            # sidecar metadata for provenance / citation
            from .base import write_json
            write_json(os.path.join(docs_dir, fname + ".meta.json"), {
                "title": title, "document_type": it.get("documentType"),
                "external_id": ext_id, "extension": ext,
                "languages": it.get("documentLanguages"),
                "source_url": "{s}/explore/products/{p}/documents/{e}/overview".format(
                    s=SITE_BASE, p=product_id, e=ext_id),
            })
            written += 1
            if written % 10 == 0:
                print("    documents: %d written, %d skipped, %d failed (of ~%d)"
                      % (written, skipped, failed, total))
            time.sleep(delay)
            if limit and written >= limit:
                break
        if (limit and written >= limit) or skip + len(batch) >= total or len(batch) < page:
            break
        skip += len(batch)

    stats = {"product_id": product_id, "section": "documents", "total": total,
             "written": written, "skipped_existing": skipped, "failed": failed}
    write_manifest(out_dir, "rdkm_{p}_documents".format(p=product_id), stats)
    return stats


def enumerate_section(client: RDKMClient, product_id: int, section: str,
                      limit: Optional[int] = None, page: int = 50,
                      delay: float = 0.2) -> List[Dict]:
    """Page through search to list every item id+title in a section."""
    spec = SECTION_MAP[section]
    items: List[Dict] = []
    skip = 0
    while True:
        res = client.search(product_id, spec["type"], skip, page)
        batch = res.get("items", [])
        if not batch:
            break
        for it in batch:
            items.append({"id": it.get("id"), "title": it.get("title", ""),
                          "type": it.get("type")})
            if limit and len(items) >= limit:
                return items
        skip += len(batch)
        total = res.get("count", {}).get(_count_key(section), 0)
        if skip >= total or len(batch) < page:
            break
        time.sleep(delay)
    return items


def _count_key(section: str) -> str:
    # count map uses camelCase plural; our section keys are hyphenated/plural.
    return {"content-groups": "contentGroups"}.get(section, section)


def _download_media(url: str, images_dir: str, timeout: int = 90) -> Optional[str]:
    """Download a blob (image/video) to images_dir; return its filename."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "supportrag/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        print("    [media-fail]", str(e)[:80])
        return None
    ext = os.path.splitext(urlsplit(url).path)[1] or ".bin"
    name = short_hash(url.split("?")[0]) + ext
    os.makedirs(images_dir, exist_ok=True)
    with open(os.path.join(images_dir, name), "wb") as f:
        f.write(data)
    return name


def build_article_markdown(product_id: int, section: str, data: dict,
                           fallback_title: str = "") -> str:
    # Some sections (e.g. content-groups) don't populate data.name; fall back to
    # the title we already have from the search/enumeration step.
    title = data.get("name") or fallback_title or "RDKM article"
    body, media = html_to_markdown(data.get("description") or "")

    # Prepend the gallery (main) image if present.
    gallery = data.get("galleryImage") or {}
    if gallery.get("url"):
        ph = "@@MEDIA{i}@@".format(i=len(media))
        media.append({"url": gallery["url"], "alt": gallery.get("name", ""),
                      "title": gallery.get("name", ""), "kind": "image",
                      "filename": ""})
        body = "![{alt}]({ph})\n\n{body}".format(
            alt=gallery.get("name", ""), ph=ph, body=body)

    overview_url = "{site}/explore/products/{pid}/{sec}/{id}/overview".format(
        site=SITE_BASE, pid=product_id, sec=section, id=data.get("id"))
    header = (
        "<!-- source-url: {url} -->\n"
        "<!-- rdkm: product={pid} section={sec} id={id} -->\n"
        "# {title}\n\n"
    ).format(url=overview_url, pid=product_id, sec=section,
             id=data.get("id"), title=title)
    return header + body, media


def _rewrite_media(markdown: str, media: List[Dict], images_dir: str,
                   download_videos: bool, delay: float) -> str:
    for i, m in enumerate(media):
        placeholder = "@@MEDIA{i}@@".format(i=i)
        if m["kind"] == "video" and not download_videos:
            markdown = markdown.replace(placeholder, m["url"])  # keep link only
            continue
        name = _download_media(m["url"], images_dir)
        time.sleep(delay)
        if name:
            markdown = markdown.replace(placeholder, "../images/" + name)
        else:
            markdown = markdown.replace(placeholder, "(media unavailable)")
    return markdown


def _already_collected(kb_dir: str, section: str, article_id) -> bool:
    pattern = os.path.join(kb_dir, "{sec}-{id}-*.md".format(sec=section, id=article_id))
    return bool(glob.glob(pattern))


def collect_section(client: RDKMClient, product_id: int, section: str,
                    out_dir: str, limit: Optional[int] = None,
                    delay: float = 0.3, download_videos: bool = True,
                    skip_existing: bool = True) -> Dict:
    if section not in SECTION_MAP:
        raise ValueError("unknown section: " + section)
    spec = SECTION_MAP[section]
    if spec["kind"] != "article":
        print("  [skip] section '%s' is kind=%s (not yet supported here)"
              % (section, spec["kind"]))
        return {"section": section, "written": 0, "skipped_kind": spec["kind"]}

    ensure_dirs(out_dir)
    images_dir = os.path.join(out_dir, "images")
    kb_dir = os.path.join(out_dir, "kb")

    items = enumerate_section(client, product_id, section, limit=limit)
    total = len(items)
    print("  %s: enumerated %d item(s)" % (section, total))
    written, skipped, media_total = 0, 0, 0
    for i, it in enumerate(items, 1):
        if skip_existing and _already_collected(kb_dir, section, it["id"]):
            skipped += 1
            continue
        try:
            res = client.get_article(spec["path"], it["id"])
        except (urllib.error.URLError, OSError) as e:
            print("    [fetch-fail] id=%s %s" % (it["id"], str(e)[:80]))
            continue
        data = res.get("data") or res
        markdown, media = build_article_markdown(
            product_id, section, data, fallback_title=it.get("title", ""))
        markdown = _rewrite_media(markdown, media, images_dir,
                                  download_videos, delay)
        slug = slugify(data.get("name") or it.get("title") or str(it["id"]))
        fname = "{sec}-{id}-{slug}.md".format(sec=section, id=it["id"], slug=slug)
        write_text(os.path.join(kb_dir, fname), markdown)
        written += 1
        media_total += len(media)
        if written % 10 == 0 or i == total:
            print("    %s: %d/%d done (%d new, %d skipped, %d media)"
                  % (section, i, total, written, skipped, media_total))
        time.sleep(delay)

    stats = {"product_id": product_id, "section": section, "total": total,
             "written": written, "skipped_existing": skipped, "media": media_total}
    write_manifest(out_dir, "rdkm_{pid}_{sec}".format(pid=product_id, sec=section), stats)
    return stats


def collect(token: str, product_ids: List[int], sections: List[str],
            out_dir: str, limit: Optional[int] = None,
            download_videos: bool = True, lang: str = "en",
            skip_existing: bool = True, delay: float = 0.3) -> List[Dict]:
    client = RDKMClient(token, lang=lang)
    results = []
    for pid in product_ids:
        for section in sections:
            print("product %s / %s ..." % (pid, section))
            try:
                if section == "documents":
                    results.append(collect_documents(
                        client, pid, out_dir, limit=limit, delay=delay,
                        skip_existing=skip_existing))
                else:
                    results.append(collect_section(
                        client, pid, section, out_dir, limit=limit, delay=delay,
                        download_videos=download_videos, skip_existing=skip_existing))
            except RDKMAuthError:
                print("\n*** TOKEN EXPIRED (HTTP 401). Stopping. ***\n"
                      "Grab a fresh Bearer token and re-run the SAME command — "
                      "already-collected articles are skipped, so it resumes "
                      "where it left off.")
                return results
    return results
