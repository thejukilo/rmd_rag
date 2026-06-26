"""A polite, dependency-free crawler for an HTML knowledge base.

Your KB is a custom site with no API, so we crawl it. This uses only the
standard library (urllib + html.parser), respects robots.txt, rate-limits
itself, stays on one domain, extracts the readable article text + headings,
downloads referenced images, and writes one markdown file per article into the
ingestion contract -- preserving the original URL so answers can link back.

For a login-protected KB, pass an auth header (e.g. a session cookie) via
`headers={"Cookie": "..."}`.

Usage (see collectors/cli.py):
    python -m supportrag.collectors.cli kb https://kb.example.com/articles \\
        --allow "/article|/knowledge" --max-pages 500
"""
from __future__ import annotations

import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

from .base import (
    ensure_dirs,
    short_hash,
    slugify,
    write_kb_article,
    write_manifest,
    write_text,
)

USER_AGENT = "supportrag-kb-crawler/0.1 (+local; respects robots.txt)"

# Tags whose text content is navigation/boilerplate, not article body.
_SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer",
              "aside", "form", "svg", "button"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCK_TAGS = {"p", "div", "section", "article", "br", "tr", "table",
               "blockquote", "pre", "ul", "ol"}

_IMG_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg",
            "image/gif": ".gif", "image/webp": ".webp", "image/svg+xml": ".svg"}


class _Extractor(HTMLParser):
    """Pulls title, readable text (light markdown), links, and image URLs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._out: List[str] = []
        self.links: List[str] = []
        self.images: List[Tuple[str, str]] = []  # (src, alt)
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        elif tag == "a" and a.get("href"):
            self.links.append(a["href"])
        elif tag == "img" and a.get("src"):
            src = a["src"]
            alt = a.get("alt", "")
            self.images.append((src, alt))
            self._out.append("\n![{alt}]({src})\n".format(alt=alt, src=src))
        elif tag in _HEADINGS:
            self._out.append("\n\n" + "#" * _HEADINGS[tag] + " ")
        elif tag == "li":
            self._out.append("\n- ")
        elif tag in _BLOCK_TAGS:
            self._out.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _HEADINGS:
            self._out.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip_depth == 0 and data.strip():
            self._out.append(data)

    def text(self) -> str:
        raw = "".join(self._out)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n[ \t]+", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


class KBCrawler:
    def __init__(self, out_dir: str, headers: Optional[Dict[str, str]] = None,
                 allow: Optional[str] = None, deny: Optional[str] = None,
                 max_pages: int = 300, delay: float = 0.5,
                 download_images: bool = True):
        self.out_dir = out_dir
        self.headers = {"User-Agent": USER_AGENT}
        if headers:
            self.headers.update(headers)
        self.allow = re.compile(allow) if allow else None
        self.deny = re.compile(deny) if deny else None
        self.max_pages = max_pages
        self.delay = delay
        self.download_images = download_images
        self._robots: Dict[str, urllib.robotparser.RobotFileParser] = {}
        self._img_cache: Dict[str, str] = {}  # url -> local relpath
        self.pages_written = 0
        self.images_written = 0

    # ----------------------------- fetching -------------------------------- #
    def _request(self, url: str, timeout: int = 20):
        req = urllib.request.Request(url, headers=self.headers)
        return urllib.request.urlopen(req, timeout=timeout)

    def _allowed_by_robots(self, url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        root = parts.scheme + "://" + parts.netloc
        rp = self._robots.get(root)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(root + "/robots.txt")
            try:
                rp.read()
            except Exception:
                # No robots.txt reachable -> default allow.
                rp.allow_all = True
            self._robots[root] = rp
        try:
            return rp.can_fetch(USER_AGENT, url)
        except Exception:
            return True

    def _fetch_html(self, url: str) -> Optional[str]:
        try:
            resp = self._request(url)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError):
            return None
        ctype = resp.headers.get("Content-Type", "")
        if "html" not in ctype.lower():
            return None
        charset = "utf-8"
        m = re.search(r"charset=([\w-]+)", ctype)
        if m:
            charset = m.group(1)
        return resp.read().decode(charset, errors="replace")

    def _download_image(self, url: str) -> Optional[str]:
        if url in self._img_cache:
            return self._img_cache[url]
        try:
            resp = self._request(url)
            ctype = resp.headers.get("Content-Type", "").split(";")[0].strip()
            ext = _IMG_EXT.get(ctype) or os.path.splitext(
                urllib.parse.urlsplit(url).path)[1] or ".img"
            data = resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, OSError):
            return None
        name = short_hash(url) + ext
        path = os.path.join(self.out_dir, "images", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        rel = "../images/" + name
        self._img_cache[url] = rel
        self.images_written += 1
        return rel

    # ----------------------------- crawling -------------------------------- #
    def _same_domain(self, url: str, root_netloc: str) -> bool:
        return urllib.parse.urlsplit(url).netloc == root_netloc

    def _wanted(self, url: str) -> bool:
        if self.deny and self.deny.search(url):
            return False
        if self.allow and not self.allow.search(url):
            return False
        return True

    @staticmethod
    def _normalize(url: str) -> str:
        parts = urllib.parse.urlsplit(url)
        return urllib.parse.urlunsplit(
            (parts.scheme, parts.netloc, parts.path.rstrip("/") or "/",
             parts.query, "")  # drop fragment
        )

    def crawl(self, seeds: List[str]) -> Dict[str, int]:
        ensure_dirs(self.out_dir)
        root_netloc = urllib.parse.urlsplit(seeds[0]).netloc
        queue: List[str] = [self._normalize(s) for s in seeds]
        seen = set(queue)

        while queue and self.pages_written < self.max_pages:
            url = queue.pop(0)
            if not self._same_domain(url, root_netloc):
                continue
            if not self._allowed_by_robots(url):
                print("  [robots] skip", url)
                continue

            html = self._fetch_html(url)
            time.sleep(self.delay)  # politeness between requests
            if not html:
                continue

            ex = _Extractor()
            try:
                ex.feed(html)
            except Exception:
                continue

            # Enqueue same-domain links.
            for href in ex.links:
                nxt = self._normalize(urllib.parse.urljoin(url, href))
                if (nxt not in seen and self._same_domain(nxt, root_netloc)
                        and self._wanted(nxt)):
                    seen.add(nxt)
                    queue.append(nxt)

            # Only write pages that match the article filter (if any).
            if not self._wanted(url):
                continue
            self._write_article(url, ex)

        stats = {"seeds": seeds, "pages": self.pages_written,
                 "images": self.images_written}
        write_manifest(self.out_dir, "kb_crawler", stats)
        return stats

    def _write_article(self, url: str, ex: _Extractor) -> None:
        body = ex.text()
        if len(body) < 80:  # skip near-empty pages (index/landing)
            return
        title = (ex.title or url).strip()

        # Rewrite each image reference to its downloaded local path.
        for src, _alt in ex.images:
            abs_src = urllib.parse.urljoin(url, src)
            if not self._same_domain(abs_src, urllib.parse.urlsplit(url).netloc):
                continue
            if not self.download_images:
                continue
            local = self._download_image(abs_src)
            if local:
                body = body.replace("(" + src + ")", "(" + local + ")")

        slug = slugify(title) + "-" + short_hash(url, 6)
        # Provenance comment is read back by the KB loader as the citation URL.
        md = "<!-- source-url: {url} -->\n# {title}\n\n{body}\n".format(
            url=url, title=title, body=body)
        write_kb_article(self.out_dir, slug, md)
        self.pages_written += 1


def run(seeds: List[str], out_dir: str, **kwargs) -> Dict[str, int]:
    crawler = KBCrawler(out_dir, **kwargs)
    return crawler.crawl(seeds)
