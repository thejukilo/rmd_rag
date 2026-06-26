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

import json
import os
import re
from html.parser import HTMLParser
from typing import Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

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


def parse_list_html(html: str) -> List[Dict[str, str]]:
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
