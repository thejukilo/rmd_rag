"""Test the Roche RDKM list parser against a synthetic, RDKM-shaped fixture.
Zero deps.  Run:  python scripts/test_roche.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supportrag.collectors.roche_rdkm import (  # noqa: E402
    html_to_markdown,
    parse_list_html,
)

FIX = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures",
                   "roche_list.html")

# A synthetic article description with the tags RDKM actually uses: a table
# with header + links inside cells, a body image, an ephox-embedded video, a
# <video> source, a heading and a list.
SYN_ARTICLE = """<p><strong>Location</strong></p>
<p>Some intro text.</p>
<h2>Parts</h2>
<img class="media-library-image" title="overview" src="https://blob/x.png?sig=abc" alt="overview img">
<table border="1"><tbody>
<tr><th>#</th><th>Description / part</th><th>Procedure</th></tr>
<tr><td>1</td><td>Waste drawer</td><td><a href="https://rdkm.roche.com/procedures/241032">Adjusting</a></td></tr>
<tr><td>2</td><td>LOCK ASSY (<a href="https://rdkm.roche.com/parts/253655">06460216001</a>)</td><td></td></tr>
</tbody></table>
<div data-ephox-embed-iri="https://blob/clip.mp4?sig=zzz" title="demo clip"></div>
<video><source src="https://blob/v2.mp4?sig=q"></video>
<ul><li>first point</li><li>second point</li></ul>"""


def check_converter():
    md, media = html_to_markdown(SYN_ARTICLE)
    print("\n--- converter media:", [(m["kind"], m["url"].split("?")[0]) for m in media])

    # media: one image + two videos, in encounter order.
    assert len(media) == 3, media
    assert media[0]["kind"] == "image" and media[0]["url"].startswith("https://blob/x.png")
    assert sum(m["kind"] == "video" for m in media) == 2

    # markdown table with header + separator.
    assert "| # | Description / part | Procedure |" in md
    assert "| --- | --- | --- |" in md
    # links preserved inside table cells (procedure + part cross-references).
    assert "[Adjusting](https://rdkm.roche.com/procedures/241032)" in md
    assert "[06460216001](https://rdkm.roche.com/parts/253655)" in md
    # heading, list, and body image placeholder.
    assert "## Parts" in md
    assert "- first point" in md and "- second point" in md
    assert "![overview img](@@MEDIA0@@)" in md
    # video placeholders present.
    assert "@@MEDIA1@@" in md and "@@MEDIA2@@" in md
    print("OK  html_to_markdown: tables, cell links, media, lists, headings")


def main() -> int:
    html = open(FIX, encoding="utf-8").read()
    cards = parse_list_html(html)

    by_id = {c["id"]: c for c in cards}
    print("parsed cards:", [(c["section"], c["id"], c["title"]) for c in cards])

    # Exactly the three real articles; nav/overview/landing links excluded.
    assert len(cards) == 3, "expected 3 article cards, got %d" % len(cards)
    assert "283788" in by_id and "283589" in by_id and "99001" in by_id
    assert all(c["id"] not in ("11064",) for c in cards), "product link leaked"
    assert {c["section"] for c in cards} == {"components", "error-codes"}

    # Title is cleaned (no stray whitespace/newlines).
    assert by_id["283788"]["title"] == "Processing module, Wash/waste drawer"
    # Description captured for the first card.
    assert "Description" in by_id["283788"]["desc"]
    # product_id + canonical url.
    assert by_id["283788"]["product_id"] == "11064"
    assert by_id["283788"]["url"].endswith("/components/283788")
    # The /overview view suffix is normalized away in the canonical url, so a
    # card link and an article-page link resolve to the same URL.
    assert "/overview" not in by_id["99001"]["url"]
    assert by_id["99001"]["url"].endswith("/error-codes/99001")

    check_converter()

    print("\nALL ROCHE PARSER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
