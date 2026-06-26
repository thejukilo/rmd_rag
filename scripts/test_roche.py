"""Test the Roche RDKM list parser against a synthetic, RDKM-shaped fixture.
Zero deps.  Run:  python scripts/test_roche.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supportrag.collectors.roche_rdkm import parse_list_html  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures",
                   "roche_list.html")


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

    print("\nALL ROCHE PARSER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
