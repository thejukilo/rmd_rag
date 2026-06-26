"""Parse a saved, fully-rendered Roche RDKM LIST page into a structured
article inventory.

    python scripts/parse_roche_list.py <saved_list_page.html> [--out data/raw]

Prints the inventory and (with --out) writes data/raw/_inventory/<pid>_<sec>.json.
This is the bootstrap path: you 'Save Page As' (or copy outerHTML) a rendered
list page; we extract every article id + exact title from it.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supportrag.collectors.roche_rdkm import parse_list_html, write_inventory  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("html_file")
    ap.add_argument("--out", default=None, help="write inventory under this data root")
    args = ap.parse_args()

    with open(args.html_file, "r", encoding="utf-8", errors="replace") as f:
        html = f.read()

    cards = parse_list_html(html)
    print("Found {n} article cards.".format(n=len(cards)))
    if cards:
        sections = sorted({c["section"] for c in cards})
        print("Sections:", ", ".join(sections))
        print()
        for c in cards[:15]:
            print("  [{sec}/{id}] {title}".format(sec=c["section"], id=c["id"],
                                                  title=c["title"]))
            if c["desc"]:
                print("      ", c["desc"][:90])
        if len(cards) > 15:
            print("  ... and {n} more".format(n=len(cards) - 15))

    if args.out:
        path = write_inventory(cards, args.out)
        print("\nWrote inventory:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
