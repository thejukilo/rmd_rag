"""Build a product-membership index for the unified RDKM `kb/`.

The cobas family (6800 / 6800 v2 / 8800 / 8800 v2 / 5800) shares most KB
articles, so `kb/` stores each shared article ONCE (keyed by global article id)
— great for retrieval, but the file only records the *first* product that
fetched it. For "show me X for the 8800" style filtering we need to know *every*
instrument an article belongs to.

Each product's catalog membership is exactly what `/search` enumeration returns,
already cached per product+section as `_manifests/enum-<pid>-<section>.jsonl`.
This tool folds those (querying the API for any not yet cached) into one map:

    _manifests/article_products.json
        { "<section>-<id>": [<product_id>, ...], ... }   # sorted, deduped

The ingest step then tags each kb article with all its product ids, so answers
can be scoped/cited per instrument. Run after collection; re-run any time to
refresh (idempotent). Error-codes are excluded (deferred + huge).

    RDKM_TOKEN='...' python -m supportrag.collectors.article_membership --out data/raw
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

from .base import write_json
from .roche_rdkm import RDKMClient, enumerate_section

# cobas family — name is just for the human-readable summary.
PRODUCTS = [
    (11064, "cobas 6800"),
    (398332, "cobas 6800 v2"),
    (212573, "cobas 8800"),
    (398333, "cobas 8800 v2"),
    (335713, "cobas 5800"),
]
SECTIONS = ["components", "procedures", "backgrounds", "parts",
            "troubleshooting", "documents"]


def build(out_dir: str, token: str, products=None, sections=None) -> Dict:
    products = products or PRODUCTS
    sections = sections or SECTIONS
    client = RDKMClient(token)
    manifest_dir = os.path.join(out_dir, "_manifests")
    os.makedirs(manifest_dir, exist_ok=True)

    membership: Dict[str, set] = defaultdict(set)
    per_product: Dict[str, Dict[str, int]] = {}
    for pid, name in products:
        per_product[str(pid)] = {}
        for section in sections:
            cache_path = os.path.join(manifest_dir,
                                      "enum-%s-%s.jsonl" % (pid, section))
            try:
                items = enumerate_section(client, pid, section,
                                          cache_path=cache_path)
            except Exception as e:  # noqa: BLE001 - keep going across sections
                print("  [enum-fail] %s/%s %s" % (pid, section, str(e)[:70]))
                per_product[str(pid)][section] = -1
                continue
            for it in items:
                if it.get("id") is not None:
                    membership["%s-%s" % (section, it["id"])].add(pid)
            per_product[str(pid)][section] = len(items)
            print("  %-13s / %-15s %d articles" % (name, section, len(items)))

    index = {key: sorted(pids) for key, pids in membership.items()}
    write_json(os.path.join(manifest_dir, "article_products.json"), index)

    # Coverage summary: how many articles per product, and how many are shared.
    shared = sum(1 for v in index.values() if len(v) > 1)
    summary = {
        "articles_indexed": len(index),
        "shared_across_2plus_products": shared,
        "unique_to_one_product": len(index) - shared,
        "per_product_section_counts": per_product,
    }
    write_json(os.path.join(manifest_dir, "article_products_summary.json"), summary)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build RDKM product-membership index")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--token", default=None, help="else RDKM_TOKEN env")
    args = ap.parse_args(argv)
    token = args.token or os.environ.get("RDKM_TOKEN")
    if not token:
        raise SystemExit("Need --token or RDKM_TOKEN")
    s = build(args.out, token)
    print("\n=== membership: %d articles indexed (%d shared across 2+ models, "
          "%d single-model) -> _manifests/article_products.json ===" % (
              s["articles_indexed"], s["shared_across_2plus_products"],
              s["unique_to_one_product"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
