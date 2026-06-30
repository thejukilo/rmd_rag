"""Collector CLI -- pull raw sources into data/raw/ (the ingestion contract).

    # Crawl an HTML knowledge base (articles + images)
    python -m supportrag.collectors.cli kb https://kb.example.com/help \\
        --allow "/article|/knowledge" --max-pages 500 --out data/raw

    # Parse a Salesforce report export (CSV)
    python -m supportrag.collectors.cli cases path/to/report.csv \\
        --instance-url https://example.my.salesforce.com --out data/raw

    # Parse a Google Takeout 'Google Chat' export
    python -m supportrag.collectors.cli chat path/to/Takeout --out data/raw
"""
from __future__ import annotations

import argparse
import sys

import os

from . import google_takeout, kb_crawler, roche_rdkm, salesforce_csv, smarteeva_csv


def _parse_headers(values):
    headers = {}
    for item in values or []:
        if ":" in item:
            k, v = item.split(":", 1)
            headers[k.strip()] = v.strip()
    return headers


def _cmd_kb(args):
    stats = kb_crawler.run(
        seeds=args.seeds,
        out_dir=args.out,
        allow=args.allow,
        deny=args.deny,
        max_pages=args.max_pages,
        delay=args.delay,
        headers=_parse_headers(args.header),
        download_images=not args.no_images,
    )
    print("KB crawl:", stats)


def _cmd_cases(args):
    # Auto-detect the report shape: a Smarteeva chatter-grain report (grouped by
    # Support Ticket No) vs. a flat one-row-per-case Salesforce report.
    header = ""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(args.csv, encoding=enc) as f:
                header = "\n".join(f.readline() for _ in range(10))
            break
        except UnicodeDecodeError:
            continue
    if "Support Ticket No" in header or "Feed Post ID" in header:
        stats = smarteeva_csv.run(csv_path=args.csv, out_dir=args.out)
        print("Cases (smarteeva):", stats)
    else:
        stats = salesforce_csv.run(csv_path=args.csv, out_dir=args.out,
                                   instance_url=args.instance_url)
        print("Cases (salesforce):", stats)


def _cmd_chat(args):
    stats = google_takeout.run(takeout_root=args.takeout, out_dir=args.out)
    print("Chat:", stats)


def _cmd_rdkm(args):
    token = args.token or os.environ.get("RDKM_TOKEN")
    if not token:
        raise SystemExit("No token. Pass --token or set RDKM_TOKEN "
                         "(copy a fresh Bearer token from the browser's Network tab).")
    results = roche_rdkm.collect(
        token=token,
        product_ids=args.product,
        sections=args.section,
        out_dir=args.out,
        limit=args.limit,
        download_videos=not args.no_videos,
        lang=args.lang,
        skip_existing=not args.refresh,
        delay=args.delay,
        workers=args.workers,
        skip_media=args.skip_media,
    )
    print("RDKM:", results)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="supportrag.collectors", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw", help="output root (default data/raw)")
    sub = p.add_subparsers(dest="command", required=True)

    k = sub.add_parser("kb", help="Crawl an HTML knowledge base")
    k.add_argument("seeds", nargs="+", help="one or more seed URLs")
    k.add_argument("--allow", default=None, help="regex; only crawl/keep matching URLs")
    k.add_argument("--deny", default=None, help="regex; never crawl matching URLs")
    k.add_argument("--max-pages", type=int, default=300)
    k.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    k.add_argument("--header", action="append", help="extra header 'Name: value' (repeatable; e.g. Cookie)")
    k.add_argument("--no-images", action="store_true", help="skip image downloads")
    k.set_defaults(func=_cmd_kb)

    c = sub.add_parser("cases", help="Parse a Salesforce report CSV")
    c.add_argument("csv", help="path to the exported report CSV")
    c.add_argument("--instance-url", default=None,
                   help="e.g. https://yourorg.my.salesforce.com (for case links)")
    c.set_defaults(func=_cmd_cases)

    ch = sub.add_parser("chat", help="Parse a Google Takeout Chat export")
    ch.add_argument("takeout", help="path to the Takeout folder (or 'Google Chat' dir)")
    ch.set_defaults(func=_cmd_chat)

    rd = sub.add_parser("rdkm", help="Pull Roche RDKM articles via the JSON API")
    rd.add_argument("--product", type=int, action="append", required=True,
                    help="product id (repeatable), e.g. --product 11064")
    rd.add_argument("--section", action="append", required=True,
                    help="section (repeatable): components, backgrounds, procedures, "
                         "content-groups, parts, documents, troubleshooting, error-codes")
    rd.add_argument("--limit", type=int, default=None,
                    help="max articles per section (omit for all)")
    rd.add_argument("--lang", default="en")
    rd.add_argument("--no-videos", action="store_true",
                    help="don't download videos (keep their URL only)")
    rd.add_argument("--refresh", action="store_true",
                    help="re-fetch articles even if already collected (default: skip existing)")
    rd.add_argument("--delay", type=float, default=0.3,
                    help="seconds between requests (default 0.3)")
    rd.add_argument("--workers", type=int, default=1,
                    help="concurrent fetch workers (default 1; e.g. 6 for the "
                         "96k error-codes grind)")
    rd.add_argument("--skip-media", action="store_true",
                    help="don't download article images/blobs (text-only; for "
                         "the error-codes grind)")
    rd.add_argument("--token", default=None,
                    help="Bearer token (else read RDKM_TOKEN env var)")
    rd.set_defaults(func=_cmd_rdkm)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
