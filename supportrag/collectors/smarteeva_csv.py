"""Parse a Smarteeva/Salesforce *case* report (CSV) into per-case JSON.

The report is exported at the **chatter-message grain**: one case (Support
Ticket No) spans many rows, one per Chatter post/comment, with the case fields
repeating. This collector groups by ticket and rebuilds each case with its full
chatter thread.

Columns (configurable): Support Ticket No, Line (instrument), Problem
Description, Feed Post ID, Comment Body, Body, Customer Country, Case Summary.

NOT in the report: attachments (problem reports) and the Salesforce record id /
case URL. Those need a separate step — see README "Salesforce cases".
"""
from __future__ import annotations

import collections
import csv
import os
import re
from typing import Dict, List, Optional

from .base import ensure_dirs, write_case, write_manifest

DEFAULT_COLS = {
    "id": "Support Ticket No",
    "record_id": "Support Ticket ID",   # Salesforce Inquiry__c record id
    "instrument": "Line",
    "problem": "Problem Description",
    "resolution": "Case Summary",
    "country": "Customer Country",
    "feed_post_id": "Feed Post ID",
    "body": "Body",
    "comment_body": "Comment Body",
}

# Base URL for building a clickable case link from the record id.
CASE_URL_BASE = "https://rdxsmarteeva.my.salesforce.com/"

_TAG = re.compile(r"<[^>]+>")
_ENTITIES = {"&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">",
             "&quot;": '"', "&#39;": "'"}


def _clean(s: str) -> str:
    s = _TAG.sub(" ", s or "")
    for k, v in _ENTITIES.items():
        s = s.replace(k, v)
    return " ".join(s.split())


def _read_rows(path: str) -> List[List[str]]:
    # Try strict UTF-8 first; fall back to cp1252 (typical Salesforce Windows
    # export) with errors="replace" so smart-quotes/accents survive and only
    # the rare undefined byte becomes "?".
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.reader(f))
    except UnicodeDecodeError:
        with open(path, encoding="cp1252", errors="replace", newline="") as f:
            return list(csv.reader(f))


def _find_header(rows: List[List[str]], id_col: str) -> int:
    for i, row in enumerate(rows[:10]):
        if any(c.strip() == id_col for c in row):
            return i
    return 0


def run(csv_path: str, out_dir: str,
        cols: Optional[Dict[str, str]] = None) -> Dict[str, int]:
    colmap = dict(DEFAULT_COLS)
    if cols:
        colmap.update(cols)

    rows = _read_rows(csv_path)
    if not rows:
        return {"rows": 0, "cases": 0}
    h = _find_header(rows, colmap["id"])
    idx = {name.strip(): i for i, name in enumerate(rows[h])}

    def cell(row: List[str], key: str) -> str:
        i = idx.get(colmap.get(key, ""))
        return row[i].strip() if (i is not None and i < len(row)) else ""

    data = [r for r in rows[h + 1:] if any(c.strip() for c in r)]

    cases: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
    for r in data:
        tid = cell(r, "id")
        if not tid:
            continue
        c = cases.get(tid)
        if c is None:
            c = {"id": tid, "record_id": cell(r, "record_id"),
                 "instrument": cell(r, "instrument"),
                 "country": cell(r, "country"), "problem": cell(r, "problem"),
                 "resolution": cell(r, "resolution"),
                 "chatter": [], "_seen": set()}
            cases[tid] = c
        # case-level fields can be blank on some rows; backfill if missing
        for fld in ("record_id", "instrument", "country", "problem", "resolution"):
            if not c[fld]:
                c[fld] = cell(r, fld)
        for fld in ("body", "comment_body"):
            msg = _clean(cell(r, fld))
            if msg and msg not in c["_seen"]:
                c["_seen"].add(msg)
                c["chatter"].append(msg)

    ensure_dirs(out_dir)
    written = 0
    for tid, c in cases.items():
        c.pop("_seen", None)
        title = (c["resolution"] or c["problem"] or tid)[:120].strip()
        rec_id = c.get("record_id", "")
        write_case(out_dir, {
            "id": tid, "title": title or tid,
            "record_id": rec_id,
            "instrument": c["instrument"], "product": c["instrument"],
            "country": c["country"],
            "problem": c["problem"], "resolution": c["resolution"],
            "chatter": c["chatter"],
            "uri": (CASE_URL_BASE + rec_id) if rec_id else "",
        })
        written += 1

    stats = {"source": os.path.abspath(csv_path), "rows": len(data),
             "cases": written}
    write_manifest(out_dir, "smarteeva_cases", stats)
    return stats
