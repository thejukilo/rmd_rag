"""Turn a Salesforce *report export* (CSV) into normalized case JSON.

You are not a Salesforce admin, so we can't hit the API. The realistic path:
build a report with the columns you want, export it as CSV (Export ->
"Details Only" / unformatted is cleanest), and run this against the file.

Limitation: report exports are tabular text only -- **no attachments**. Case
screenshots/diagrams are not available this way. Capture those separately if
needed (see README "Roadmap").

Robust to the usual Salesforce CSV quirks:
  * UTF-8 BOM
  * preamble rows above the header (report title, filters)
  * trailing summary rows ("Grand Totals", blank rows)
  * differing column names across orgs (configurable mapping)
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional

from .base import ensure_dirs, write_case, write_manifest

# Normalized (lower/stripped) header  ->  case field.
# Unmapped columns are preserved under case["meta"].
DEFAULT_MAP = {
    "case number": "id",
    "case id": "id",
    "id": "id",
    "subject": "title",
    "description": "problem",
    "problem": "problem",
    "symptoms": "symptoms",
    "resolution": "resolution",
    "solution": "resolution",
    "root cause": "root_cause",
    "error code": "error_codes",
    "error codes": "error_codes",
    "product": "product",
    "asset product name": "product",
    "asset name": "instrument",
    "instrument": "instrument",
    "serial number": "instrument",
    "priority": "severity",
}

# Header is detected by intersecting normalized cells with these tokens.
_HEADER_HINTS = set(DEFAULT_MAP.keys()) | {"status", "account name", "contact name",
                                          "date/time opened", "owner"}


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _read_rows(path: str) -> List[List[str]]:
    # utf-8-sig strips a BOM if present.
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def _find_header(rows: List[List[str]]) -> int:
    for i, row in enumerate(rows):
        norm_cells = {_norm(c) for c in row}
        if len(norm_cells & _HEADER_HINTS) >= 2:
            return i
    return 0  # assume first row is the header if nothing matched


def _looks_like_summary(record: Dict[str, str]) -> bool:
    non_empty = [v.strip() for v in record.values() if v and v.strip()]
    # Report title rows, group subtotals, and footers (e.g. "Confidential
    # Information") populate a single cell. Real case rows fill several.
    if len(non_empty) < 2:
        return True
    first = non_empty[0].lower()
    return first.startswith(("grand total", "subtotal", "total"))


def map_record(record: Dict[str, str], mapping: Dict[str, str],
               instance_url: Optional[str]) -> Optional[Dict]:
    if _looks_like_summary(record):
        return None
    case: Dict[str, object] = {"meta": {}}
    record_id = None
    for header, value in record.items():
        value = (value or "").strip()
        field = mapping.get(_norm(header))
        if field == "id":
            # Prefer a Case Number for the human id; keep the 18-char Id for URL.
            if not case.get("id"):
                case["id"] = value
            if len(value) in (15, 18) and value.isalnum():
                record_id = value
        elif field:
            case[field] = value
        elif value:
            case["meta"][header.strip()] = value  # type: ignore[index]

    if not case.get("id") and not case.get("title"):
        return None
    if not case.get("title"):
        case["title"] = str(case.get("id") or "Support case")
    if instance_url and record_id:
        case["uri"] = instance_url.rstrip("/") + "/" + record_id
    return case


def run(csv_path: str, out_dir: str, instance_url: Optional[str] = None,
        extra_map: Optional[Dict[str, str]] = None) -> Dict[str, int]:
    ensure_dirs(out_dir)
    mapping = dict(DEFAULT_MAP)
    if extra_map:
        mapping.update({_norm(k): v for k, v in extra_map.items()})

    rows = _read_rows(csv_path)
    if not rows:
        return {"rows": 0, "cases": 0, "skipped": 0}

    h = _find_header(rows)
    header = rows[h]
    written, skipped = 0, 0
    for raw in rows[h + 1:]:
        if not any(c.strip() for c in raw):
            continue
        # Pad/truncate to header width.
        cells = (raw + [""] * len(header))[: len(header)]
        record = dict(zip(header, cells))
        case = map_record(record, mapping, instance_url)
        if case is None:
            skipped += 1
            continue
        write_case(out_dir, case)
        written += 1

    stats = {"source": os.path.abspath(csv_path), "header_row": h,
             "rows": len(rows) - h - 1, "cases": written, "skipped": skipped}
    write_manifest(out_dir, "salesforce_csv", stats)
    return stats
