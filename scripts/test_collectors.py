"""Test the file-based collectors (Salesforce CSV, Google Takeout) end to end,
then confirm the ingest pipeline can read what they produced. Zero deps.

Run:  python scripts/test_collectors.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supportrag.collectors import google_takeout, salesforce_csv  # noqa: E402
from supportrag.ingest.loaders import load_cases, load_chat        # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures")


def main() -> int:
    out = tempfile.mkdtemp(prefix="supportrag_collect_")
    try:
        # --- Salesforce report CSV -> cases --------------------------------
        stats = salesforce_csv.run(
            os.path.join(FIX, "salesforce_report.csv"),
            out_dir=out,
            instance_url="https://example.my.salesforce.com",
        )
        print("salesforce:", stats)
        assert stats["cases"] == 2, "expected 2 cases, got %s" % stats["cases"]
        assert stats["skipped"] >= 1, "expected the Grand Totals row to be skipped"

        case_files = sorted(os.listdir(os.path.join(out, "cases")))
        first = json.load(open(os.path.join(out, "cases", case_files[0]), encoding="utf-8"))
        assert first["error_codes"] in ("PCR-204", "FLU-118"), first
        assert first["title"], "case must have a title"
        assert "salesforce.com" in first.get("uri", ""), "expected a built case URL"

        # The loader must read them back as Documents.
        docs = load_cases(os.path.join(out, "cases"))
        assert len(docs) == 2, "loader should read 2 cases"
        joined = " ".join(d.text for d in docs)
        assert "PCR-204" in joined and "FLU-118" in joined
        print("OK  salesforce CSV -> 2 cases, ingestible")

        # --- Google Takeout -> chat threads --------------------------------
        tstats = google_takeout.run(os.path.join(FIX, "takeout"), out_dir=out)
        print("takeout:", tstats)
        assert tstats["threads"] == 1, tstats
        assert tstats["messages"] == 3, "3 text messages (1 attachment skipped)"
        assert tstats["skipped_no_text"] == 1, "the photo-only message"

        cdocs = load_chat(os.path.join(out, "chat"))
        assert len(cdocs) == 1
        assert "Field Engineering Q&A" == cdocs[0].source.title
        assert "two clicks" in cdocs[0].text.lower()
        print("OK  takeout -> 1 thread (3 msgs), ingestible")

        print("\nALL COLLECTOR CHECKS PASSED")
        return 0
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
