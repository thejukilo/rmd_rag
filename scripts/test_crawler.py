"""Test the KB crawler against a local fixture site served over HTTP.

Spins up python -m http.server on the fixture, crawls it, and verifies:
  * only article pages are written (landing/nav filtered)
  * boilerplate (header/nav/footer/script) is stripped
  * images are downloaded and references rewritten to local paths
  * the original URL is preserved and read back by the KB loader

Zero third-party deps.  Run:  python scripts/test_crawler.py
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supportrag.collectors import kb_crawler          # noqa: E402
from supportrag.ingest.loaders import load_kb          # noqa: E402

SITE = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "site")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_ready(url: str, attempts: int = 50) -> bool:
    for _ in range(attempts):
        try:
            urllib.request.urlopen(url, timeout=1).read()
            return True
        except OSError:
            time.sleep(0.1)
    return False


def main() -> int:
    port = _free_port()
    base = "http://127.0.0.1:{p}".format(p=port)
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port),
         "--directory", os.path.abspath(SITE)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out = tempfile.mkdtemp(prefix="supportrag_kb_")
    try:
        assert _wait_ready(base + "/index.html"), "fixture server did not start"

        stats = kb_crawler.run(
            seeds=[base + "/index.html"],
            out_dir=out,
            allow=r"/article-",   # only keep article pages
            delay=0.0,
            max_pages=50,
        )
        print("crawl:", stats)
        assert stats["pages"] == 2, "expected 2 article pages, got %s" % stats["pages"]
        assert stats["images"] >= 1, "expected at least 1 image downloaded"

        kb_dir = os.path.join(out, "kb")
        files = sorted(os.listdir(kb_dir))
        assert len(files) == 2, files
        pcr = next(f for f in files if "pcr" in f.lower())
        md = open(os.path.join(kb_dir, pcr), encoding="utf-8").read()

        # Content kept...
        assert "PCR-204" in md and "clicks twice" in md, "article body missing"
        # ...boilerplate stripped...
        for junk in ("GeneSeq Support Portal", "Copyright 2026", "var tracking",
                     "Home > Errors"):
            assert junk not in md, "boilerplate leaked: " + junk
        # ...image rewritten to a local path...
        assert "../images/" in md, "image reference not rewritten"
        assert "(images/diagram.png)" not in md, "original image src not rewritten"
        # ...and provenance URL preserved.
        assert "<!-- source-url: " + base in md, "source URL not embedded"
        print("OK  crawl content, boilerplate strip, image rewrite, provenance")

        # The KB loader must use the web URL (not the file path) as the citation.
        docs = load_kb(kb_dir)
        assert len(docs) == 2
        assert all(d.source.uri.startswith("http://127.0.0.1") for d in docs), \
            "KB loader should expose the original URL as the source uri"
        assert all(d.source.images for d in docs if "pcr" in d.source.id.lower())
        print("OK  KB loader uses web URL for citations")

        print("\nALL CRAWLER CHECKS PASSED")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
