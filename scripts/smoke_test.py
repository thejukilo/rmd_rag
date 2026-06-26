"""End-to-end smoke test that runs with ZERO dependencies (dev backend).

Verifies the whole pipeline:
  ingest sample data -> retrieve -> grounded answer with citations -> refusal.

Run:  python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys

# Allow running from the repo root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("SUPPORTRAG_BACKEND", "dev")
os.environ.setdefault("SUPPORTRAG_STORE", "memory")
# Use an isolated index dir so the test never clobbers a real one.
os.environ["SUPPORTRAG_INDEX_PATH"] = os.path.join("data", ".index_test")

from supportrag.config import load_config          # noqa: E402
from supportrag.pipeline import Pipeline, render_answer  # noqa: E402


def main() -> int:
    cfg = load_config()
    pipe = Pipeline(cfg)

    n = pipe.ingest(reset=True)
    assert n > 0, "ingest produced no chunks"
    print("OK  ingested {n} chunks".format(n=n))

    # 1) In-corpus question must retrieve the right case and cite it.
    a = pipe.ask("PCR-204 error right after loading the reagent cartridge")
    print("\n--- ask: PCR-204 ---")
    print(render_answer(a))
    assert a.sources, "expected sources for an in-corpus question"
    titles = " ".join(r.chunk.title.lower() for r in a.sources)
    assert "pcr-204" in titles or "reagent" in titles, \
        "expected a PCR-204 / reagent source, got: " + titles
    assert "[S1]" in a.text, "expected a citation tag in the answer"
    print("OK  retrieved + cited the relevant source")

    # 2) Out-of-corpus question must refuse rather than hallucinate.
    b = pipe.ask("How do I replace the touchscreen on a DishWasher 9000?")
    print("\n--- ask: out-of-scope ---")
    print(render_answer(b))
    assert not b.grounded or not b.sources, \
        "out-of-scope question should not be grounded"
    assert "don't have" in b.text.lower() or "escalate" in b.text.lower(), \
        "expected a refusal / escalation for out-of-scope question"
    print("OK  refused gracefully on out-of-scope question")

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
