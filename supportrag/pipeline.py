"""End-to-end RAG pipeline: ingest -> retrieve -> grounded answer.

Covers all three user stories:
  * ask()        : text question (incl. pasted problem reports)  [stories 1 & 3]
  * ask_image()  : image + optional question                     [story 2]
"""
from __future__ import annotations

import base64
import os
from typing import List, Optional

from .backends import make_chat, make_embeddings
from .config import Config
import json
import time

from .ingest.chunk import chunk_documents
from .ingest.loaders import count_sources, iter_documents
from .ingest.membership import detect_instrument, passes_instrument
from .models import Answer, Retrieved
from .prompts import (
    SYSTEM_PROMPT,
    build_log_analysis_prompt,
    build_user_prompt,
    build_vision_user_prompt,
)
from .store import make_store


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.embeddings = make_embeddings(cfg)
        self.chat = make_chat(cfg)
        self.store = make_store(cfg)

    # --------------------------- ingestion --------------------------------- #
    def ingest(self, reset: bool = True, sources=None, limit: int = 0) -> int:
        """Stream the selected sources -> chunk -> embed in batches -> upsert.

        Memory stays flat (one ZIP / file in flight at a time), so the full
        ~350k-chunk corpus ingests without materializing. ``sources`` selects
        which loaders run (default excludes the 96k error-codes); ``limit`` caps
        each source for smoke runs. Idempotent on Qdrant (deterministic ids), so
        a torn-down run resumes by re-running the same command with reset=False."""
        # Reset in place. Re-creating the store here would open a second client
        # on the same on-disk Qdrant folder (single-access) and deadlock.
        ledger_path = os.path.join(self.cfg.index_path, "_ingested.txt")
        if reset:
            if hasattr(self.store, "reset"):
                self.store.reset()
            if os.path.exists(ledger_path):
                os.remove(ledger_path)

        # Per-document ledger so a torn-down run resumes with --append WITHOUT
        # re-embedding finished docs (embedding is the slow part; re-parsing is
        # cheap). A doc is only logged once ALL its chunks are upserted.
        done = set()
        if not reset and os.path.exists(ledger_path):
            with open(ledger_path, encoding="utf-8") as f:
                done = {ln.strip() for ln in f if ln.strip()}
        os.makedirs(self.cfg.index_path, exist_ok=True)
        ledger = open(ledger_path, "a", encoding="utf-8")

        # Progress target + a progress.json the `status` command (and any watcher)
        # reads WITHOUT opening Qdrant, so the user can see live % anytime.
        baseline = len(done)
        target = count_sources(self.cfg.data_dir, sources)
        # On a RESUMED run, count this source's already-finished docs so the bar
        # reflects TRUE completion, not just this run's new work.
        src_set = set(sources or ("cases", "chat", "reports", "articles", "docs"))

        def _belongs(doc_id):
            if doc_id.startswith("kb:error"):
                return "errorcodes" in src_set
            if doc_id.startswith("kb:"):
                return "articles" in src_set
            if doc_id.startswith("case:"):
                return "cases" in src_set
            if doc_id.startswith("chat:"):
                return "chat" in src_set
            if doc_id.startswith(("report:", "logevent:")):
                return "reports" in src_set
            if doc_id.startswith("doc:"):
                return "docs" in src_set
            if doc_id.startswith("image:"):
                return "images" in src_set
            return False

        already = sum(1 for d in done if _belongs(d))
        prog_path = os.path.join(self.cfg.index_path, "progress.json")
        t0 = time.time()

        def write_progress(finished=False):
            elapsed = max(1e-6, time.time() - t0)
            run_done = len(done) - baseline           # new this run (for rate)
            done_total = already + run_done            # true source completion
            pct = round(100 * done_total / target, 1) if target else 0.0
            eta = int((target - done_total) / (run_done / elapsed)) \
                if run_done and target > done_total else -1
            tmp = prog_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"sources": list(sources) if sources else "default",
                           "chunks": total[0], "docs_done": done_total,
                           "docs_target": target, "pct": pct,
                           "elapsed_s": int(elapsed), "eta_s": eta,
                           "rate_chunks_s": round(total[0] / elapsed, 1),
                           "finished": finished,
                           "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            os.replace(tmp, prog_path)

        batch = self.cfg.embed_batch
        buf = []            # list of (chunk, doc_id)
        remaining = {}      # doc_id -> chunks not yet flushed
        total = [0]

        def mark(doc_id):
            ledger.write(doc_id + "\n")
            ledger.flush()
            done.add(doc_id)

        def flush():
            if not buf:
                return
            vectors = self.embeddings.embed_texts([c.text for c, _ in buf])
            self.store.upsert([c for c, _ in buf], vectors)
            for _, did in buf:
                remaining[did] -= 1
                if remaining[did] == 0:
                    mark(did)
            total[0] += len(buf)
            print("  embedded+stored %d chunks (%d docs done)"
                  % (total[0], len(done)), end="\r")
            write_progress()
            buf.clear()

        for doc in iter_documents(self.cfg.data_dir, sources=sources, limit=limit):
            did = doc.source.id
            if did in done:                      # already ingested -> skip embed
                continue
            chs = chunk_documents([doc], self.cfg.chunk_size,
                                  self.cfg.chunk_overlap)
            if not chs:
                mark(did)                        # nothing to embed, but it's done
                continue
            remaining[did] = len(chs)
            for ch in chs:
                buf.append((ch, did))
                if len(buf) >= batch:
                    flush()
        flush()
        if hasattr(self.store, "save"):      # FaissStore persists on demand
            self.store.save()
        write_progress(finished=True)
        ledger.close()
        print()
        return total[0]

    @staticmethod
    def _case_id_of(chunk) -> Optional[str]:
        meta = chunk.meta or {}
        if meta.get("case_id"):
            return str(meta["case_id"])
        if chunk.source_type == "case" and chunk.source_id.startswith("case:"):
            return chunk.source_id[len("case:"):]
        return None

    def _attach_case_image_links(self, results: List[Retrieved],
                                 max_extra: int = 4) -> List[Retrieved]:
        """A retrieved case (or its log/report) pulls in that case's images; a
        retrieved image pulls in its case text — so the symptom and the visual
        evidence always travel together."""
        if not hasattr(self.store, "images_for_case"):
            return results
        have = {r.chunk.id for r in results}
        extra: List[Retrieved] = []
        seen_cases = set()
        for r in results:
            cid = self._case_id_of(r.chunk)
            if not cid or cid in seen_cases:
                continue
            seen_cases.add(cid)
            if r.chunk.source_type == "image":          # image -> its case
                cc = self.store.case_chunk(cid)
                if cc and cc.id not in have:
                    have.add(cc.id)
                    extra.append(Retrieved(chunk=cc, score=r.score * 0.98))
            else:                                        # case/log -> its images
                for img in self.store.images_for_case(cid, limit=2):
                    if img.id in have:
                        continue
                    have.add(img.id)
                    extra.append(Retrieved(chunk=img, score=r.score * 0.98))
            if len(extra) >= max_extra:
                break
        return results + extra

    # --------------------------- retrieval --------------------------------- #
    def retrieve(self, query: str, k: Optional[int] = None,
                 instrument: Optional[str] = None,
                 attach_links: bool = True) -> List[Retrieved]:
        k = k or self.cfg.top_k
        qvec = self.embeddings.embed_texts([query])[0]
        # When scoping to an instrument we over-fetch, then filter, so the final
        # top-k is k *relevant* matches rather than k pre-filter.
        fetch = k if not instrument else max(k * 30, 200)
        hits = self.store.search(qvec, fetch)
        results: List[Retrieved] = []
        seen = set()
        for chunk, score in hits:
            if score < self.cfg.min_score:
                continue
            if not passes_instrument(chunk.meta.get("instruments") or [], instrument):
                continue
            # Dedup so sources/citations aren't cluttered: collapse multiple
            # chunks of one article, near-identical log events (same signature),
            # and per-product copies of the same procedure (same type+title).
            st = chunk.source_type
            if st in ("kb", "errorcode", "doc"):
                key = (st, (chunk.title or "").strip().lower())
            else:
                key = (chunk.meta or {}).get("signature") or chunk.source_id
            if key in seen:
                continue
            seen.add(key)
            results.append(Retrieved(chunk=chunk, score=score))
            if len(results) >= k:
                break
        if attach_links:
            results = self._attach_case_image_links(results)
        return results

    # --------------------------- generation -------------------------------- #
    def ask(self, question: str, k: Optional[int] = None,
            instrument: Optional[str] = None) -> Answer:
        # Honor an explicit instrument; otherwise infer it from the question
        # ("...for the 8800 v2?"). None => no scoping.
        instrument = instrument or detect_instrument(question)
        results = self.retrieve(question, k, instrument=instrument)
        user_prompt = build_user_prompt(question, results)
        text = self.chat.generate(SYSTEM_PROMPT, user_prompt)
        return Answer(text=text, sources=results, grounded=bool(results))

    # --------------------------- log analysis ------------------------------ #
    def analyze_log(self, log_text: str, instrument: Optional[str] = None,
                    max_errors: int = 6, k_each: int = 3) -> Answer:
        """Non-streaming wrapper around :meth:`analyze_log_iter`."""
        answer = None
        for kind, payload in self.analyze_log_iter(
                log_text, instrument, max_errors, k_each):
            if kind == "result":
                answer = payload
        return answer

    def analyze_log_iter(self, log_text: str, instrument: Optional[str] = None,
                         max_errors: int = 6, k_each: int = 3):
        """Generator: yields ('stage', msg) progress events then ('result',
        Answer) — so the UI can show what's happening as it happens."""
        from .ingest.problem_reports import (_parse_app_log, _parse_messagelog,
                                             _signature)
        yield ("stage", "Reading log and detecting errors…")
        events = _parse_app_log(log_text) or _parse_messagelog(log_text)
        # Dedup by normalized signature; Errors first, then by frequency.
        distinct = {}
        for ev in events:
            sig = _signature(ev.get("message", ""))
            if not sig:
                continue
            d = distinct.setdefault(sig, dict(ev, count=0))
            d["count"] += 1
        ranked = sorted(distinct.values(),
                        key=lambda e: (e.get("severity") != "Error", -e["count"])
                        )[:max_errors]

        if not ranked:
            yield ("stage", "No structured errors found — searching the text…")
            results = self.retrieve(log_text[:500])
            if not results:
                yield ("result", Answer(
                    text="No recognizable errors or matching known issues were "
                    "found in this log. Recommend manual review or escalation.",
                    sources=[], grounded=False))
                return
            prompt = build_user_prompt(
                "Analyse this log excerpt and identify any problem:\n\n"
                + log_text[:2000], results)
            yield ("stage", "Generating report…")
            text = self.chat.generate(SYSTEM_PROMPT, prompt)
            yield ("result", Answer(text=text, sources=results, grounded=True))
            return

        yield ("stage", "Found %d distinct error(s) — matching against known "
               "cases, codes & articles…" % len(ranked))
        # Errors are cross-MODEL (software-level), so retrieve BROADLY — an
        # instrument filter would hide the very case that resolved the error.
        seen, sources = set(), []
        for i, ev in enumerate(ranked, 1):
            yield ("stage", "Retrieving solutions for error %d/%d: %s" % (
                i, len(ranked),
                " ".join((ev.get("message") or "").split())[:70]))
            for r in self.retrieve(ev["message"][:300], k=k_each):
                if r.chunk.id not in seen:
                    seen.add(r.chunk.id)
                    sources.append(r)
        # Pull in the CASE behind each matched log/report so the *resolution* is
        # in context, not just the error text.
        if hasattr(self.store, "case_chunk"):
            for r in list(sources):
                if r.chunk.source_type not in ("log_event", "problem_report"):
                    continue
                cid = self._case_id_of(r.chunk)
                cc = self.store.case_chunk(cid) if cid else None
                if cc and cc.id not in seen:
                    seen.add(cc.id)
                    sources.append(Retrieved(chunk=cc, score=r.score * 0.97))

        if not sources:
            lines = ["**Errors found in the log** (no matching known issues in "
                     "the knowledge base):", ""]
            for i, e in enumerate(ranked, 1):
                lines.append("%d. [%s] %s" % (
                    i, e.get("severity", "?"),
                    " ".join((e.get("message") or "").split())[:160]))
            lines.append("\nRecommend escalation — these errors aren't covered "
                         "by the collected cases, codes, or articles.")
            yield ("result", Answer(text="\n".join(lines), sources=[],
                                    grounded=False))
            return

        yield ("stage", "Synthesizing diagnosis from %d source(s)…" % len(sources))
        prompt = build_log_analysis_prompt(ranked, sources)
        text = self.chat.generate(SYSTEM_PROMPT, prompt)
        yield ("result", Answer(text=text, sources=sources, grounded=True))

    def ask_image(self, image_path: str, question: str = "",
                  k: Optional[int] = None,
                  instrument: Optional[str] = None) -> Answer:
        """Non-streaming wrapper around :meth:`analyze_image_iter`."""
        answer = None
        for kind, payload in self.analyze_image_iter(image_path, question, k):
            if kind == "result":
                answer = payload
        return answer

    def analyze_image_iter(self, image_path: str, question: str = "",
                           k: Optional[int] = None):
        """Generator: caption the image, retrieve, then VLM-answer — yielding
        ('stage', msg) progress then ('result', Answer)."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)
        from .ingest.images import (_read_b64, CAPTION_SYSTEM,
                                    build_caption_prompt)
        yield ("stage", "Reading and downscaling the image…")
        img_b64 = _read_b64(image_path)   # downscaled so Ollama accepts it
        if not img_b64:
            yield ("result", Answer(text="Could not read that image file.",
                                    sources=[], grounded=False))
            return
        yield ("stage", "Describing the image with the vision model…")
        caption = self.chat.generate(CAPTION_SYSTEM, build_caption_prompt(question),
                                     images_b64=[img_b64]).strip()
        yield ("stage", "Retrieving similar known issues…")
        results = self.retrieve((question + " " + caption).strip(), k)
        yield ("stage", "Analysing the image against the matches…")
        user_prompt = build_vision_user_prompt(question, results)
        text = self.chat.generate(SYSTEM_PROMPT, user_prompt, images_b64=[img_b64])
        yield ("result", Answer(text=text, sources=results,
                                grounded=bool(results)))


def render_answer(answer: Answer) -> str:
    """Format an Answer for the terminal: prose + a sources/citations block."""
    out = [answer.text.strip(), ""]
    if not answer.sources:
        out.append("Sources: none (answer not grounded — treat with caution).")
        return "\n".join(out)

    out.append("Sources:")
    for i, r in enumerate(answer.sources, start=1):
        c = r.chunk
        line = "  [S{n}] {title}  ({type}, score={score:.2f})".format(
            n=i, title=c.title, type=c.source_type, score=r.score
        )
        out.append(line)
        uri = c.uri
        if uri and uri.rstrip("/").endswith("/overview"):   # strip SPA sub-route
            uri = uri.rstrip("/")[: -len("/overview")]
        if uri:
            out.append("        {uri}".format(uri=uri))
        for img in c.images:
            out.append("        image: {img}".format(img=img))
    return "\n".join(out)
