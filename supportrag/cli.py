"""Command-line interface.

    python -m supportrag.cli ingest
    python -m supportrag.cli ask "PCR-204 error after reagent load"
    python -m supportrag.cli ask-image data/images/instrument.png --q "What is this?"
    python -m supportrag.cli info
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config
from .pipeline import Pipeline, render_answer


def _cmd_ingest(args, cfg):
    pipe = Pipeline(cfg)
    sources = [s.strip() for s in args.source.split(",")] if args.source else None
    n = pipe.ingest(reset=not args.append, sources=sources, limit=args.limit)
    print("Ingested {n} chunks into store='{s}' (backend='{b}'){src}.".format(
        n=n, s=cfg.store, b=cfg.backend,
        src=" sources=%s" % args.source if args.source else ""))
    if n == 0:
        print("No documents found under '{d}'. Add sample exports first.".format(
            d=cfg.data_dir))


def _cmd_ask(args, cfg):
    pipe = Pipeline(cfg)
    answer = pipe.ask(args.question, k=args.k, instrument=args.instrument)
    print(render_answer(answer))


def _cmd_ask_image(args, cfg):
    pipe = Pipeline(cfg)
    answer = pipe.ask_image(args.image, question=args.q or "", k=args.k)
    print(render_answer(answer))


def _cmd_caption_images(args, cfg):
    from .ingest.images import caption_images
    stats = caption_images(cfg.data_dir, cfg, limit=args.limit)
    print("captioned {c} images ({s} skipped, {f} failed) of {n} seen.".format(
        c=stats["captioned"], s=stats["skipped"], f=stats["failed"],
        n=stats["seen"]))
    if cfg.backend != "ollama":
        print("NOTE: backend != ollama -> captions are mock. "
              "Set SUPPORTRAG_BACKEND=ollama for real qwen2.5vl descriptions.")


def _fmt_dur(s):
    if s is None or s < 0:
        return "?"
    h, r = divmod(int(s), 3600)
    m, sec = divmod(r, 60)
    return ("%dh%02dm" % (h, m)) if h else ("%dm%02ds" % (m, sec))


def _print_status(cfg):
    import json
    import os
    p = os.path.join(cfg.index_path, "progress.json")
    if not os.path.exists(p):
        print("No ingest in progress (no progress.json at %s)." % cfg.index_path)
        return False
    try:
        d = json.load(open(p, encoding="utf-8"))
    except (ValueError, OSError):
        print("progress.json not readable yet...")
        return True
    pct = d.get("pct", 0)
    bar_n = 32
    fill = int(bar_n * pct / 100)
    bar = "#" * fill + "-" * (bar_n - fill)
    state = "DONE" if d.get("finished") else "running"
    print("\r[%s] %5.1f%%  %s  docs %d/%d  chunks %d  %.0f/s  elapsed %s  eta %s   "
          % (bar, pct, state, d.get("docs_done", 0), d.get("docs_target", 0),
             d.get("chunks", 0), d.get("rate_chunks_s", 0),
             _fmt_dur(d.get("elapsed_s")), _fmt_dur(d.get("eta_s"))),
          end="" if False else "\n")
    print("    sources: %s   (updated %s)" % (d.get("sources"), d.get("updated")))
    return not d.get("finished")


def _cmd_status(args, cfg):
    import time
    if not args.watch:
        _print_status(cfg)
        return
    try:
        while True:
            running = _print_status(cfg)
            if not running:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


def _cmd_caption_samples(args, cfg):
    import time
    from .ingest.images import recent_captions
    try:
        while True:
            rows = recent_captions(cfg.data_dir, args.n)
            print("\n=== %d most recent captions (newest first) ===" % len(rows))
            for r in rows:
                print("\n* %s   [case %s]" % (r["img"][:60], r["case"] or "-"))
                if r["context"]:
                    print("  said: %s" % r["context"])
                print("  -> %s" % " ".join(r["caption"].split())[:360])
            if not args.watch:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


def _cmd_info(args, cfg):
    pipe = Pipeline(cfg)
    count = pipe.store.count() if hasattr(pipe.store, "count") else "?"
    print("backend     :", cfg.backend)
    print("store       :", cfg.store, "(", cfg.index_path, ")")
    print("chat model  :", cfg.chat_model if cfg.backend == "ollama" else "FakeChat")
    print("embed model :", cfg.embed_model if cfg.backend == "ollama" else "FakeEmbeddings")
    print("indexed chunks:", count)
    print("top_k       :", cfg.top_k, " min_score:", cfg.min_score)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="supportrag", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("ingest", help="Load data/ into the vector store")
    pi.add_argument("--append", action="store_true",
                    help="Add to the existing index instead of rebuilding")
    pi.add_argument("--source", default=None,
                    help="comma list: cases,chat,reports,articles,docs,errorcodes "
                         "(default: all but errorcodes)")
    pi.add_argument("--limit", type=int, default=0,
                    help="cap docs per source (smoke runs)")
    pi.set_defaults(func=_cmd_ingest)

    pa = sub.add_parser("ask", help="Ask a text question")
    pa.add_argument("question")
    pa.add_argument("-k", type=int, default=None, help="number of sources")
    pa.add_argument("--instrument", default=None,
                    help="scope answer to an instrument, e.g. 'cobas 8800 v2' "
                         "(else auto-detected from the question)")
    pa.set_defaults(func=_cmd_ask)

    pim = sub.add_parser("ask-image", help="Ask about an image")
    pim.add_argument("image", help="path to an image file")
    pim.add_argument("--q", default="", help="optional question about the image")
    pim.add_argument("-k", type=int, default=None, help="number of sources")
    pim.set_defaults(func=_cmd_ask_image)

    pc = sub.add_parser("caption-images",
                        help="VLM-describe images -> .caption.json sidecars")
    pc.add_argument("--limit", type=int, default=0,
                    help="cap images captioned (smoke runs)")
    pc.set_defaults(func=_cmd_caption_images)

    ps = sub.add_parser("status", help="Live ingest progress (reads progress.json)")
    ps.add_argument("--watch", action="store_true", help="refresh until done")
    ps.add_argument("--interval", type=float, default=3.0)
    ps.set_defaults(func=_cmd_status)

    pcs = sub.add_parser("caption-samples",
                         help="Show the most recent image captions (quality check)")
    pcs.add_argument("-n", type=int, default=6)
    pcs.add_argument("--watch", action="store_true", help="refresh live")
    pcs.add_argument("--interval", type=float, default=5.0)
    pcs.set_defaults(func=_cmd_caption_samples)

    pin = sub.add_parser("info", help="Show config and index status")
    pin.set_defaults(func=_cmd_info)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    args.func(args, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
