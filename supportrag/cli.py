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
    n = pipe.ingest(reset=not args.append)
    print("Ingested {n} chunks into store='{s}' (backend='{b}').".format(
        n=n, s=cfg.store, b=cfg.backend))
    if n == 0:
        print("No documents found under '{d}'. Add sample exports first.".format(
            d=cfg.data_dir))


def _cmd_ask(args, cfg):
    pipe = Pipeline(cfg)
    answer = pipe.ask(args.question, k=args.k)
    print(render_answer(answer))


def _cmd_ask_image(args, cfg):
    pipe = Pipeline(cfg)
    answer = pipe.ask_image(args.image, question=args.q or "", k=args.k)
    print(render_answer(answer))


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
    pi.set_defaults(func=_cmd_ingest)

    pa = sub.add_parser("ask", help="Ask a text question")
    pa.add_argument("question")
    pa.add_argument("-k", type=int, default=None, help="number of sources")
    pa.set_defaults(func=_cmd_ask)

    pim = sub.add_parser("ask-image", help="Ask about an image")
    pim.add_argument("image", help="path to an image file")
    pim.add_argument("--q", default="", help="optional question about the image")
    pim.add_argument("-k", type=int, default=None, help="number of sources")
    pim.set_defaults(func=_cmd_ask_image)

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
