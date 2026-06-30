"""Visual ingestion: turn instrument images into searchable, cited Documents.

Capability #2 ("analyse an image, recognize the issue") is delivered by
describing every collected image with the local vision model (qwen2.5vl via
Ollama) and embedding that description. Then a future engineer's words -- or a
caption of their own uploaded photo -- retrieve the visually-similar known
images and the cases/articles they belong to.

Two decoupled, independently-resumable phases (the VLM and the embedder are
different models; splitting avoids reloading either and lets each resume):

  1. CAPTION (slow, VLM): `caption_images()` walks every image, asks qwen2.5vl
     for a factual diagnostic description, and writes a sidecar
     ``<image>.caption.json``. Resumable -- an image with a sidecar is skipped.
  2. INGEST (fast, embedder): `iter_images()` yields one ``image`` Document per
     sidecar (text = the caption), linked to its case/thread + instrument, with
     the image path in ``Source.images`` so answers can render it. Plugs into
     the normal streaming ingest as the ``images`` source.

Silent engineer *videos* (parts misbehaving, no audio) are handled by the same
VLM over sampled frames -- see `video.py` (separate module).
"""
from __future__ import annotations

import base64
import glob
import json
import os
from typing import Dict, List, Optional

from ..models import Document, Source
from .membership import normalize_instrument

# VLM-friendly raster formats. webp/gif are converted on demand (see _read_b64).
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CONVERT_EXTS = (".webp", ".gif", ".tif", ".tiff")

CAPTION_SYSTEM = (
    "You are a diagnostic vision assistant for Roche cobas molecular analysers "
    "(6800/8800 family) and their modules. You describe images factually for a "
    "troubleshooting knowledge base."
)
CAPTION_PROMPT_BASE = (
    "Describe this image for a service knowledge base. State, concisely and only "
    "from what is visible:\n"
    "1) Which instrument, module, part, or software screen is shown.\n"
    "2) Any error message, error code, or status text — transcribe it EXACTLY.\n"
    "3) Any visible abnormality, damage, misalignment, spill, or unexpected "
    "condition.\n"
    "Do not speculate beyond what is visible. If unclear, say so."
)


def build_caption_prompt(context_text: Optional[str]) -> str:
    """Case-aware but faithfulness-first. The case text is a disambiguation hint
    ONLY -- it must never make the model claim the image shows the reported issue
    when it doesn't (e.g. a belt-tension case attached to an error screenshot)."""
    if not context_text:
        return CAPTION_PROMPT_BASE
    return (
        CAPTION_PROMPT_BASE +
        "\n\nFor context, this image was attached to a support case/thread about:\n"
        '"' + context_text.strip()[:400] + '"\n'
        "Use this context ONLY to help you correctly name a part or read a "
        "screen. Describe ONLY what is actually visible. Do NOT assume the image "
        "depicts the reported issue. If the image does not obviously relate to "
        "that context (for example it is a screenshot of a different error, or a "
        "different component), say so plainly and just describe what you see."
    )


_MAX_EDGE = 1568   # downscale long edge: VLM-friendly + keeps payload small


def _read_b64(path: str) -> Optional[str]:
    """Base64 JPEG of an image, downscaled so the VLM (Ollama) accepts it.

    Large multi-MB photos get a 400 from Ollama, so we always re-encode through
    Pillow: first frame (for gif), RGB, long edge <= _MAX_EDGE, JPEG q85. Falls
    back to raw bytes only if Pillow is unavailable."""
    try:
        import io
        from PIL import Image
    except ImportError:
        try:
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode("ascii")
        except OSError:
            return None
    try:
        with Image.open(path) as im:
            try:
                im.seek(0)              # first frame of an animated gif
            except Exception:           # noqa: BLE001
                pass
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > _MAX_EDGE:
                s = _MAX_EDGE / max(w, h)
                im = im.resize((max(1, int(w * s)), max(1, int(h * s))))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as e:  # noqa: BLE001 - undecodable image
        print("  [img-decode-fail] %s %s" % (os.path.basename(path), str(e)[:50]))
        return None


def _iter_image_paths(data_dir: str):
    """Yield (path, kind) for every case/chat image we can describe."""
    exts = IMAGE_EXTS + CONVERT_EXTS
    att = os.path.join(data_dir, "cases", "attachments")
    for case_slug in sorted(os.listdir(att)) if os.path.isdir(att) else []:
        cdir = os.path.join(att, case_slug)
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            if name.lower().endswith(exts):
                yield os.path.join(cdir, name), "case"
    chat = os.path.join(data_dir, "chat", "_attachments")
    for name in sorted(os.listdir(chat)) if os.path.isdir(chat) else []:
        if name.lower().endswith(exts):
            yield os.path.join(chat, name), "chat"


def _context(path: str, kind: str, data_dir: str) -> Dict:
    """Provenance + instrument + a short case/thread text snippet for an image.

    ``context_text`` is the engineer's own words (case problem / first chatter, or
    the chat message) — used both as a faithfulness-guarded captioning hint and
    as the factual 'attached to a case about X' linkage in the indexed text."""
    ctx = {"source": "salesforce" if kind == "case" else "gchat",
           "instruments": [], "case_id": "", "uri": path, "title": "",
           "context_text": ""}
    if kind == "case":
        slug = os.path.basename(os.path.dirname(path))
        cj = os.path.join(data_dir, "cases", slug + ".json")
        if os.path.exists(cj):
            try:
                c = json.load(open(cj, encoding="utf-8"))
                inst = c.get("instrument") or c.get("product")
                ctx["instruments"] = [normalize_instrument(inst)] if inst else []
                ctx["case_id"] = str(c.get("id") or slug)
                ctx["uri"] = c.get("uri") or path
                # Symptom in the engineer's words: problem + first chatter line.
                snippet = (c.get("problem") or c.get("title") or "").strip()
                chatter = c.get("chatter") or []
                if isinstance(chatter, list) and chatter:
                    snippet = (snippet + " | " + str(chatter[0]).strip()).strip(" |")
                ctx["context_text"] = snippet[:500]
            except (ValueError, OSError):
                pass
        am = path + ".meta.json"
        if os.path.exists(am):
            try:
                ctx["title"] = json.load(open(am, encoding="utf-8")).get("title", "")
            except (ValueError, OSError):
                pass
    else:  # chat
        cm = path + ".meta.json"
        if os.path.exists(cm):
            try:
                m = json.load(open(cm, encoding="utf-8"))
                ctx["case_id"] = m.get("thread_id", "")
                ctx["title"] = m.get("thread_title", "")
                ctx["uri"] = m.get("space") or path
                ctx["context_text"] = (m.get("text") or m.get("thread_title")
                                       or "").strip()[:500]
            except (ValueError, OSError):
                pass
    return ctx


def caption_images(data_dir: str, cfg, limit: int = 0) -> Dict[str, int]:
    """Phase 1 (VLM): write a ``<image>.caption.json`` sidecar per image."""
    import time
    from ..backends import make_chat
    chat = make_chat(cfg)
    stats = {"seen": 0, "captioned": 0, "skipped": 0, "failed": 0}

    # progress.json so `supportrag status` can watch this long VLM run too.
    total_imgs = sum(1 for _ in _iter_image_paths(data_dir))
    prog = os.path.join(cfg.index_path, "progress.json")
    t0 = time.time()

    def write_progress(finished=False):
        el = max(1e-6, time.time() - t0)
        done = stats["captioned"] + stats["skipped"]
        rate = stats["captioned"] / el
        eta = int((total_imgs - done) / rate) if rate > 0 and total_imgs > done else -1
        try:
            os.makedirs(cfg.index_path, exist_ok=True)
            with open(prog + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"sources": ["images (captioning)"],
                           "chunks": stats["captioned"], "docs_done": done,
                           "docs_target": total_imgs,
                           "pct": round(100 * done / total_imgs, 1) if total_imgs else 0,
                           "elapsed_s": int(el), "eta_s": eta,
                           "rate_chunks_s": round(rate, 2), "finished": finished,
                           "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            os.replace(prog + ".tmp", prog)
        except OSError:
            pass

    for path, kind in _iter_image_paths(data_dir):
        stats["seen"] += 1
        sidecar = path + ".caption.json"
        if os.path.exists(sidecar):
            stats["skipped"] += 1
            continue
        b64 = _read_b64(path)
        if not b64:
            stats["failed"] += 1
            continue
        ctx = _context(path, kind, data_dir)
        prompt = build_caption_prompt(ctx.get("context_text"))
        try:
            caption = chat.generate(CAPTION_SYSTEM, prompt,
                                    images_b64=[b64]).strip()
        except Exception as e:  # noqa: BLE001 - one image can't stop the run
            print("  [caption-fail] %s %s" % (os.path.basename(path), str(e)[:70]))
            stats["failed"] += 1
            continue
        tmp = sidecar + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"caption": caption, "kind": kind, **ctx}, f, ensure_ascii=False)
        os.replace(tmp, sidecar)
        stats["captioned"] += 1
        if stats["captioned"] % 5 == 0:
            print("  captioned %d (%d skip, %d fail)" % (
                stats["captioned"], stats["skipped"], stats["failed"]), end="\r")
            write_progress()
        if limit and stats["captioned"] >= limit:
            break
    write_progress(finished=True)
    print()
    return stats


def recent_captions(data_dir: str, n: int = 6):
    """The n most recently written caption sidecars (newest first) — for a live
    quality read-out while the big VLM run is in flight."""
    sides = glob.glob(os.path.join(data_dir, "**", "*.caption.json"),
                      recursive=True)
    sides.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    out = []
    for s in sides[:n]:
        try:
            d = json.load(open(s, encoding="utf-8"))
        except (ValueError, OSError):
            continue
        out.append({"img": os.path.basename(s[: -len(".caption.json")]),
                    "case": d.get("case_id", ""),
                    "context": (d.get("context_text") or "")[:90],
                    "caption": d.get("caption", "")})
    return out


def iter_images(data_dir: str):
    """Phase 2 (ingest): yield an ``image`` Document per caption sidecar."""
    pattern = os.path.join(data_dir, "**", "*.caption.json")
    for sidecar in glob.iglob(pattern, recursive=True):
        try:
            d = json.load(open(sidecar, encoding="utf-8"))
        except (ValueError, OSError):
            continue
        img_path = sidecar[: -len(".caption.json")]
        cap = d.get("caption", "").strip()
        if not cap:
            continue
        title = d.get("title") or os.path.basename(img_path)
        case_id = d.get("case_id", "")
        # The caption is the faithful visual description; the linkage line is a
        # SEPARATE factual statement (we know it was attached to this case) so a
        # screenshot is never mislabeled as the part the case happened to mention.
        link = ""
        if case_id:
            link = "\n\nThis image was attached to case %s." % case_id
            if d.get("context_text"):
                link += " Reported issue (engineer's words): \"%s\"" % (
                    d["context_text"][:300])
        text = "Image: %s\n%s%s" % (title, cap, link)
        yield Document(source=Source(
            id="image:" + os.path.relpath(img_path, data_dir).replace("\\", "/"),
            type="image",
            title="Image - " + (title or case_id or "instrument"),
            uri=d.get("uri") or img_path,
            images=[img_path],
            meta={"instruments": d.get("instruments") or [], "case_id": case_id,
                  "source": d.get("source", "")},
        ), text=text)
