"""Download the image attachments shared in the Google Chat space.

The space export (`gchat_space.py`) captured message text plus each attachment's
``AOo0EE…`` token, but not the file bytes. The Chat web client fetches an
uploaded image via ``GET /u/0/api/get_attachment_url?url_type=FIFE_URL&
attachment_token=<token>`` which returns the image bytes directly (webp). We
replay that per stored token — same browser session (cookie) as the space crawl.

These are mostly screenshots of error screens / instrument states posted in the
engineer Q&A — high value for the vision model.

Auth (one DevTools "Copy as cURL" of a get_attachment_url request), via env,
never persisted:

    GCHAT_COOKIE  full Cookie header (SID/HSID/SSID/SAPISID/__Secure-*/COMPASS…)

Reads threads from ``<out>/chat/gchat-*.json``; writes images to
``<out>/chat/_attachments/<thread>-<msg>-<n>.webp`` + a .meta.json linking each
back to its thread/message. Resumable (skips files already on disk).

    GCHAT_COOKIE='...' python -m supportrag.collectors.gchat_attachments --out data/raw
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from .base import write_json

ATT_URL = ("https://chat.google.com/u/0/api/get_attachment_url"
           "?url_type=FIFE_URL&content_type=image/png"
           "&attachment_token=%s&allow_caching=true"
           "&sz=w1600-h1900-rw&auditContext=forDisplay")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36")


class GChatAuthError(RuntimeError):
    """Google session expired/invalid — stop cleanly and grab a fresh cURL."""


def _download(token: str, cookie: str, dest: str, timeout: int = 60) -> int:
    url = ATT_URL % urllib.parse.quote(token, safe="")
    req = urllib.request.Request(url)
    req.add_header("accept", "image/*,*/*;q=0.8")
    req.add_header("referer", "https://chat.google.com/")
    req.add_header("user-agent", UA)
    req.add_header("cookie", cookie)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("content-type", "")
            final = resp.geturl()
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise GChatAuthError("HTTP %s" % e.code)
        raise
    # A login redirect lands on an HTML page; a non-image attachment (pdf/log)
    # FIFE can't serve also comes back non-image.
    if "accounts.google.com" in final or "signin" in final:
        raise GChatAuthError("redirected to login")
    if not ctype.startswith("image/"):
        raise ValueError("non-image response (%s)" % (ctype or "?"))
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return len(data)


def _iter_attachments(chat_dir: str):
    """Yield (thread, msg_index, att_index, token) for every uploaded-file token."""
    for path in sorted(glob.glob(os.path.join(chat_dir, "gchat-*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                thread = json.load(f)
        except (ValueError, OSError):
            continue
        for mi, m in enumerate(thread.get("messages", [])):
            n = 0
            for s in (m.get("attachments") or []):
                if isinstance(s, str) and s.startswith("AOo"):  # upload token
                    yield thread, mi, n, s
                    n += 1


def collect(out_dir: str, cookie: str, delay: float = 0.25) -> Dict[str, Any]:
    chat_dir = os.path.join(out_dir, "chat")
    att_dir = os.path.join(chat_dir, "_attachments")
    os.makedirs(att_dir, exist_ok=True)
    stats = {"seen": 0, "downloaded": 0, "skipped": 0, "non_image": 0,
             "errors": 0, "bytes": 0, "stopped_on_auth": False}
    try:
        for thread, mi, ai, token in _iter_attachments(chat_dir):
            stats["seen"] += 1
            tid = thread["id"]
            base = "%s-m%d-%d" % (tid, mi, ai)
            dest = os.path.join(att_dir, base + ".webp")
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                stats["skipped"] += 1
                continue
            try:
                n = _download(token, cookie, dest)
            except GChatAuthError:
                raise
            except ValueError:           # non-image (pdf/log) — FIFE can't serve
                stats["non_image"] += 1
                continue
            except Exception as e:       # noqa: BLE001 - per-file resilience
                print("  [dl-fail] %s %s" % (base, str(e)[:70]))
                stats["errors"] += 1
                continue
            mm = thread["messages"][mi]
            write_json(dest + ".meta.json", {
                "thread_id": tid, "thread_title": thread.get("title"),
                "space": thread.get("space"), "author": mm.get("author"),
                "ts": mm.get("ts"), "text": mm.get("text"),
                "attachment_token": token, "saved_bytes": n,
            })
            stats["downloaded"] += 1
            stats["bytes"] += n
            if stats["downloaded"] % 25 == 0:
                print("  %d downloaded (%d skip, %d non-image, %.1f MB)"
                      % (stats["downloaded"], stats["skipped"],
                         stats["non_image"], stats["bytes"] / 1e6))
            time.sleep(delay)
    except GChatAuthError as e:
        stats["stopped_on_auth"] = True
        print("\n*** GOOGLE SESSION EXPIRED: %s ***" % e)
        print("Grab a fresh get_attachment_url 'Copy as cURL' and re-run — "
              "already-saved images are skipped, so it resumes.")
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Download Google Chat image attachments")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--delay", type=float, default=0.25)
    args = ap.parse_args(argv)
    cookie = os.environ.get("GCHAT_COOKIE")
    if not cookie:
        raise SystemExit("Need GCHAT_COOKIE env (full Cookie header)")
    stats = collect(args.out, cookie, delay=args.delay)
    os.makedirs(os.path.join(args.out, "_manifests"), exist_ok=True)
    write_json(os.path.join(args.out, "_manifests", "gchat_attachments.json"), stats)
    print("\n=== gchat attachments: %d downloaded (%d skip, %d non-image, "
          "%d err), %.1f MB%s ===" % (
              stats["downloaded"], stats["skipped"], stats["non_image"],
              stats["errors"], stats["bytes"] / 1e6,
              " [STOPPED ON AUTH]" if stats["stopped_on_auth"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
