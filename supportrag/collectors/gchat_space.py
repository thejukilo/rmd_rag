"""Collect a Google Chat *space* (engineer Q&A group) when Takeout is disabled
by the Workspace admin and there's no API access.

Google Chat (Dynamite) web client lists a space's threaded messages via an
internal JSON-array RPC: ``POST https://chat.google.com/u/0/api/list_topics``.
As a *member* of the space you can replay that request with your browser session
(cookies + an XSRF token grabbed from DevTools) and page backward through the
whole history — same playbook as the RDKM and Salesforce collectors.

Auth (from one DevTools "Copy as cURL" of a list_topics request), via env —
never persisted to the repo:

    GCHAT_COOKIE  full Cookie header (SID/HSID/SSID/SAPISID/__Secure-*/COMPASS…)
    GCHAT_XSRF    the ``x-framework-xsrf-token`` header value
    GCHAT_SPACE   the space id (e.g. AAAAcVeZi60)

Pagination: the request body is a 100-element array; only index 3 (a microsecond
timestamp anchor) changes — set it to the oldest topic seen to fetch the next
older page. Stop when a page yields no new topics.

Output: one normalized thread per *topic* (a question + its replies) into
``<out>/chat/gchat-<topicid>.json`` — the natural Q&A unit for retrieval.

    GCHAT_COOKIE='...' GCHAT_XSRF='...' GCHAT_SPACE=AAAAcVeZi60 \
        python -m supportrag.collectors.gchat_space --out data/raw
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .base import slugify, write_manifest, write_thread

LIST_TOPICS_URL = "https://chat.google.com/u/0/api/list_topics?c=554"
# Feature-flag tail from the captured body[99]; copied verbatim, not interpreted.
_TAIL = [0, 7, 1, "en", [
    None, None, None, None, 2, 2, None, 2, 2, 2, 2, None, None, None, None, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, None, None, 2, 2, None, None, None, 2, 2,
    None, None, None, None, 2, 2, 2, 2, None, 2, None, None, 2, None, 2, 2, 2, 2,
    None, 2, None, 2, 2, 2, None, None, 2, 2, 2, None, 2]]
_NOW_US = 1782484237372975  # captured body[8]/[9] "current" markers; kept fixed


class GChatAuthError(RuntimeError):
    """Session/XSRF expired or invalid — stop cleanly and grab a fresh cURL."""


def _build_body(space: str, anchor_us: int) -> List[Any]:
    body: List[Any] = [None] * 100
    body[1] = 30                 # topics per page
    body[3] = [anchor_us]        # pagination anchor (fetch topics at/before this)
    body[4] = [3, 1, 4]
    body[5] = 1000
    body[6] = 20
    body[7] = [[space]]
    body[8] = [_NOW_US]
    body[9] = [_NOW_US]
    body[10] = 2
    body[99] = _TAIL
    return body


def _iso(us: Optional[str]) -> Optional[str]:
    try:
        return datetime.datetime.utcfromtimestamp(int(us) / 1e6).isoformat() + "Z"
    except (TypeError, ValueError):
        return None


def _fetch(space: str, cookie: str, xsrf: str, anchor_us: int,
           timeout: int = 60) -> List[Any]:
    data = json.dumps(_build_body(space, anchor_us)).encode("utf-8")
    req = urllib.request.Request(LIST_TOPICS_URL, data=data, method="POST")
    req.add_header("content-type", "application/json")
    req.add_header("origin", "https://chat.google.com")
    req.add_header("referer", "https://chat.google.com/")
    req.add_header("x-framework-xsrf-token", xsrf)
    req.add_header("x-goog-chat-space-id", space)
    req.add_header("cookie", cookie)
    req.add_header("user-agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                 "AppleWebKit/537.36 (KHTML, like Gecko) "
                                 "Chrome/149.0.0.0 Safari/537.36")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 302):
            raise GChatAuthError("HTTP %s — session/XSRF expired" % e.code)
        raise
    raw = raw.lstrip()
    if raw.startswith(")]}'"):
        raw = raw[4:].lstrip()
    if not raw or raw[0] not in "[{":
        raise GChatAuthError("non-JSON response (login redirect?): " + raw[:80])
    doc = json.loads(raw)
    try:
        topics = doc[0][1] or []
    except (IndexError, TypeError):
        topics = []
    return topics


def _attachments(annotations: Any) -> List[str]:
    """Pull blob/file id-ish strings out of a message's annotation array."""
    out: List[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, str):
            if len(x) >= 20 and (x.startswith("AOo") or x.startswith("http")
                                 or "-" in x and x.replace("-", "").isalnum()):
                out.append(x)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(annotations)
    # de-dup, keep order
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def _parse_topics(topics: List[Any]) -> List[Dict]:
    parsed: List[Dict] = []
    for t in topics:
        try:
            tid = t[0][1]
        except (IndexError, TypeError):
            continue
        tts = t[1] if (len(t) > 1 and isinstance(t[1], str)
                       and t[1].isdigit() and len(t[1]) >= 15) else None
        messages: List[Dict] = []
        for m in (t[6] if len(t) > 6 and t[6] else []):
            try:
                author = m[1][1] if (m[1] and len(m[1]) > 1) else "unknown"
                aid = (m[1][0][0] if (m[1] and m[1][0]) else None)
                mts = m[2] if len(m) > 2 else None
                text = m[9] if (len(m) > 9 and isinstance(m[9], str)) else ""
                atts = _attachments(m[10]) if (len(m) > 10 and m[10]) else []
                if not text.strip() and not atts:
                    continue
                messages.append({"author": author, "author_id": aid,
                                 "ts": _iso(mts), "ts_us": mts,
                                 "text": text, "attachments": atts})
            except Exception:  # noqa: BLE001 - per-message resilience
                continue
        parsed.append({"topic_id": tid, "ts_us": tts, "messages": messages})
    return parsed


def collect(out_dir: str, space: str, cookie: str, xsrf: str,
            delay: float = 0.4, max_pages: int = 400) -> Dict[str, Any]:
    seen_topics: set = set()
    threads = total_msgs = att_msgs = pages = 0
    anchor = _NOW_US
    stats: Dict[str, Any] = {"space": space, "pages": 0, "topics": 0,
                             "messages": 0, "with_attachments": 0,
                             "stopped_on_auth": False}
    try:
        for _ in range(max_pages):
            topics = _fetch(space, cookie, xsrf, anchor)
            pages += 1
            if not topics:
                break
            parsed = _parse_topics(topics)
            new = [p for p in parsed if p["topic_id"] not in seen_topics]
            if not new:
                break  # no progress -> reached the start (or full overlap)
            page_min = None
            for p in new:
                seen_topics.add(p["topic_id"])
                if not p["messages"]:
                    continue
                title = next((mm["text"] for mm in p["messages"]
                              if mm["text"].strip()), "")
                thread = {
                    "id": "gchat-" + p["topic_id"],
                    "title": (title[:90] or "Chat topic " + p["topic_id"]),
                    "uri": "https://chat.google.com/u/0/#chat/space/%s/%s"
                           % (space, p["topic_id"]),
                    "space": space,
                    "ts": _iso(p["ts_us"]),
                    "messages": [{"author": mm["author"], "text": mm["text"],
                                  "ts": mm["ts"], "attachments": mm["attachments"]}
                                 for mm in p["messages"]],
                }
                write_thread(out_dir, thread)
                threads += 1
                total_msgs += len(p["messages"])
                att_msgs += sum(1 for mm in p["messages"] if mm["attachments"])
                if p["ts_us"] and (page_min is None or int(p["ts_us"]) < page_min):
                    page_min = int(p["ts_us"])
            oldest = _iso(str(page_min)) if page_min else "?"
            print("  page %d: +%d topics (%d total), oldest %s"
                  % (pages, len(new), threads, oldest))
            if not page_min:
                break
            anchor = page_min - 1
            time.sleep(delay)
    except GChatAuthError as e:
        stats["stopped_on_auth"] = True
        print("\n*** SESSION EXPIRED: %s ***" % e)
        print("Grab a fresh list_topics 'Copy as cURL' and re-run — already-saved "
              "topics are skipped, so it resumes.")
    stats.update(pages=pages, topics=threads, messages=total_msgs,
                 with_attachments=att_msgs)
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Collect a Google Chat space")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--space", default=os.environ.get("GCHAT_SPACE"))
    ap.add_argument("--delay", type=float, default=0.4)
    args = ap.parse_args(argv)
    cookie = os.environ.get("GCHAT_COOKIE")
    xsrf = os.environ.get("GCHAT_XSRF")
    if not (cookie and xsrf and args.space):
        raise SystemExit("Need GCHAT_COOKIE, GCHAT_XSRF env + --space/GCHAT_SPACE")
    stats = collect(args.out, args.space, cookie, xsrf, delay=args.delay)
    os.makedirs(os.path.join(args.out, "_manifests"), exist_ok=True)
    write_manifest(args.out, "gchat_space", stats)
    print("\n=== gchat: %d topics, %d messages (%d w/ attachments), %d pages%s ==="
          % (stats["topics"], stats["messages"], stats["with_attachments"],
             stats["pages"], " [STOPPED ON AUTH]" if stats["stopped_on_auth"]
             else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
