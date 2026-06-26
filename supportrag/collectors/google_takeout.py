"""Turn a Google Takeout 'Google Chat' export into normalized chat threads.

You are not a Google Workspace admin, but you ARE a member of the engineer
Q&A space, so you can export your own Chat data via Google Takeout
(https://takeout.google.com -> "Google Chat"). This produces, per space:

    Takeout/Google Chat/Groups/<Space Name>/
        group_info.json     -> { "name": ..., "members": [...] }
        messages.json       -> { "messages": [ { "creator": {...}, "text": ... } ] }

This collector walks the export, joins each space's messages into one thread,
and writes the chat/*.json shape the ingest pipeline expects. Attachment-only
messages (no text) are counted and skipped.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from .base import ensure_dirs, slugify, write_manifest, write_thread


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _author(msg: dict) -> str:
    creator = msg.get("creator") or {}
    return creator.get("name") or creator.get("email") or "unknown"


def _message_text(msg: dict) -> str:
    # Takeout puts the body in "text"; some exports use "formatted_text".
    return (msg.get("text") or msg.get("formatted_text") or "").strip()


def _space_title(group_info: Optional[dict], fallback: str) -> str:
    if not group_info:
        return fallback
    name = group_info.get("name")
    if name:
        return name
    members = group_info.get("members") or []
    member_names = [m.get("name") or m.get("email") for m in members if m]
    if member_names:
        return "Chat with " + ", ".join(n for n in member_names if n)[:80]
    return fallback


def _parse_space(messages_path: str) -> Optional[Dict]:
    data = _read_json(messages_path)
    if not data:
        return None
    space_dir = os.path.dirname(messages_path)
    space_name = os.path.basename(space_dir)
    group_info = _read_json(os.path.join(space_dir, "group_info.json"))

    raw_messages = data.get("messages", data if isinstance(data, list) else [])
    messages: List[Dict[str, str]] = []
    skipped = 0
    for msg in raw_messages:
        text = _message_text(msg)
        if not text:
            skipped += 1
            continue
        messages.append({"author": _author(msg), "text": text})

    if not messages:
        return None

    return {
        "thread": {
            "id": slugify(space_name),
            "title": _space_title(group_info, space_name),
            "uri": "google-takeout:" + space_name,
            "messages": messages,
        },
        "skipped": skipped,
    }


def _find_messages_files(root: str) -> List[str]:
    found = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name == "messages.json":
                found.append(os.path.join(dirpath, name))
    return sorted(found)


def run(takeout_root: str, out_dir: str) -> Dict[str, int]:
    ensure_dirs(out_dir)
    message_files = _find_messages_files(takeout_root)
    threads, total_msgs, skipped = 0, 0, 0
    for mf in message_files:
        parsed = _parse_space(mf)
        if not parsed:
            continue
        write_thread(out_dir, parsed["thread"])
        threads += 1
        total_msgs += len(parsed["thread"]["messages"])
        skipped += parsed["skipped"]

    stats = {"source": os.path.abspath(takeout_root),
             "spaces_found": len(message_files), "threads": threads,
             "messages": total_msgs, "skipped_no_text": skipped}
    write_manifest(out_dir, "google_takeout", stats)
    return stats
