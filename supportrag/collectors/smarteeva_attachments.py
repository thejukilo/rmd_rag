"""Download Salesforce/Smarteeva *case attachments* (problem reports, images,
videos, logs) for cases already collected under ``<out>/cases/cn-*.json``.

Each case JSON carries ``record_id`` (the Inquiry__c LinkedEntityId). The
Lightning UI lists a case's files via the custom Apex controller
``AttachmentListController.getAttachmantList`` and downloads each file through
the ``sfc/servlet.shepherd`` blob servlet, which bounces across the
``file.force.com`` content domain. We replay both with ``curl`` + a seeded
cookie jar — no browser, no REST/API access required (the Lightning ``sid`` is
UI-scoped and is rejected by ``/services/data``).

Auth is a browser session: a ``sid`` cookie (+ an Aura CSRF ``aura.token`` and
the app ``fwuid``) grabbed from DevTools. These are read from the environment,
never persisted to the repo:

    SF_COOKIE     full Cookie header (must contain ``sid=...``)
    SF_AURA_TOKEN aura.token value from the /aura request body
    SF_FWUID      fwuid from aura.context
    SF_APP_LOADED loaded "APPLICATION@markup://one:one" id from aura.context

When the session expires the run stops cleanly (exit 0); grab a fresh cookie +
token and re-run — already-downloaded files are skipped, so it resumes.

Usage:
    SF_COOKIE='...' SF_AURA_TOKEN='...' SF_FWUID='...' SF_APP_LOADED='...' \
        python -m supportrag.collectors.smarteeva_attachments \
        --out data/raw --delay 0.3
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from typing import Any, Dict, List, Optional

from .base import slugify, write_json

INSTANCE = "rdxsmarteeva"
LIGHTNING = "https://%s.lightning.force.com" % INSTANCE
AURA_URL = LIGHTNING + "/aura?r=49&aura.ApexAction.execute=1"
DOWNLOAD_BASE = LIGHTNING + "/sfc/servlet.shepherd/document/download/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36")

# Content domains the sid cookie must be presented to as curl follows the
# cross-domain redirect bounce (lightning -> file.force.com -> content/recsession).
_COOKIE_DOMAINS = (".salesforce.com", ".my.salesforce.com",
                   ".file.force.com", ".force.com", ".lightning.force.com")


class SmarteevaAuthError(RuntimeError):
    """Session/token expired or invalid — stop cleanly and ask for fresh creds.

    Raised ONLY by the per-case Aura list call (the reliable session signal).
    Per-file download problems are never fatal — see download_file."""


class EmptyContentError(RuntimeError):
    """File is an empty / link-only content pack (Rexis) — nothing to download."""


# --------------------------------------------------------------------------- #
# config / session
# --------------------------------------------------------------------------- #
class Session:
    def __init__(self, cookie: str, aura_token: str, fwuid: str, app_loaded: str):
        self.cookie = cookie.strip()
        self.aura_token = aura_token.strip()
        self.fwuid = fwuid.strip()
        self.app_loaded = app_loaded.strip()
        m = re.search(r"(?:^|;\s*)sid=([^;]+)", self.cookie)
        if not m:
            raise ValueError("SF_COOKIE has no sid= value")
        self.sid = m.group(1).strip()
        self._jar_path: Optional[str] = None

    @classmethod
    def from_env(cls) -> "Session":
        try:
            return cls(os.environ["SF_COOKIE"], os.environ["SF_AURA_TOKEN"],
                       os.environ["SF_FWUID"], os.environ["SF_APP_LOADED"])
        except KeyError as e:
            raise SystemExit("Missing env var: %s (need SF_COOKIE, SF_AURA_TOKEN, "
                             "SF_FWUID, SF_APP_LOADED)" % e)

    def jar(self) -> str:
        """Path to a Netscape cookie jar seeded with sid across content domains."""
        if self._jar_path and os.path.exists(self._jar_path):
            return self._jar_path
        fd, path = tempfile.mkstemp(prefix="sf_jar_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("# Netscape HTTP Cookie File\n")
            for d in _COOKIE_DOMAINS:
                f.write("%s\tTRUE\t/\tTRUE\t2000000000\tsid\t%s\n" % (d, self.sid))
        self._jar_path = path
        return path


# --------------------------------------------------------------------------- #
# step 1: list attachments for a case (Aura getAttachmantList)
# --------------------------------------------------------------------------- #
def _aura_body(sess: Session, record_id: str) -> str:
    message = {
        "actions": [{
            "id": "1064;a",
            "descriptor": "aura://ApexActionController/ACTION$execute",
            "callingDescriptor": "UNKNOWN",
            "params": {
                "namespace": "",
                "classname": "AttachmentListController",
                "method": "getAttachmantList",
                "params": {"recordId": record_id},
                "cacheable": False,
                "isContinuation": False,
            },
        }],
    }
    context = {
        "mode": "PROD",
        "fwuid": sess.fwuid,
        "app": "one:one",
        "loaded": {"APPLICATION@markup://one:one": sess.app_loaded},
        "dn": [], "globals": {}, "uad": True,
    }
    page_uri = "/lightning/r/Inquiry__c/%s/view" % record_id
    return urllib.parse.urlencode({
        "message": json.dumps(message, separators=(",", ":")),
        "aura.context": json.dumps(context, separators=(",", ":")),
        "aura.pageURI": page_uri,
        "aura.token": sess.aura_token,
    })


def list_attachments(sess: Session, record_id: str, timeout: int = 60,
                     retries: int = 4) -> List[Dict[str, Any]]:
    """Return [{content_document_id,title,file_extension,file_type,content_size,
    created_by,created_date,shared_with,tab}] for a case. Empty if none.

    Transient empty/garbage responses (network blips, momentary throttle) are
    retried with backoff. SmarteevaAuthError is raised only on a *clear*
    invalid-session signal, or when transient failures persist past all retries."""
    body = _aura_body(sess, record_id).encode("utf-8")
    cmd = ["curl", "-s", "--max-time", str(timeout), AURA_URL,
           "-H", "content-type: application/x-www-form-urlencoded; charset=UTF-8",
           "-H", "origin: " + LIGHTNING,
           "-H", "referer: %s/lightning/r/Inquiry__c/%s/view" % (LIGHTNING, record_id),
           "-H", "user-agent: " + UA,
           "-H", "x-sfdc-lds-endpoints: ApexActionController.execute:"
                 "AttachmentListController.getAttachmantList",
           "-b", sess.cookie, "--data", "@-"]
    raw = ""
    for attempt in range(retries):
        proc = subprocess.run(cmd, input=body, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
        raw = proc.stdout.decode("utf-8", "replace")
        # Clear session-death signal -> stop immediately, no point retrying.
        if "invalidSession" in raw or "INVALID_SESSION" in raw \
                or raw.lstrip()[:1] == "<":
            raise SmarteevaAuthError("Aura session invalid/expired")
        if raw.strip():
            break  # got a non-empty body; parse below
        # Empty body == transient (blip/throttle). Back off and retry.
        if attempt < retries - 1:
            time.sleep(2 * (attempt + 1))
    if not raw.strip():
        raise SmarteevaAuthError(
            "empty Aura response after %d tries (sustained throttle or session)"
            % retries)
    try:
        doc = json.loads(raw)
        action = doc["actions"][0]
    except (ValueError, KeyError, IndexError):
        raise SmarteevaAuthError("unparseable Aura response: " + raw[:160])
    if action.get("state") != "SUCCESS":
        # ERROR state usually means CSRF/session problem.
        raise SmarteevaAuthError("Aura action state=%s" % action.get("state"))
    inner = action["returnValue"]["returnValue"]
    wrapper = json.loads(inner)["wrapper"]
    out: List[Dict[str, Any]] = []
    for tab_key, tab in (("aurora", "auroraContentDocumentLink"),
                         ("rexis", "rexisContentDocumentLink")):
        links = wrapper.get(tab) or []
        for link in links:
            cd = link.get("ContentDocument") or {}
            cdid = link.get("ContentDocumentId") or cd.get("Id")
            if not cdid:
                continue
            out.append({
                "content_document_id": cdid,
                "title": cd.get("Title") or cdid,
                "file_extension": (cd.get("FileExtension") or "").lower(),
                "file_type": cd.get("FileType") or "",
                "content_size": cd.get("ContentSize") or 0,
                "created_by": (cd.get("CreatedBy") or {}).get("Name") or "",
                "created_date": cd.get("CreatedDate") or "",
                "shared_with": (wrapper.get("contentVersionMap") or {}).get(cdid, ""),
                "tab": tab_key,
            })
    return out


# --------------------------------------------------------------------------- #
# step 2: download a file's bytes (shepherd -> file.force.com)
# --------------------------------------------------------------------------- #
def download_file(sess: Session, content_document_id: str, dest: str,
                  timeout: int = 180) -> int:
    """Download one ContentDocument to ``dest``. Returns bytes written.

    Never raises SmarteevaAuthError — a per-file failure must not abort the run
    (session expiry is caught by the per-case list call instead). Raises
    EmptyContentError for empty/link-only packs and RuntimeError for any other
    non-binary response; the caller handles both per-file."""
    url = DOWNLOAD_BASE + content_document_id
    tmp = dest + ".part"
    proc = subprocess.run(
        ["curl", "-s", "-L", "--max-time", str(timeout),
         "-c", sess.jar(), "-b", sess.jar(),
         "-H", "user-agent: " + UA,
         "-H", "referer: " + LIGHTNING + "/",
         url, "-o", tmp,
         "-w", "%{http_code}\t%{content_type}\t%{size_download}"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    meta = proc.stdout.decode("utf-8", "replace").strip().split("\t")
    code = meta[0] if meta else "000"
    ctype = (meta[1] if len(meta) > 1 else "").lower()
    size = int(meta[2]) if len(meta) > 2 and meta[2].isdigit() else 0
    # A valid file is binary. An HTML body is an error/empty/login page.
    if ctype.startswith("text/html") or size == 0:
        snippet = ""
        try:
            with open(tmp, "rb") as fh:
                snippet = fh.read(400).decode("utf-8", "replace")
        except OSError:
            pass
        if os.path.exists(tmp):
            os.remove(tmp)
        if "content pack is empty" in snippet or "cannot be downloaded" in snippet:
            raise EmptyContentError("empty/link-only content pack")
        raise RuntimeError("non-binary response (HTTP %s, %s, %d bytes)"
                           % (code, ctype or "?", size))
    os.replace(tmp, dest)
    return size


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def _iter_cases(cases_dir: str):
    for path in sorted(glob.glob(os.path.join(cases_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                case = json.load(f)
        except (ValueError, OSError):
            continue
        rid = case.get("record_id")
        if rid:
            yield case, rid


LEDGER_NAME = "_processed.txt"


def _load_processed(att_root: str) -> set:
    """Case slugs already fully handled — skipped on resume WITHOUT an API call.

    Sourced from the ledger file plus any existing case dir (a case with a
    download folder was already processed). This avoids re-listing every done
    case (one Aura call each, ~10 min to fast-forward 1,000+ cases) just to reach
    where the last run stopped — which under frequent restarts could consume the
    whole window before any new file is written.

    Set ``SF_LEDGER_ONLY=1`` to source *only* the ledger (skip the dir-scan). A
    case dir merely proves a case was *touched*, not that every file landed — a
    case with a failed download is left out of the ledger on purpose so a later
    resume re-lists it and skip-existing fills the gap. Ledger-only mode is the
    completion pass that actually retries those partial cases."""
    done = set()
    led = os.path.join(att_root, LEDGER_NAME)
    if os.path.exists(led):
        try:
            with open(led, encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        done.add(s)
        except OSError:
            pass
    if os.environ.get("SF_LEDGER_ONLY"):
        return done
    try:
        for name in os.listdir(att_root):
            if name != LEDGER_NAME and os.path.isdir(os.path.join(att_root, name)):
                done.add(name)
    except OSError:
        pass
    return done


def collect(out_dir: str, delay: float = 0.3, limit: int = 0) -> Dict[str, Any]:
    sess = Session.from_env()
    cases_dir = os.path.join(out_dir, "cases")
    att_root = os.path.join(out_dir, "cases", "attachments")
    os.makedirs(att_root, exist_ok=True)
    processed = _load_processed(att_root)
    ledger = open(os.path.join(att_root, LEDGER_NAME), "a", encoding="utf-8")

    stats = {"cases_seen": 0, "cases_with_files": 0, "files_downloaded": 0,
             "files_skipped": 0, "files_empty": 0, "bytes": 0,
             "cases_no_files": 0, "cases_done_skipped": 0, "errors": 0,
             "stopped_on_auth": False}
    try:
        for case, rid in _iter_cases(cases_dir):
            if limit and stats["cases_seen"] >= limit:
                break
            stats["cases_seen"] += 1
            cid = str(case.get("id") or rid)
            cslug = slugify(cid)
            case_dir = os.path.join(att_root, cslug)

            if cslug in processed:        # already handled -> no API call
                stats["cases_done_skipped"] += 1
                continue

            try:
                files = list_attachments(sess, rid)
            except SmarteevaAuthError:
                raise
            except Exception as e:  # noqa: BLE001 - per-case resilience
                print("  [list-fail] %s %s" % (cid, str(e)[:80]))
                stats["errors"] += 1
                continue

            if not files:
                stats["cases_no_files"] += 1
                ledger.write(cslug + "\n")
                ledger.flush()
                processed.add(cslug)
                if stats["cases_seen"] % 50 == 0:
                    print("  %d cases scanned (%d with files, %d files)"
                          % (stats["cases_seen"], stats["cases_with_files"],
                             stats["files_downloaded"]))
                time.sleep(delay)
                continue

            stats["cases_with_files"] += 1
            os.makedirs(case_dir, exist_ok=True)
            case_errors = 0
            for fi in files:
                cdid = fi["content_document_id"]
                # Rexis / link-only packs report 0 bytes and aren't downloadable.
                if not fi["content_size"]:
                    stats["files_empty"] += 1
                    continue
                ext = fi["file_extension"] or "bin"
                base = "%s-%s" % (cdid, slugify(fi["title"], 50))
                dest = os.path.join(case_dir, base + "." + ext)
                meta_path = dest + ".meta.json"
                if os.path.exists(dest) and \
                        os.path.getsize(dest) == fi["content_size"]:
                    stats["files_skipped"] += 1
                    continue
                try:
                    n = download_file(sess, cdid, dest)
                except EmptyContentError:
                    stats["files_empty"] += 1
                    continue
                except Exception as e:  # noqa: BLE001 - per-file resilience
                    print("  [dl-fail] %s/%s %s" % (cid, cdid, str(e)[:80]))
                    stats["errors"] += 1
                    case_errors += 1
                    continue
                write_json(meta_path, {
                    "case_id": cid, "record_id": rid,
                    "source_url": DOWNLOAD_BASE + cdid, **fi,
                    "saved_bytes": n,
                })
                stats["files_downloaded"] += 1
                stats["bytes"] += n
                time.sleep(delay)

            print("  %s: %d file(s) [%d dl, %d skip] (case %d)"
                  % (cid, len(files), stats["files_downloaded"],
                     stats["files_skipped"], stats["cases_seen"]))
            # Mark done only if every file landed — a case with a failed download
            # is left unmarked so a later resume re-lists it and retries the gap.
            if case_errors == 0:
                ledger.write(cslug + "\n")
                ledger.flush()
                processed.add(cslug)
            time.sleep(delay)

    except SmarteevaAuthError as e:
        stats["stopped_on_auth"] = True
        print("\n*** SESSION EXPIRED: %s ***" % e)
        print("Grab a fresh sid cookie + aura.token and re-run the SAME command "
              "— downloaded files are skipped, so it resumes.")
    finally:
        try:
            ledger.close()
        except OSError:
            pass
        if sess._jar_path and os.path.exists(sess._jar_path):
            try:
                os.remove(sess._jar_path)
            except OSError:
                pass
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Download Smarteeva case attachments")
    ap.add_argument("--out", default="data/raw", help="ingestion root (has cases/)")
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between calls")
    ap.add_argument("--limit", type=int, default=0, help="max cases (0=all)")
    args = ap.parse_args(argv)

    stats = collect(args.out, delay=args.delay, limit=args.limit)
    write_json(os.path.join(args.out, "_manifests",
                            "smarteeva_attachments.json"), stats)
    print("\n=== attachments: %d cases, %d with files, %d downloaded "
          "(%d skipped, %d empty), %.1f MB, %d errors%s ===" % (
              stats["cases_seen"], stats["cases_with_files"],
              stats["files_downloaded"], stats["files_skipped"],
              stats["files_empty"], stats["bytes"] / 1e6, stats["errors"],
              " [STOPPED ON AUTH]" if stats["stopped_on_auth"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
