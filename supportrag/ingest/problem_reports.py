"""Parse encrypted cobas / MagNA Pure problem-report ZIPs into Documents.

Each Salesforce case attachment ``*.zip`` is a structured diagnostic export:

  Environment/Instrument_*.csv  -> instrument identity (serial, article, sw)
  Environment/Machine_*.csv     -> host machine / OS
  Software/Software_*.csv        -> component (DLL) versions
  MessageLog/MessageLog_*.csv    -> Warning/Error events (the diagnostic gold)
  AuditTrail/*.csv               -> service & maintenance actions
  TraceLog/TraceLog_*.txt        -> detailed timeline (huge; not indexed wholesale)
  InstrumentCounter/ LPS/ OFS/ Results/ -> telemetry (skipped for retrieval)

The ZIPs are legacy ZipCrypto-encrypted (stdlib ``zipfile`` reads them, no AES
dependency). The password is per instrument -- pulled from the owning case:

  set via env: SUPPORTRAG_ZIP_PWD (6800/8800 family) + SUPPORTRAG_ZIP_PWD_5800

Per report we emit, all linked back to the case + the exact instrument serial:

  * one ``problem_report`` Document: identity + software + an Error/Warning
    digest -> retrievable as "what did case X's instrument actually show".
  * one ``log_event`` Document per DISTINCT Warning/Error message (deduped by a
    normalized signature) -> a log line a user pastes can match a known,
    case-linked error and its resolution.

Pure stdlib (zipfile + csv). Zero network, zero external deps, Python 3.9+.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from typing import Dict, List, Optional, Tuple

from ..models import Document, Source
from .membership import normalize_instrument

# ZIP passwords are NOT stored in the repo — set them in the environment:
#   SUPPORTRAG_ZIP_PWD        (cobas 6800/8800 family)
#   SUPPORTRAG_ZIP_PWD_5800   (cobas 5800)
def _env_pw(name: str) -> Optional[bytes]:
    v = os.environ.get(name)
    return v.encode("utf-8") if v else None


PASSWORDS = {"5800": _env_pw("SUPPORTRAG_ZIP_PWD_5800"),
             "_default": _env_pw("SUPPORTRAG_ZIP_PWD")}

# Cap how many distinct errors we turn into their own log_event docs per report,
# so one noisy report can't dominate the index. The digest still counts them all.
MAX_EVENTS_PER_REPORT = 150


def password_for(instrument: Optional[str]) -> bytes:
    if instrument and "5800" in instrument:
        return PASSWORDS["5800"]
    return PASSWORDS["_default"]


def _read_member(zf: zipfile.ZipFile, name: str, pwd: bytes) -> str:
    """Decode a member as UTF-8 (BOM-tolerant); never raises on bad bytes."""
    raw = zf.read(name, pwd=pwd)
    return raw.decode("utf-8-sig", "replace")


def _first(zf: zipfile.ZipFile, substr: str) -> Optional[str]:
    return next((n for n in zf.namelist() if substr in n), None)


def _kv_csv(text: str) -> Dict[str, str]:
    """Parse a ``Key;Value`` CSV (Machine / Instrument env files)."""
    out: Dict[str, str] = {}
    for row in csv.reader(io.StringIO(text), delimiter=";"):
        if len(row) >= 2 and row[0].strip():
            out[row[0].strip()] = row[1].strip()
    return out


# Normalize a message into a signature for dedup: drop timestamps, GUIDs, hex,
# and bare numbers so "error at 22:23 id=4f.." == "error at 09:10 id=7a..".
_GUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
_TS_RE = re.compile(r"\d{1,2}[-/][A-Za-z]{3,}[-/]\d{2,4}[ T]\d{1,2}:\d{2}(:\d{2})?")
_NUM_RE = re.compile(r"\b\d+\b")
_WS_RE = re.compile(r"\s+")


def _signature(message: str) -> str:
    s = _GUID_RE.sub("", message)
    s = _TS_RE.sub("", s)
    s = _NUM_RE.sub("#", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s[:160]


def _parse_messagelog(text: str) -> List[Dict[str, str]]:
    """MessageLog rows: ts; guid; severity; version; machine; module; message;
    ...; ack_ts; user. Fields are double-quoted and messages span newlines, so
    csv.reader (not str.split) is required."""
    events: List[Dict[str, str]] = []
    reader = csv.reader(io.StringIO(text), delimiter=";", quotechar='"')
    for row in reader:
        if len(row) < 7:
            continue
        sev = row[2].strip()
        if sev not in ("Error", "Warning"):
            continue
        events.append({
            "ts": row[0].strip(),
            "severity": sev,
            "version": row[3].strip() if len(row) > 3 else "",
            "module": row[5].strip() if len(row) > 5 else "",
            "message": row[6].strip(),
        })
    return events


# --- Strategy B: cobas "COMIT" freeform app-logs -------------------------------
# Line shape: [2023-05-04 11:01:50,265][ERROR][Logger:Roche.X.Y][Thread:..][..] msg
_LOGLINE_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\[(?P<level>[A-Z]+)\]"
    r"(?:\[Logger:(?P<logger>[^\]]+)\])?.*?\]\s*(?P<msg>.*)$")
_LEVELS = {"ERROR": "Error", "FATAL": "Error",
           "WARN": "Warning", "WARNING": "Warning"}
_LOG_MEMBER_RE = re.compile(r"\.log(\.\d+)?$", re.I)
_MAX_LOG_BYTES = 5_000_000     # skip giant rotated traces
_MAX_LOGS_PER_ZIP = 60
_MAX_LINES_PER_LOG = 40000


def _parse_app_log(text: str) -> List[Dict[str, str]]:
    events: List[Dict[str, str]] = []
    for i, ln in enumerate(text.splitlines()):
        if i > _MAX_LINES_PER_LOG:
            break
        if not ln.startswith("["):
            continue
        m = _LOGLINE_RE.match(ln)
        if not m:
            continue
        sev = _LEVELS.get(m.group("level"))
        if not sev:
            continue
        events.append({
            "ts": m.group("ts"), "severity": sev,
            "module": (m.group("logger") or "").split(".")[-1],
            "message": m.group("msg").strip(),
        })
    return events


# --- Strategy C: dslogs failures encoded in XML filenames ----------------------
_FAILEDXML_RE = re.compile(r"_([A-Za-z][A-Za-z0-9]+)_\d{8}_\d{6}_Failed\.xml$", re.I)


def _failed_checks(names: List[str]) -> List[str]:
    out = []
    for n in names:
        m = _FAILEDXML_RE.search(n.split("/")[-1])
        if m:
            out.append(m.group(1))
    return out


def parse_zip(zip_path: str, pwd: bytes) -> Dict:
    """Extract identity + software + Error/Warning events from one report ZIP.

    Handles all three observed report layouts: (A) MagNA Pure structured
    ``MessageLog`` CSV; (B) cobas COMIT freeform ``.log`` text; (C) dslogs
    failed-check XML filenames. A + B are mutually exclusive per report; C is
    additive."""
    out: Dict = {"instrument": {}, "machine": {}, "software_count": 0,
                 "software_sample": [], "events": [], "members": 0, "layout": "?"}
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        out["members"] = len(names)
        m = _first(zf, "Environment/Instrument")
        if m:
            out["instrument"] = _kv_csv(_read_member(zf, m, pwd))
        m = _first(zf, "Environment/Machine")
        if m:
            out["machine"] = _kv_csv(_read_member(zf, m, pwd))
        m = _first(zf, "Software/Software")
        if m:
            sw = _kv_csv(_read_member(zf, m, pwd))
            out["software_count"] = len(sw)
            out["software_sample"] = list(sw.items())[:8]

        # (A) structured MessageLog (MagNA Pure) — split across _000, _001, ...
        msglogs = [n for n in sorted(names) if "MessageLog/MessageLog" in n]
        for name in msglogs:
            out["events"].extend(_parse_messagelog(_read_member(zf, name, pwd)))

        # (B) cobas COMIT text app-logs — only when there's no structured log
        if msglogs:
            out["layout"] = "messagelog"
        else:
            scanned = 0
            for name in sorted(names):
                if not _LOG_MEMBER_RE.search(name.split("/")[-1]):
                    continue
                try:
                    if zf.getinfo(name).file_size > _MAX_LOG_BYTES:
                        continue
                    out["events"].extend(_parse_app_log(_read_member(zf, name, pwd)))
                except Exception:  # noqa: BLE001 - skip an unreadable member
                    continue
                scanned += 1
                if scanned >= _MAX_LOGS_PER_ZIP:
                    break
            out["layout"] = "applog" if scanned else "other"

        # (C) failed service-check XML filenames (additive across layouts)
        for chk in _failed_checks(names):
            out["events"].append({"ts": "", "severity": "Error",
                                  "module": "ServiceCheck",
                                   "message": "Service check failed: " + chk})
    return out


def _identity_line(rep: Dict) -> Tuple[str, Dict]:
    inst = rep.get("instrument", {})
    mach = rep.get("machine", {})
    serial = inst.get("SerialNumber") or inst.get("Instrument Name") or "?"
    article = inst.get("ArticleNumber", "?")
    sw = inst.get("Expected Software Version", "?")
    meta = {
        "serial": serial, "article_number": article, "software_version": sw,
        "instrument_name": inst.get("Instrument Name", ""),
        "machine_name": mach.get("Machine Name", ""),
        "os_version": mach.get("OS Version", ""),
    }
    line = "Instrument serial=%s article=%s software=%s; host=%s (%s)" % (
        serial, article, sw, meta["machine_name"], meta["os_version"])
    return line, meta


def report_to_documents(case: Dict, zip_path: str, rep: Dict) -> List[Document]:
    case_id = str(case.get("id") or os.path.basename(os.path.dirname(zip_path)))
    case_instrument = case.get("instrument") or case.get("product") or ""
    uri = case.get("uri") or zip_path
    report_name = os.path.basename(zip_path)
    rid = os.path.splitext(report_name)[0]
    idline, idmeta = _identity_line(rep)

    base_meta = {
        "case_id": case_id,
        "case_instrument": case_instrument,
        "instruments": [normalize_instrument(case_instrument)] if case_instrument else [],
        "country": case.get("country", ""),
        "report_zip": report_name,
        **idmeta,
    }

    # Dedup events by signature; keep first occurrence + a count.
    distinct: Dict[str, Dict] = {}
    n_err = n_warn = 0
    for ev in rep["events"]:
        if ev["severity"] == "Error":
            n_err += 1
        else:
            n_warn += 1
        sig = _signature(ev["message"])
        if sig not in distinct:
            distinct[sig] = {**ev, "count": 0}
        distinct[sig]["count"] += 1
    ranked = sorted(distinct.values(),
                    key=lambda e: (e["severity"] != "Error", -e["count"]))

    docs: List[Document] = []

    # 1) One problem_report summary document.
    digest = ["Problem report %s for support case %s (%s, %s)." % (
        report_name, case_id, case_instrument, case.get("country", "")),
        idline,
        "Software components: %d. Warnings/Errors: %d total (%d errors, %d warnings), %d distinct." % (
            rep["software_count"], n_err + n_warn, n_err, n_warn, len(distinct))]
    for ev in ranked[:30]:
        digest.append("- [%s] %s: %s (x%d)" % (
            ev["severity"], ev["module"] or "-",
            _WS_RE.sub(" ", ev["message"])[:220], ev["count"]))
    docs.append(Document(source=Source(
        id="report:%s:%s" % (case_id, rid), type="problem_report",
        title="Problem report %s - %s" % (rid, case_instrument or "instrument"),
        uri=uri,
        meta={**base_meta, "errors": n_err, "warnings": n_warn,
              "distinct_events": len(distinct)},
    ), text="\n".join(digest)))

    # 2) One log_event document per distinct Error/Warning (bounded).
    for i, ev in enumerate(ranked[:MAX_EVENTS_PER_REPORT]):
        text = ("[%s] module=%s (seen %dx in case %s, instrument %s)\n%s" % (
            ev["severity"], ev["module"] or "-", ev["count"], case_id,
            case_instrument, ev["message"]))
        docs.append(Document(source=Source(
            id="logevent:%s:%s:%d" % (case_id, rid, i), type="log_event",
            title="%s - %s" % (ev["severity"], (ev["module"] or ev["message"][:60])),
            uri=uri,
            meta={**base_meta, "severity": ev["severity"], "module": ev["module"],
                  "occurrences": ev["count"], "signature": _signature(ev["message"])},
        ), text=text))
    return docs


def _case_for_zip(zip_path: str, cases_dir: str) -> Optional[Dict]:
    slug = os.path.basename(os.path.dirname(zip_path))      # cn-802288 / st-000..
    p = os.path.join(cases_dir, slug + ".json")
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except (ValueError, OSError):
            return None
    return None


def iter_problem_reports(data_dir: str, limit: int = 0):
    """Stream Documents from every case-attachment ZIP (constant memory).

    Yields each report's Documents one ZIP at a time so a 1,800-ZIP / ~32k-doc
    corpus never has to live in memory at once."""
    att_root = os.path.join(data_dir, "cases", "attachments")
    cases_dir = os.path.join(data_dir, "cases")
    n_zip = n_ok = n_fail = 0
    if not os.path.isdir(att_root):
        return
    for case_slug in sorted(os.listdir(att_root)):
        cdir = os.path.join(att_root, case_slug)
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            if not name.lower().endswith(".zip"):
                continue
            zip_path = os.path.join(cdir, name)
            n_zip += 1
            case = _case_for_zip(zip_path, cases_dir) or {"id": case_slug}
            pwd = password_for(case.get("instrument") or case.get("product"))
            try:
                rep = parse_zip(zip_path, pwd)
                for doc in report_to_documents(case, zip_path, rep):
                    yield doc
                n_ok += 1
            except Exception as e:  # noqa: BLE001 - one bad zip can't stop ingest
                n_fail += 1
                print("  [report-fail] %s/%s %s" % (case_slug, name, str(e)[:80]))
            if limit and n_zip >= limit:
                print("  [problem_reports] %d zips -> %d ok, %d fail" % (
                    n_zip, n_ok, n_fail))
                return
    print("  [problem_reports] %d zips -> %d ok, %d fail" % (n_zip, n_ok, n_fail))


def load_problem_reports(data_dir: str, limit: int = 0) -> List[Document]:
    """Eager wrapper around :func:`iter_problem_reports` (tests / small runs)."""
    return list(iter_problem_reports(data_dir, limit=limit))
