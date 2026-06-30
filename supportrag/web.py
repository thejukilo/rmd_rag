"""Tiny local web UI to test the index — read-only, zero egress.

Designed to run WHILE an ingest is in progress without disturbing it:

  * It points at a *snapshot copy* of the index (SUPPORTRAG_INDEX_PATH), so it
    never fights the live writer for the single-process on-disk Qdrant lock.
  * The default "Search" path is retrieval-only: it embeds the query with the
    same bge-m3 already loaded (no GPU model swap) and reads the snapshot. Impact
    on a running embed job is negligible (one tiny request in the queue).
  * "Full answer" is opt-in: it invokes qwen2.5vl, which swaps the GPU model and
    DOES briefly pause a running embed. The page says so.

    SUPPORTRAG_BACKEND=ollama SUPPORTRAG_INDEX_PATH=data/.index_snapshot \
        python -m supportrag.web            # serves http://localhost:5050
"""
from __future__ import annotations

import json
import os

from flask import Flask, Response, jsonify, request

from .config import load_config
from .pipeline import Pipeline, render_answer

app = Flask(__name__)
_cfg = load_config()
_pipe = Pipeline(_cfg)

# --- Authentication ---------------------------------------------------------
# Set SUPPORTRAG_WEB_PASSWORD to require login (HTTP Basic auth). REQUIRED before
# exposing this UI beyond localhost — it serves confidential case data.
_WEB_USER = os.environ.get("SUPPORTRAG_WEB_USER", "support")
_WEB_PASSWORD = os.environ.get("SUPPORTRAG_WEB_PASSWORD")


@app.before_request
def _require_auth():
    if not _WEB_PASSWORD:
        return None  # no password configured -> local/dev only (no gate)
    import hmac
    auth = request.authorization
    if (auth and auth.username == _WEB_USER
            and hmac.compare_digest(auth.password or "", _WEB_PASSWORD)):
        return None
    return Response("Authentication required.", 401,
                    {"WWW-Authenticate": 'Basic realm="cobas support assistant"'})

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cobas support assistant</title><style>
 :root{--bg:#f4f6f9;--card:#fff;--ink:#16202c;--mut:#667;--line:#e4e8ee;--accent:#1565c0;--accent2:#e8f0fb}
 *{box-sizing:border-box}
 body{font:15px/1.6 -apple-system,Segoe UI,Roboto,system-ui,sans-serif;background:var(--bg);color:var(--ink);margin:0}
 .wrap{max-width:920px;margin:0 auto;padding:0 18px 60px}
 header{padding:22px 0 8px}
 header h1{font-size:21px;margin:0;display:flex;align-items:center;gap:10px}
 header .dot{width:9px;height:9px;border-radius:50%;background:#28a745;display:inline-block}
 header .sub{color:var(--mut);font-size:13px;margin-top:3px}
 .bar{position:sticky;top:0;background:var(--bg);padding:12px 0;z-index:5;display:flex;gap:8px;flex-wrap:wrap}
 #q{width:100%;min-height:78px;max-height:60vh;padding:12px 14px;border:1px solid var(--line);border-radius:10px;font:15px/1.5 inherit;background:var(--card);resize:vertical}
 .grow{flex:1}
 select,button{padding:12px;border:1px solid var(--line);border-radius:10px;background:var(--card);cursor:pointer;font-size:14px}
 button.primary{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600}
 button:hover{filter:brightness(.97)} button:active{transform:translateY(1px)}
 .ans{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:8px 0 18px;box-shadow:0 1px 3px rgba(20,30,50,.04)}
 .ans h3{font-size:16px;margin:14px 0 6px} .ans h4{font-size:14px;margin:12px 0 4px;color:var(--mut)}
 .ans p{margin:8px 0} .ans ol,.ans ul{margin:8px 0;padding-left:22px} .ans li{margin:4px 0}
 .ans code{background:#f0f2f5;padding:1px 5px;border-radius:5px;font-size:13px}
 .cite{display:inline-block;background:var(--accent2);color:var(--accent);font-size:11px;font-weight:600;border-radius:5px;padding:0 5px;margin:0 1px;vertical-align:1px}
 .refimgs{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px;padding-top:12px;border-top:1px dashed var(--line)}
 .refimgs figure{margin:0;text-align:center} .refimgs img{max-height:150px;border-radius:8px;border:1px solid var(--line)}
 .refimgs figcaption{font-size:11px;color:var(--mut);margin-top:3px}
 .srcs-title{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:6px 0}
 .src{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin:10px 0}
 .src .h{font-weight:600} .badge{font-size:11px;background:#eef1f6;border-radius:6px;padding:2px 7px;margin-left:6px;color:#445}
 .badge.t{background:var(--accent2);color:var(--accent)}
 .score{float:right;color:#9aa;font-size:12px;font-variant-numeric:tabular-nums}
 .imgrow{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
 .imgrow img{max-height:150px;border-radius:8px;border:1px solid var(--line);cursor:zoom-in}
 .snip{color:#54606e;margin-top:6px;font-size:14px;max-height:88px;overflow:hidden;position:relative}
 a.src-link{color:var(--accent);text-decoration:none;font-size:13px} a.src-link:hover{text-decoration:underline}
 .note{color:#a4601a;font-size:13px} .spin{display:inline-block;width:15px;height:15px;border:2px solid #ccd;border-top-color:var(--accent);border-radius:50%;animation:sp .7s linear infinite;vertical-align:-3px;margin-right:7px}
 .bar2{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:0 0 6px;font-size:13px}
 .bar2 .hint{color:var(--mut);font-size:12px} button.ghost{background:transparent;border-color:transparent;color:var(--accent);padding:8px 4px}
 .working{font-weight:600;margin-bottom:8px} ol.stages{list-style:none;padding-left:2px;margin:0}
 ol.stages li{padding:3px 0;color:var(--mut);font-size:13px} ol.stages li.past::before{content:"✓ ";color:#28a745}
 ol.stages li.cur{color:var(--ink);font-weight:500} ol.stages li.cur::before{content:"▸ "}
 @keyframes sp{to{transform:rotate(360deg)}}
 #lb{position:fixed;inset:0;background:rgba(10,15,25,.85);display:none;align-items:center;justify-content:center;z-index:50;cursor:zoom-out}
 #lb img{max-width:92vw;max-height:92vh;border-radius:8px}
</style></head><body><div class="wrap">
<header>
 <h1><span class="dot"></span> cobas support assistant</h1>
 <div class="sub">local · grounded · cites every source — <span id="cnt">…</span></div>
</header>
<div class="bar">
 <textarea id="q" placeholder="Ask a question, or paste log / error lines (multi-line is fine)…  ·  Ctrl+Enter to ask" autofocus></textarea>
</div>
<div class="bar2">
 <select id="inst">
  <option value="">all instruments</option>
  <option>cobas 6800</option><option>cobas 6800 v2</option>
  <option>cobas 8800</option><option>cobas 8800 v2</option><option>cobas 5800</option>
 </select>
 <button class="primary" onclick="ask()">Ask</button>
 <button onclick="search()" title="Matching sources only (no LLM)">Sources</button>
 <button onclick="analyzeMain()" title="Treat the box content as a log and diagnose">Analyse as log</button>
 <span class="grow"></span>
 <input type="file" id="file" accept=".log,.txt,.csv,.zip,image/*" title="problem-report .zip, .log, or an instrument photo">
 <button onclick="analyzeFile()">Analyse file</button>
</div>
<div id="out"></div>
</div>
<div id="lb" onclick="this.style.display='none'"><img id="lbimg"></div>
<script>
function jget(u){return fetch(u).then(r=>r.json())}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function zoom(src){document.getElementById('lbimg').src=src;document.getElementById('lb').style.display='flex'}
// minimal, safe markdown -> html (no external libs)
function md(s){
 s=esc(s);
 s=s.replace(/^###\\s+(.*)$/gm,'<h4>$1</h4>').replace(/^##\\s+(.*)$/gm,'<h3>$1</h3>').replace(/^#\\s+(.*)$/gm,'<h3>$1</h3>');
 s=s.replace(/\\*\\*([^*]+)\\*\\*/g,'<strong>$1</strong>').replace(/`([^`]+)`/g,'<code>$1</code>');
 s=s.replace(/\\[S(\\d+)\\]/g,'<span class="cite" data-s="$1">S$1</span>');
 const out=[];let ol=false,ul=false;
 for(let ln of s.split('\\n')){let m;
  if(m=ln.match(/^\\s*\\d+\\.\\s+(.*)$/)){if(ul){out.push('</ul>');ul=false}if(!ol){out.push('<ol>');ol=true}out.push('<li>'+m[1]+'</li>');continue}
  if(m=ln.match(/^\\s*[-*]\\s+(.*)$/)){if(ol){out.push('</ol>');ol=false}if(!ul){out.push('<ul>');ul=true}out.push('<li>'+m[1]+'</li>');continue}
  if(ol){out.push('</ol>');ol=false}if(ul){out.push('</ul>');ul=false}
  if(ln.trim()==='')continue; if(ln.startsWith('<h'))out.push(ln); else out.push('<p>'+ln+'</p>');
 }
 if(ol)out.push('</ol>');if(ul)out.push('</ul>');
 return out.join('');
}
function imgRow(arr){return arr&&arr.length?`<div class="imgrow">`+arr.map(im=>`<img loading="lazy" onerror="this.remove()" src="/img?path=${encodeURIComponent(im)}" onclick="zoom(this.src)">`).join('')+`</div>`:''}
function srcHtml(r,n){return `<div class="src"><span class="score">${r.score.toFixed(2)}</span>
 ${n?`<span class="cite">S${n}</span> `:''}<span class="h">${esc(r.title)}</span>
 <span class="badge t">${r.type}</span>
 ${r.instruments&&r.instruments.length?`<span class="badge">${esc(r.instruments.join(', '))}</span>`:''}
 ${r.case_id?`<span class="badge">case ${esc(r.case_id)}</span>`:''}
 ${imgRow(r.images)}
 <div class="snip">${esc(r.snippet)}</div>
 ${r.uri?`<a class="src-link" href="${esc(r.uri)}" target="_blank">open source ↗</a>`:''}</div>`}
function inputs(){return {q:document.getElementById('q').value,instrument:document.getElementById('inst').value}}
async function search(){
 const {q,instrument}=inputs(); const out=document.getElementById('out');
 if(!q.trim())return; out.innerHTML='<div class="note"><span class="spin"></span>searching…</div>';
 const d=await jget('/api/search?q='+encodeURIComponent(q)+'&instrument='+encodeURIComponent(instrument));
 out.innerHTML = d.results.length? '<div class="srcs-title">'+d.results.length+' matching sources</div>'+d.results.map((r,i)=>srcHtml(r,i+1)).join('') : '<div class="note">No matches above the relevance threshold.</div>';
}
function renderAnswer(d){
 const out=document.getElementById('out'); const src=d.sources||[];
 const cited=new Set([...(d.answer||'').matchAll(/\\[S(\\d+)\\]/g)].map(m=>+m[1]));
 let refs=[]; src.forEach((s,i)=>{ if(cited.has(i+1)) (s.images||[]).forEach(im=>refs.push({im,n:i+1})); });
 const refHtml = refs.length?`<div class="refimgs">`+refs.slice(0,6).map(o=>`<figure><img loading="lazy" onerror="this.parentNode.remove()" src="/img?path=${encodeURIComponent(o.im)}" onclick="zoom(this.src)"><figcaption>S${o.n}</figcaption></figure>`).join('')+`</div>`:'';
 out.innerHTML='<div class="ans">'+md(d.answer||'(no answer)')+refHtml+'</div>'
   +(src.length?'<div class="srcs-title">sources</div>'+src.map((r,i)=>srcHtml(r,i+1)).join(''):'');
}
function busy(msg){document.getElementById('out').innerHTML='<div class="ans"><span class="spin"></span>'+esc(msg)+'</div>'}
async function postJSON(u,b){return (await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)})).json()}
async function ask(){
 const {q,instrument}=inputs(); if(!q.trim())return; busy('thinking with the local model…');
 try{ renderAnswer(await postJSON('/api/ask',{q,instrument})); }
 catch(e){ document.getElementById('out').innerHTML='<div class="note">request failed: '+esc(''+e)+'</div>'; }
}
async function streamAnalyze(url, opts){
 const out=document.getElementById('out'); const stages=[];
 out.innerHTML='<div class="ans"><span class="spin"></span>starting…</div>';
 let res; try{ res=await fetch(url,opts); }
 catch(e){ out.innerHTML='<div class="note">request failed: '+esc(''+e)+' — is the server on this port still running?</div>'; return; }
 if(!res.body){ try{renderAnswer(await res.json())}catch(_){} return; }
 const reader=res.body.getReader(), dec=new TextDecoder(); let buf='';
 while(true){
  const {value,done}=await reader.read(); if(done)break;
  buf+=dec.decode(value,{stream:true}); const parts=buf.split('\\n'); buf=parts.pop();
  for(const ln of parts){ if(!ln.trim())continue; let m; try{m=JSON.parse(ln)}catch(_){continue}
   if(m.done){ renderAnswer(m); return; }
   if(m.stage){ stages.push(m.stage);
    out.innerHTML='<div class="ans"><div class="working"><span class="spin"></span>Working…</div><ol class="stages">'
      +stages.map((s,i)=>'<li class="'+(i===stages.length-1?'cur':'past')+'">'+esc(s)+'</li>').join('')+'</ol></div>'; }
  }
 }
}
async function analyzeMain(){
 const {q,instrument}=inputs(); if(!q.trim())return;
 streamAnalyze('/api/analyze_log',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:q,instrument})});
}
async function analyzeFile(){
 const f=document.getElementById('file').files[0]; if(!f){alert('Choose a file first');return}
 const isImg=(f.type||'').startsWith('image/');
 const fd=new FormData(); fd.append('file',f); fd.append('instrument',inputs().instrument);
 streamAnalyze(isImg?'/api/analyze_image':'/api/analyze_log',{method:'POST',body:fd});
}
document.getElementById('q').addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')ask()});
jget('/api/info').then(d=>document.getElementById('cnt').textContent=d.chunks.toLocaleString()+' indexed passages');
</script></body></html>"""


_DATA_BASE = os.path.abspath(_cfg.data_dir)


def _clean_uri(uri):
    # The RDKM crawler appended '/overview' (an SPA sub-route) -> wrong page.
    if uri and uri.rstrip("/").endswith("/overview"):
        return uri.rstrip("/")[: -len("/overview")]
    return uri


def _resolve_image(raw):
    """Map an image ref to a path under data_dir, or None if not a local file.

    Handles both real captioned-image paths (``data/raw/cases/.../x.png``) and KB
    markdown refs (``../images/x.jpg`` -> ``data/raw/images/x.jpg``). Remote URLs
    and ``(image omitted)`` placeholders return None."""
    if not raw or raw.startswith("http") or raw.lstrip().startswith("(image"):
        return None
    candidates = [
        raw,                                                   # case/chat photo
        os.path.normpath(os.path.join(_cfg.data_dir, "kb", raw)),   # ../images/x
        os.path.join(_cfg.data_dir, "images", os.path.basename(raw)),
    ]
    for cand in candidates:
        full = os.path.abspath(cand)
        if full.startswith(_DATA_BASE) and os.path.isfile(full):
            return os.path.relpath(full, _DATA_BASE).replace("\\", "/")
    return None


def _src_json(r):
    c = r.chunk
    images = []
    for raw in (c.images or [])[:8]:
        rel = _resolve_image(raw)
        if rel and rel not in images:
            images.append(rel)
        if len(images) >= 4:
            break
    return {"title": c.title, "type": c.source_type, "score": r.score,
            "uri": _clean_uri(c.uri), "snippet": (c.text or "")[:400],
            "instruments": (c.meta or {}).get("instruments") or [],
            "case_id": (c.meta or {}).get("case_id") or "", "images": images}


_THUMB_DIR = os.path.join(_cfg.index_path, "thumbs")
os.makedirs(_THUMB_DIR, exist_ok=True)


@app.route("/img")
def img():
    """Serve a downscaled thumbnail of a local image, sandboxed under data_dir.
    Thumbnails are cached on disk so a 53MB gif is resized only once."""
    import hashlib
    rel = request.args.get("path", "")
    base = os.path.abspath(_cfg.data_dir)
    full = os.path.abspath(os.path.join(base, rel))
    if not full.startswith(base) or not os.path.exists(full):
        return ("not found", 404)
    cache = os.path.join(_THUMB_DIR,
                         hashlib.md5(full.encode("utf-8")).hexdigest() + ".jpg")
    if not os.path.exists(cache):
        try:
            import io
            from PIL import Image
            with Image.open(full) as im:
                try:
                    im.seek(0)
                except Exception:  # noqa: BLE001
                    pass
                im = im.convert("RGB")
                im.thumbnail((400, 400))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=80)
            with open(cache, "wb") as f:
                f.write(buf.getvalue())
        except Exception:  # noqa: BLE001
            return ("error", 500)
    with open(cache, "rb") as f:
        return Response(f.read(), mimetype="image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})


@app.route("/")
def index():
    # no-cache so a stale earlier version of this page can't linger in the browser
    return Response(PAGE, headers={"Cache-Control": "no-store"})


@app.route("/api/info")
def info():
    n = _pipe.store.count() if hasattr(_pipe.store, "count") else 0
    return jsonify({"chunks": n, "backend": _cfg.backend, "index": _cfg.index_path})


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    inst = request.args.get("instrument") or None
    if not q:
        return jsonify({"results": []})
    results = _pipe.retrieve(q, k=request.args.get("k", type=int) or 8,
                             instrument=inst)
    return jsonify({"results": [_src_json(r) for r in results]})


@app.route("/api/ask", methods=["POST"])
def api_ask():
    body = request.get_json(force=True) or {}
    q = (body.get("q") or "").strip()
    inst = body.get("instrument") or None
    if not q:
        return jsonify({"answer": "(empty question)", "sources": []})
    ans = _pipe.ask(q, instrument=inst)
    return jsonify({"answer": ans.text, "sources": [_src_json(r) for r in ans.sources]})


class _Msg:
    """Minimal Answer-shaped object for short-circuit streaming messages."""
    def __init__(self, text):
        self.text = text
        self.sources = []


def _logtext_from_zip(data: bytes) -> str:
    """Extract the log text from an uploaded problem-report ZIP (tries the cobas
    passwords). Concatenates .log files and MessageLog CSVs."""
    import io
    import zipfile
    pwds = [p.encode("utf-8") for p in (os.environ.get("SUPPORTRAG_ZIP_PWD"),
            os.environ.get("SUPPORTRAG_ZIP_PWD_5800")) if p]
    for pwd in pwds:
        parts = []
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for n in zf.namelist():
                    low = n.lower()
                    if (low.endswith(".log") or ".log." in low
                            or "messagelog" in low):
                        try:
                            parts.append(zf.read(n, pwd=pwd)
                                         .decode("utf-8-sig", "replace"))
                        except Exception:  # noqa: BLE001 - wrong pwd / bad member
                            parts = []
                            break
        except zipfile.BadZipFile:
            return ""
        if parts:
            return "\n".join(parts)[:2_000_000]
    return ""


def _stream(iterator, pre_stages=()):
    """Wrap a ('stage'|'result', payload) generator as newline-delimited JSON so
    the browser can show live progress. Final line carries the answer+sources."""
    def gen():
        for s in pre_stages:
            yield json.dumps({"stage": s}) + "\n"
        try:
            for kind, payload in iterator:
                if kind == "stage":
                    yield json.dumps({"stage": payload}) + "\n"
                else:
                    yield json.dumps({
                        "done": True, "answer": payload.text,
                        "sources": [_src_json(r) for r in payload.sources]}) + "\n"
        except Exception as e:  # noqa: BLE001 - surface server errors to the UI
            yield json.dumps({"done": True,
                              "answer": "Analysis failed: %s" % e,
                              "sources": []}) + "\n"
    return Response(gen(), mimetype="application/x-ndjson")


@app.route("/api/analyze_log", methods=["POST"])
def api_analyze_log():
    inst, text, pre = None, "", []
    if "file" in request.files:
        f = request.files["file"]
        inst = request.form.get("instrument") or None
        data = f.read()
        if f.filename.lower().endswith(".zip"):
            pre = ["Decrypting and reading the problem-report ZIP (%d KB)…"
                   % (len(data) // 1024)]
            text = _logtext_from_zip(data)
            if not text:
                return _stream(iter([("result", _Msg("Could not read the ZIP "
                               "(wrong password or not a problem report)."))]))
        else:
            text = data.decode("utf-8-sig", "replace")
    else:
        body = request.get_json(force=True) or {}
        text = body.get("text") or ""
        inst = body.get("instrument") or None
    if not text.strip():
        return _stream(iter([("result", _Msg("(no log content provided)"))]))
    return _stream(_pipe.analyze_log_iter(text, instrument=inst), pre_stages=pre)


@app.route("/api/analyze_image", methods=["POST"])
def api_analyze_image():
    if "file" not in request.files:
        return _stream(iter([("result", _Msg("(no image uploaded)"))]))
    import tempfile
    f = request.files["file"]
    q = request.form.get("q") or ""
    suffix = os.path.splitext(f.filename)[1] or ".png"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(f.read())
    tmp.close()

    def cleanup_iter():
        try:
            for item in _pipe.analyze_image_iter(tmp.name, question=q):
                yield item
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
    return _stream(cleanup_iter(), pre_stages=["Uploading image…"])


def main():
    port = int(os.environ.get("SUPPORTRAG_WEB_PORT", "5050"))
    host = os.environ.get("SUPPORTRAG_WEB_HOST", "127.0.0.1")
    # Safety: never bind to a non-localhost interface without a password — the UI
    # serves confidential case data.
    if host not in ("127.0.0.1", "localhost") and not _WEB_PASSWORD:
        raise SystemExit(
            "Refusing to bind to %s without SUPPORTRAG_WEB_PASSWORD set.\n"
            "This UI serves confidential data. Set a password first:\n"
            '  $env:SUPPORTRAG_WEB_PASSWORD="a-strong-password"' % host)
    auth = "PASSWORD-PROTECTED" if _WEB_PASSWORD else "NO AUTH (localhost only)"
    print("cobas support assistant -> http://%s:%d  [%s]  (index: %s, backend: %s)"
          % (host, port, auth, _cfg.index_path, _cfg.backend))
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
