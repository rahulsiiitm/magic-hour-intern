"""A throwaway local website for trying the templates the way a user would.

It is a stand-in for the product's upload page, built only on the public JSON
API (``magic_hour_subtitles.api``): the page builds its pickers from
``template_catalog()``, uploads a video, runs ``render()`` and plays back the
result. Nothing here defines runtime behaviour.

    python -m scripts.diagnostics.serve_test_site [--port 8765] [--work-dir .tmp/test-site]

Renders run one at a time (a 4 GB GPU cannot share); extra jobs wait their
turn. The server binds to 127.0.0.1 only and keeps uploads and results under
``--work-dir`` (ignored by git).
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from magic_hour_subtitles import api

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
_ID = re.compile(r"^[0-9a-f]{12}$")
_RENDER_LOCK = threading.Lock()  # one render at a time: the GPU is shared
_JOBS: dict[str, dict] = {}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Caption templates test site</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#111;color:#eee}
main{max-width:980px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px} p.sub{color:#999;margin:0 0 20px}
section{background:#1b1b1b;border:1px solid #2c2c2c;border-radius:10px;padding:16px;margin-bottom:16px}
h2{font-size:15px;margin:0 0 12px;color:#bbb;text-transform:uppercase;letter-spacing:.06em}
label{display:block;margin:10px 0 4px;color:#aaa} select,input[type=file],input[type=text]{width:100%;padding:8px;
background:#111;color:#eee;border:1px solid #333;border-radius:6px;box-sizing:border-box}
input[type=color]{width:60px;height:34px;background:#111;border:1px solid #333;border-radius:6px}
button{background:#95fe1a;color:#111;border:0;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer}
button:disabled{background:#444;color:#888;cursor:not-allowed}
.row{display:flex;gap:16px;flex-wrap:wrap}.row>div{flex:1;min-width:200px}
.tpl{display:flex;flex-wrap:wrap;gap:8px}.tpl button{background:#262626;color:#eee;border:1px solid #333;font-weight:500}
.tpl button.on{border-color:#95fe1a;color:#95fe1a}.tpl button.off{opacity:.4}
.msg{padding:10px;border-radius:6px;margin-top:10px;white-space:pre-wrap}
.err{background:#3a1515;color:#ffb4b4}.warn{background:#3a3115;color:#ffe08a}.ok{background:#15321a;color:#a8f0b4}
video{width:100%;max-height:520px;background:#000;border-radius:8px}
.bar{height:8px;background:#2a2a2a;border-radius:4px;overflow:hidden}.bar>i{display:block;height:100%;width:0;background:#95fe1a}
small{color:#888}
</style></head><body><main>
<h1>Caption templates</h1><p class="sub">Local test site: upload a video, pick a template, get captions.</p>

<section><h2>1. Upload</h2>
<input type="file" id="file" accept="video/*"><div id="uploadmsg"></div>
<video id="original" controls style="display:none;margin-top:12px"></video></section>

<section><h2>2. Choose a template</h2><div class="tpl" id="templates"></div>
<div class="row"><div><label>Look</label><select id="look"></select></div>
<div><label>Platform safe area</label><select id="platform"><option value="">All feeds (default)</option>
<option>tiktok</option><option>reels</option><option>shorts</option></select></div>
<div><label>Spoken language</label><input type="text" id="language" value="auto"></div></div>
<div id="controls" class="row"></div><small id="tplnote"></small></section>

<section><h2>3. Process</h2><button id="go" disabled>Add captions</button>
<div class="bar" style="margin-top:12px"><i id="barfill"></i></div><div id="status" class="msg" style="display:none"></div></section>

<section id="resultbox" style="display:none"><h2>4. Result</h2><video id="result" controls></video>
<p><a id="dl" href="#" style="color:#95fe1a">Download MP4</a> · <a id="srt" href="#" style="color:#95fe1a">SRT</a></p>
<div id="resultmsg"></div></section>

<script>
const $=id=>document.getElementById(id);let catalog=null,uploadId=null,tpl=null;
const ctrlLabels={font:'Font',highlight_font:'Highlight font',text_color:'Text colour',highlight_color:'Highlight colour',border_color:'Border colour'};
async function init(){catalog=await (await fetch('/api/catalog')).json();const box=$('templates');
 for(const t of catalog.templates){const b=document.createElement('button');b.textContent=t.label+(t.status==='draft'?' (draft)':'');
  b.className=t.available?'':'off';b.title=t.available?'':t.unavailable.message;b.onclick=()=>pick(t,b);b.dataset.id=t.id;box.appendChild(b)}
 const first=catalog.templates.find(t=>t.available);if(first)pick(first,box.querySelector(`[data-id=${first.id}]`))}
function pick(t,btn){tpl=t;document.querySelectorAll('#templates button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');
 const look=$('look');look.innerHTML='';(t.looks.length?t.looks:['default']).forEach(l=>{const o=document.createElement('option');o.textContent=l;look.appendChild(o)});
 const c=$('controls');c.innerHTML='';
 for(const k of t.controls){const d=document.createElement('div');let h=`<label>${ctrlLabels[k]||k}</label>`;
  if(k.endsWith('font')){h+=`<select data-k="${k}"><option value="">Template default</option>`+catalog.fonts.map(f=>`<option value="${f.id}">${f.label}</option>`).join('')+'</select>'}
  else{h+=`<div style="display:flex;gap:8px;align-items:center"><input type="color" data-k="${k}" value="#ffffff" disabled><label style="margin:0"><input type="checkbox" data-use="${k}"> change</label></div>`}
  d.innerHTML=h;c.appendChild(d)}
 c.querySelectorAll('[data-use]').forEach(cb=>cb.onchange=()=>{c.querySelector(`input[data-k=${cb.dataset.use}]`).disabled=!cb.checked});
 $('tplnote').textContent=t.available?(t.needs_person_matte?'Puts words behind the speaker (needs the person-matte model).':''):'Unavailable on this worker: '+t.unavailable.message;
 $('go').disabled=!(uploadId&&t.available)}
$('file').onchange=async e=>{const f=e.target.files[0];if(!f)return;uploadId=null;$('go').disabled=true;
 $('uploadmsg').innerHTML='<div class="msg">Uploading '+f.name+' ('+(f.size/1048576).toFixed(1)+' MB)…</div>';
 const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f});const j=await r.json();
 if(!r.ok){$('uploadmsg').innerHTML='<div class="msg err">'+j.error+'</div>';return}
 uploadId=j.upload_id;$('uploadmsg').innerHTML='<div class="msg ok">Uploaded '+f.name+'</div>';
 const v=$('original');v.src='/files/'+uploadId+'/'+j.stored;v.style.display='block';$('go').disabled=!(tpl&&tpl.available)};
$('go').onclick=async()=>{const ov={};document.querySelectorAll('#controls [data-k]').forEach(el=>{const k=el.dataset.k;
  if(k.endsWith('font')){if(el.value)ov[k]=el.value}else if(!el.disabled)ov[k]=el.value});
 const body={upload_id:uploadId,template:tpl.id,look:$('look').value==='default'?null:$('look').value,
  overrides:Object.keys(ov).length?ov:null,platform:$('platform').value||null,language:$('language').value||'auto'};
 $('go').disabled=true;$('resultbox').style.display='none';show('Queued…');bar(2);
 const r=await fetch('/api/render',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const j=await r.json();if(!r.ok){show(j.error,'err');$('go').disabled=false;return}poll(j.job_id)};
function show(t,c){const s=$('status');s.style.display='block';s.className='msg '+(c||'');s.textContent=t}
function bar(p){$('barfill').style.width=Math.max(0,Math.min(100,p))+'%'}
async function poll(id){const j=await (await fetch('/api/job/'+id)).json();
 if(j.state==='queued'||j.state==='running'){const p=j.total?100*j.current/j.total:5;bar(p);
  show((j.state==='queued'?'Waiting for the worker… ':'Processing: ')+(j.stage||'')+(j.total?` (${j.current}/${j.total})`:'')+'  '+j.elapsed+'s');
  return setTimeout(()=>poll(id),1000)}
 $('go').disabled=false;const r=j.result;
 if(!r||r.status!=='ok'){bar(0);show((r&&r.error?r.error.code+': '+r.error.message:'Job failed'),'err');return}
 bar(100);show('Done in '+r.elapsed_seconds+'s','ok');$('resultbox').style.display='block';
 const v=$('result');v.src='/files/'+id+'/out.mp4?'+Date.now();$('dl').href=v.src;$('dl').download='captioned.mp4';
 $('srt').href=r.srt?'/files/'+id+'/out.srt':'#';
 let h='';(r.warnings||[]).forEach(w=>h+='<div class="msg warn">'+w+'</div>');
 h+='<div class="msg"><small>'+JSON.stringify({words:r.words,video_seconds:r.video_seconds,reused:r.reused,quality:r.quality&&r.quality.passed},null,0)+'</small></div>';
 $('resultmsg').innerHTML=h}
init();
</script></main></body></html>"""


def _json(handler: BaseHTTPRequestHandler, status: int, payload: dict) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _run_job(job_id: str, request: dict) -> None:
    job = _JOBS[job_id]
    with _RENDER_LOCK:
        job.update(state="running", started=time.time())

        def progress(stage: str, current: int, total: int) -> None:
            job.update(stage=stage, current=current, total=total)

        try:
            job["result"] = api.render(request, progress=progress)
        except Exception as exc:  # A site must show a failure, not hang the page.
            job["result"] = {"status": "failed", "error": {"code": "RENDER_FAILED", "message": f"{type(exc).__name__}: {exc}"}}
        job["state"] = "done"
        job["finished"] = time.time()


class Handler(BaseHTTPRequestHandler):
    work_dir: Path = Path(".tmp/test-site")
    catalog: dict = {}

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

    # -- GET ---------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body = PAGE.encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/catalog":
            _json(self, 200, self.catalog)
        elif path.startswith("/api/job/"):
            self._job_status(path.rsplit("/", 1)[1])
        elif path.startswith("/files/"):
            self._serve_file(unquote(path))
        else:
            _json(self, 404, {"error": "Not found"})

    def _job_status(self, job_id: str) -> None:
        job = _JOBS.get(job_id)
        if not job:
            return _json(self, 404, {"error": "Unknown job"})
        end = job.get("finished") or time.time()
        payload = {"state": job["state"], "stage": job.get("stage"), "current": job.get("current", 0),
                   "total": job.get("total", 0), "elapsed": round(end - job["created"], 1)}
        if job["state"] == "done":
            payload["result"] = job["result"]
        _json(self, 200, payload)

    def _serve_file(self, path: str) -> None:
        parts = path.split("/")  # ['', 'files', id, name]
        if len(parts) != 4 or not _ID.match(parts[2]) or "/" in parts[3] or ".." in parts[3]:
            return _json(self, 404, {"error": "Not found"})
        target = self.work_dir / parts[2] / parts[3]
        if not target.is_file():
            return _json(self, 404, {"error": "Not found"})
        size = target.stat().st_size
        start, end, status = 0, size - 1, HTTPStatus.OK
        match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match and (match.group(1) or match.group(2)):  # browsers seek video with Range requests
            if match.group(1):
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        kind = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm", ".srt": "text/plain; charset=utf-8"}
        self.send_response(status)
        self.send_header("Content-Type", kind.get(target.suffix.lower(), "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with target.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = handle.read(min(1 << 20, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)

    # -- POST --------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/upload":
            self._upload()
        elif self.path == "/api/render":
            self._start_render()
        else:
            _json(self, 404, {"error": "Not found"})

    def _upload(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            return _json(self, 413, {"error": f"Upload must be 1 byte to {MAX_UPLOAD_BYTES // 1048576} MB."})
        name = Path(unquote(self.headers.get("X-Filename", "video.mp4"))).name
        suffix = Path(name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".m4v", ".webm", ".mkv"}:
            return _json(self, 415, {"error": f"Unsupported file type '{suffix or name}'. Use mp4, mov, m4v, webm or mkv."})
        upload_id = uuid.uuid4().hex[:12]
        folder = self.work_dir / upload_id
        folder.mkdir(parents=True)
        stored = f"input{suffix}"
        remaining = length
        with (folder / stored).open("wb") as out:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                out.write(chunk)
                remaining -= len(chunk)
        if remaining:
            return _json(self, 400, {"error": "Upload ended early."})
        _json(self, 200, {"upload_id": upload_id, "stored": stored, "bytes": length})

    def _start_render(self) -> None:
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            return _json(self, 400, {"error": "Body is not JSON."})
        upload_id = str(body.get("upload_id", ""))
        if not _ID.match(upload_id):
            return _json(self, 400, {"error": "Upload a video first."})
        inputs = sorted((self.work_dir / upload_id).glob("input.*"))
        if not inputs:
            return _json(self, 400, {"error": "Upload a video first."})
        job_id = uuid.uuid4().hex[:12]
        folder = self.work_dir / job_id
        folder.mkdir(parents=True)
        request = {"schema": api.REQUEST_SCHEMA, "input_video": str(inputs[0].resolve()),
                   "output_video": str((folder / "out.mp4").resolve()), "template": body.get("template"),
                   "look": body.get("look"), "overrides": body.get("overrides"), "platform": body.get("platform"),
                   "language": body.get("language") or "auto"}
        _JOBS[job_id] = {"state": "queued", "created": time.time(), "request": request}
        threading.Thread(target=_run_job, args=(job_id, request), daemon=True).start()
        _json(self, 200, {"job_id": job_id})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--work-dir", type=Path, default=Path(".tmp/test-site"),
                        help="Uploads and results (keep it inside an ignored folder).")
    args = parser.parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    Handler.work_dir = args.work_dir.resolve()
    Handler.catalog = api.template_catalog()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Test site on http://127.0.0.1:{args.port}  (work dir {Handler.work_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
