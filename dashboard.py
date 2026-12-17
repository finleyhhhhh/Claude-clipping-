#!/usr/bin/env python3
"""
Clipping application: create clips from a video URL and keep them in a
persistent Videos Library (folders, thumbnails, previews, MP4 + ZIP export).
Nothing is ever published anywhere: everything is manual export.

Standard library only. Binds to 127.0.0.1 and rejects foreign Host/Origin headers.

    python3 hfcheck.py      # verify HF_TOKEN + connection (never prints it)
    python3 dashboard.py    # open http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from envload import hf_token_configured, load_env  # noqa: E402

ENV_WARNINGS = load_env()  # HF_TOKEN comes from .env / the environment, never from code

RUNS = Path(os.environ.get("RUNS_DIR", HERE / "runs")).resolve()
DATA = Path(os.environ.get("DATA_DIR", HERE / "data")).resolve()
PIPELINE = os.environ.get("PIPELINE_SCRIPT", str(HERE / "pipeline.py"))
HOST, PORT = "127.0.0.1", int(os.environ.get("PORT", "8000"))
ID_RE = re.compile(r"^[0-9a-f]{12}$")
LOCK = threading.RLock()
PROCS: dict[str, subprocess.Popen] = {}
DB: sqlite3.Connection


# ------------------------------------------------------------------ database
def init_db():
    global DB
    DATA.mkdir(parents=True, exist_ok=True)
    DB = sqlite3.connect(DATA / "library.db", check_same_thread=False)
    DB.row_factory = sqlite3.Row
    DB.executescript("""
    CREATE TABLE IF NOT EXISTS folders(
        id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, created REAL);
    CREATE TABLE IF NOT EXISTS clips(
        id INTEGER PRIMARY KEY, job_id TEXT NOT NULL, idx INTEGER NOT NULL,
        folder_id INTEGER REFERENCES folders(id) ON DELETE SET NULL,
        source_title TEXT, source_url TEXT, status TEXT NOT NULL,
        file TEXT, thumb TEXT, duration REAL, size INTEGER,
        start REAL, end REAL, transcript TEXT, created REAL,
        UNIQUE(job_id, idx));
    """)
    have = {r["name"] for r in DB.execute("PRAGMA table_info(clips)")}
    for col, typ in (("score", "INTEGER"), ("title", "TEXT"), ("hashtags", "TEXT"),
                     ("signals", "TEXT"), ("reasons", "TEXT"), ("bonus", "INTEGER")):
        if col not in have:  # upgrade a library created before scoring existed
            DB.execute(f"ALTER TABLE clips ADD COLUMN {col} {typ}")
    DB.commit()


def q(sql, *a):
    with LOCK:
        return DB.execute(sql, a).fetchall()


def run(sql, *a):
    with LOCK:
        cur = DB.execute(sql, a)
        DB.commit()
        return cur


def folder_id(name: str) -> int:
    name = name.strip()[:80] or "Unsorted"
    with LOCK:
        row = DB.execute("SELECT id FROM folders WHERE name=?", (name,)).fetchone()
        if row:
            return row["id"]
        return run("INSERT INTO folders(name,created) VALUES(?,?)", name, time.time()).lastrowid


# ------------------------------------------------------------------ job files
def meta_path(jid): return RUNS / jid / "job.json"


def read_meta(jid):
    try:
        return json.loads(meta_path(jid).read_text())
    except (OSError, ValueError):
        return None


def write_meta(jid, **upd):
    with LOCK:
        cur = read_meta(jid) or {}
        cur.update(upd)
        meta_path(jid).write_text(json.dumps(cur))


def redact(text: str) -> str:
    """Belt and braces: never show the token even if some library logged it."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    return text.replace(tok, "[hidden]") if len(tok) > 8 else text


def job_view(jid):
    j = read_meta(jid)
    if not j:
        return None
    d = RUNS / jid
    try:
        info = json.loads((d / "source.info.json").read_text())
    except (OSError, ValueError):
        info = {}
    j["title"] = info.get("title") or j.get("url")
    try:
        j["log"] = redact((d / "log.txt").read_text(errors="replace")[-3000:])
    except OSError:
        j["log"] = ""
    return j


# ------------------------------------------------------------------ media helpers
def probe_duration(f: Path) -> float | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", str(f)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def make_thumb(video: Path, out: Path, dur: float | None) -> bool:
    out.parent.mkdir(exist_ok=True)
    t = str(min(1.0, (dur or 2) / 2))
    try:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", t, "-i", str(video),
                        "-frames:v", "1", "-vf", "scale=-2:480", str(out)],
                       check=True, timeout=60)
        return out.is_file()
    except (OSError, subprocess.SubprocessError):
        return False


# ------------------------------------------------------------------ library sync
def sync_job(jid: str):
    """Mirror a job's clips.json into the library. Idempotent; keeps user edits."""
    meta = read_meta(jid)
    if not meta:
        return
    d = RUNS / jid
    try:
        entries = json.loads((d / "clips.json").read_text())
    except (OSError, ValueError):
        entries = []
    try:
        info = json.loads((d / "source.info.json").read_text())
    except (OSError, ValueError):
        info = {}
    src_title = info.get("title") or meta.get("url", "")
    terminal = meta.get("status") in ("done", "failed", "cancelled", "dismissed")
    all_final = True
    for i, e in enumerate(entries, 1):
        row = q("SELECT * FROM clips WHERE job_id=? AND idx=?", jid, i)
        if row and row[0]["status"] == "deleted":
            continue
        status = e.get("status", "ready")
        if status != "ready" and terminal:
            status = "failed"
        f = (d / e["file"]) if e.get("file") else None
        if status == "ready" and not (f and f.is_file()):
            status = "processing" if not terminal else "failed"
        if not row:
            fname = (meta.get("folder") or info.get("uploader") or "Unsorted")
            run("""INSERT INTO clips(job_id,idx,folder_id,source_title,source_url,status,
                   start,end,transcript,created,score,title,hashtags,signals,reasons,bonus)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                jid, i, folder_id(fname), src_title, meta.get("url"), status,
                e.get("start"), e.get("end"), e.get("transcript", ""), time.time(),
                e.get("score"), e.get("title"), json.dumps(e.get("hashtags") or []),
                json.dumps(e.get("signals") or {}), json.dumps(e.get("reasons") or []),
                e.get("bonus") or 0)
            row = q("SELECT * FROM clips WHERE job_id=? AND idx=?", jid, i)
        r = row[0]
        if status == "ready" and (r["status"] != "ready" or not r["thumb"]):
            dur = probe_duration(f)
            thumb = d / "thumbs" / (Path(e["file"]).stem + ".jpg")
            ok = make_thumb(f, thumb, dur)
            run("UPDATE clips SET status='ready',file=?,thumb=?,duration=?,size=? WHERE id=?",
                str(f.relative_to(RUNS)), str(thumb.relative_to(RUNS)) if ok else None,
                dur, f.stat().st_size, r["id"])
        elif status != r["status"]:
            run("UPDATE clips SET status=? WHERE id=?", status, r["id"])
        if status == "processing":
            all_final = False
    if terminal and all_final:
        write_meta(jid, synced=True)


def sync_loop():
    while True:
        try:
            for p in list(RUNS.iterdir()):
                if ID_RE.match(p.name) and (m := read_meta(p.name)) and not m.get("synced"):
                    sync_job(p.name)
        except Exception as e:  # never let the loop die
            print("sync error:", type(e).__name__, e)
        time.sleep(2)


# ------------------------------------------------------------------ jobs
def run_job(jid: str, args: list[str]):
    d = RUNS / jid
    write_meta(jid, status="running", started=time.time())
    try:
        with open(d / "log.txt", "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", PIPELINE, "process", *args, "--run-dir", str(d)],
                stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
            PROCS[jid] = proc
            code = proc.wait()
        if (read_meta(jid) or {}).get("status") != "cancelled":
            write_meta(jid, status="done" if code == 0 else "failed", finished=time.time())
    except Exception as e:
        write_meta(jid, status="failed", error=str(e))
    finally:
        PROCS.pop(jid, None)


def int_in(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def create_job(body):
    url = str(body.get("url", "")).strip()
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.netloc:
        return 400, {"error": "Enter a full http(s) video URL."}
    if not hf_token_configured():
        return 400, {"error": "HF_TOKEN is not configured. Add it to .env and restart."}
    mx = int_in(body.get("max_clips"), 1, 20, 5)
    lo = int_in(body.get("min_len"), 5, 300, 20)
    hi = int_in(body.get("max_len"), lo, 900, 90)
    jid = uuid.uuid4().hex[:12]
    (RUNS / jid).mkdir(parents=True)
    write_meta(jid, id=jid, url=url, status="queued", created=time.time(),
               folder=str(body.get("folder") or "").strip()[:80])
    threading.Thread(target=run_job, daemon=True, args=(
        jid, [url, "--max-clips", str(mx), "--min-len", str(lo), "--max-len", str(hi)])).start()
    return 201, {"id": jid}


# ------------------------------------------------------------------ queries
def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", s).strip(" ._")[:60] or "clip"


def clip_dict(r):
    return {"id": r["id"], "job_id": r["job_id"], "idx": r["idx"], "folder_id": r["folder_id"],
            "source": r["source_title"], "status": r["status"], "duration": r["duration"],
            "size": r["size"], "has_thumb": bool(r["thumb"]), "transcript": r["transcript"],
            "start": r["start"], "end": r["end"], "created": r["created"],
            "score": r["score"], "title": r["title"], "bonus": r["bonus"] or 0,
            "hashtags": json.loads(r["hashtags"] or "[]"),
            "signals": json.loads(r["signals"] or "{}"),
            "reasons": json.loads(r["reasons"] or "[]")}


def library(folder: str, source: str, sort: str = "score"):
    where, args = ["status!='deleted'"], []
    if folder == "none":
        where.append("folder_id IS NULL")
    elif folder.isdigit():
        where.append("folder_id=?"); args.append(int(folder))
    if ID_RE.match(source or ""):
        where.append("job_id=?"); args.append(source)
    order = "COALESCE(score,-1) DESC, created DESC" if sort == "score" else "created DESC, idx"
    clips = q(f"SELECT * FROM clips WHERE {' AND '.join(where)} ORDER BY {order}", *args)
    folders = [dict(r) for r in q("""SELECT f.id,f.name,COUNT(c.id) AS count FROM folders f
        LEFT JOIN clips c ON c.folder_id=f.id AND c.status!='deleted'
        GROUP BY f.id ORDER BY f.name COLLATE NOCASE""")]
    unfiled = q("SELECT COUNT(*) n FROM clips WHERE folder_id IS NULL AND status!='deleted'")[0]["n"]
    total = q("SELECT COUNT(*) n FROM clips WHERE status!='deleted'")[0]["n"]
    sources = [dict(r) for r in q("""SELECT job_id,source_title AS title,COUNT(*) AS count
        FROM clips WHERE status!='deleted' GROUP BY job_id ORDER BY MAX(created) DESC""")]
    jobs = [v for p in sorted(RUNS.iterdir(), reverse=True) if ID_RE.match(p.name)
            and (v := job_view(p.name)) and v["status"] in ("queued", "running", "failed", "cancelled")]
    return {"folders": folders, "unfiled": unfiled, "total": total, "sources": sources,
            "clips": [clip_dict(c) for c in clips], "jobs": jobs}


def remove_clip_files(r):
    for rel in (r["file"], r["thumb"]):
        if rel:
            (RUNS / rel).unlink(missing_ok=True)


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    server_version = "ClipLibrary/1"

    def log_message(self, *a): pass

    def _guard(self) -> bool:
        """Block DNS-rebinding and cross-site requests to this local server."""
        host = (self.headers.get("Host") or "").lower()
        if host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            self._json(403, {"error": "forbidden host"}); return False
        origin = self.headers.get("Origin")
        if origin and origin.lower() not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            self._json(403, {"error": "forbidden origin"}); return False
        return True

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._guard():
            return
        u = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        path = u.path
        if path == "/":
            data = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
        elif path == "/api/status":  # booleans only: the token itself is never sent
            self._json(200, {"hf_token_configured": hf_token_configured(),
                             "ffmpeg": bool(shutil.which("ffmpeg"))})
        elif path == "/api/library":
            self._json(200, library(qs.get("folder", "all"), qs.get("source", ""), qs.get("sort", "score")))
        elif m := re.match(r"^/(media|thumb)/(\d+)$", path):
            r = q("SELECT * FROM clips WHERE id=? AND status='ready'", int(m[2]))
            if not r:
                return self._json(404, {"error": "not found"})
            rel = r[0]["file"] if m[1] == "media" else r[0]["thumb"]
            name = f"{safe_name(r[0]['title'] or r[0]['source_title'] or 'clip')}_clip{r[0]['idx']:02d}.mp4"
            self.serve_file(RUNS / rel if rel else None, name if "download" in qs else None)
        elif path == "/api/zip":
            self.send_zip(qs)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._guard():
            return
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._json(415, {"error": "json required"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(min(n, 65536)) or b"{}")
        except ValueError:
            return self._json(400, {"error": "bad json"})
        path = urlparse(self.path).path
        try:
            self._json(*self.route(path, body))
        except Exception as e:
            self._json(500, {"error": type(e).__name__})

    def route(self, path, body):
        if path == "/api/jobs":
            return create_job(body)
        if path == "/api/folders":
            name = str(body.get("name", "")).strip()
            return (201, {"id": folder_id(name)}) if name else (400, {"error": "name required"})
        if m := re.match(r"^/api/folders/(\d+)/(rename|delete)$", path):
            fid = int(m[1])
            if m[2] == "rename":
                name = str(body.get("name", "")).strip()[:80]
                if not name:
                    return 400, {"error": "name required"}
                try:
                    run("UPDATE folders SET name=? WHERE id=?", name, fid)
                except sqlite3.IntegrityError:
                    return 409, {"error": "a folder with that name exists"}
            else:  # clips are kept, they just become unfiled
                run("UPDATE clips SET folder_id=NULL WHERE folder_id=?", fid)
                run("DELETE FROM folders WHERE id=?", fid)
            return 200, {"ok": True}
        if m := re.match(r"^/api/clips/(\d+)/(move|delete)$", path):
            rows = q("SELECT * FROM clips WHERE id=? AND status!='deleted'", int(m[1]))
            if not rows:
                return 404, {"error": "not found"}
            if m[2] == "move":
                fid = body.get("folder_id")
                if fid is not None and not q("SELECT 1 FROM folders WHERE id=?", int(fid)):
                    return 404, {"error": "folder not found"}
                run("UPDATE clips SET folder_id=? WHERE id=?", fid, int(m[1]))
            else:  # tombstone so the sync loop doesn't bring it back
                remove_clip_files(rows[0])
                run("UPDATE clips SET status='deleted',file=NULL,thumb=NULL WHERE id=?", int(m[1]))
            return 200, {"ok": True}
        if m := re.match(r"^/api/jobs/([0-9a-f]{12})/(cancel|dismiss)$", path):
            jid = m[1]
            if not (RUNS / jid).is_dir():
                return 404, {"error": "not found"}
            proc = PROCS.get(jid)
            if m[2] == "cancel" and proc and proc.poll() is None:
                write_meta(jid, status="cancelled")
                proc.terminate()
            elif m[2] == "dismiss":  # hide a failed/cancelled job; finished clips stay in the library
                write_meta(jid, status="dismissed", synced=False)
            return 200, {"ok": True}
        return 404, {"error": "not found"}

    def serve_file(self, f: Path | None, download_as: str | None = None):
        f = f.resolve() if f else None
        if not f or RUNS not in f.parents or not f.is_file():
            return self._json(404, {"error": "not found"})
        size = f.stat().st_size
        start, end, code = 0, size - 1, 200
        if (rng := self.headers.get("Range")) and (m := re.match(r"bytes=(\d*)-(\d*)$", rng)):
            if m[1]:
                start = int(m[1]); end = int(m[2]) if m[2] else end
            elif m[2]:
                start = max(0, size - int(m[2]))
            if start > end or start >= size:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers(); return
            end = min(end, size - 1); code = 206
        self.send_response(code)
        self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_as:
            self.send_header("Content-Disposition", f'attachment; filename="{download_as}"')
        self.end_headers()
        try:
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk); left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_zip(self, qs):
        ids = [int(x) for x in qs.get("ids", "").split(",") if x.isdigit()]
        if ids:
            rows = q(f"SELECT * FROM clips WHERE status='ready' AND id IN ({','.join('?'*len(ids))})", *ids)
        else:
            folder, source = qs.get("folder", "all"), qs.get("source", "")
            where, args = ["status='ready'"], []
            if folder == "none": where.append("folder_id IS NULL")
            elif folder.isdigit(): where.append("folder_id=?"); args.append(int(folder))
            if ID_RE.match(source): where.append("job_id=?"); args.append(source)
            rows = q(f"SELECT * FROM clips WHERE {' AND '.join(where)} ORDER BY created, idx", *args)
        if not rows:
            return self._json(404, {"error": "no ready clips to export"})
        names = {r["id"]: r["name"] for r in q("SELECT id,name FROM folders")}
        used: set[str] = set()
        # Build on disk (not in RAM): clips can be large. MP4 is already compressed.
        with tempfile.SpooledTemporaryFile(max_size=64 << 20) as tmp:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                for r in rows:
                    f = RUNS / r["file"]
                    if not f.is_file():
                        continue
                    arc = (f"{safe_name(names.get(r['folder_id'], 'Unfiled'))}/"
                           f"{safe_name(r['title'] or r['source_title'] or 'clip')}_clip{r['idx']:02d}.mp4")
                    while arc in used:
                        arc = arc[:-4] + "_1.mp4"
                    used.add(arc)
                    z.write(f, arc)
            size = tmp.tell(); tmp.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", 'attachment; filename="clips.zip"')
            self.end_headers()
            try:
                shutil.copyfileobj(tmp, self.wfile, 1 << 16)
            except (BrokenPipeError, ConnectionResetError):
                pass


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Videos Library</title>
<style>
:root{--bg:#0f1115;--card:#181b22;--line:#2a2f3a;--tx:#e8eaf0;--mu:#8b93a7;--ac:#6ea8fe;--ok:#4cc38a;--er:#ef6b6b;--wa:#e8b64c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.5 system-ui,sans-serif}
.app{display:grid;grid-template-columns:230px 1fr;min-height:100vh}
aside{border-right:1px solid var(--line);padding:16px;background:#0b0d11}
aside h3{font-size:12px;color:var(--mu);text-transform:uppercase;letter-spacing:.06em;margin:16px 0 6px}
.f{display:flex;justify-content:space-between;gap:6px;padding:6px 9px;border-radius:8px;cursor:pointer;color:var(--tx)}
.f:hover{background:var(--card)}.f.on{background:var(--card);color:var(--ac)}.f small{color:var(--mu)}
main{padding:20px;min-width:0}h1{font-size:20px;margin:0}
input,select,button{font:inherit;border-radius:8px;border:1px solid var(--line);background:#0f1115;color:var(--tx);padding:7px 10px}
button{cursor:pointer;background:var(--ac);color:#0b1220;border:0;font-weight:600}
button.sec{background:transparent;color:var(--tx);border:1px solid var(--line);font-weight:500}
button.sm{padding:3px 9px;font-size:12px}button:disabled{opacity:.5;cursor:default}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:14px 0}.sp{flex:1}
details{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px}summary{cursor:pointer;font-weight:600}
.form{display:grid;grid-template-columns:1fr auto;gap:8px;margin-top:10px}
.opts{grid-column:1/-1;display:flex;gap:12px;flex-wrap:wrap;color:var(--mu);font-size:13px}.opts input{width:80px;padding:4px 8px}
#err{grid-column:1/-1;color:var(--er);font-size:13px}.banner{background:#3a2a10;border:1px solid var(--wa);color:var(--wa);padding:9px 12px;border-radius:10px;margin-bottom:12px}
.job{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;margin-top:8px}
.job .h{display:flex;gap:8px;align-items:center}.job .h b{flex:1;overflow-wrap:anywhere}
pre{background:#0b0d11;border-radius:8px;padding:8px;max-height:110px;overflow:auto;color:var(--mu);font-size:12px;margin:8px 0 0;white-space:pre-wrap}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:14px}
.clip{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.media{position:relative;aspect-ratio:9/16;background:#000}.media img,.media video{width:100%;height:100%;object-fit:cover;display:block}
.media .play{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;cursor:pointer;background:linear-gradient(transparent 60%,#000a)}
.media .play span{width:46px;height:46px;border-radius:50%;background:#000a;border:2px solid #fff;display:flex;align-items:center;justify-content:center;font-size:18px}
.dur{position:absolute;right:6px;bottom:6px;background:#000b;border-radius:6px;padding:1px 6px;font-size:12px}
.chk{position:absolute;left:6px;top:6px;width:18px;height:18px}
.st{position:absolute;left:6px;bottom:6px}
.badge{font-size:11px;padding:1px 8px;border-radius:99px;border:1px solid var(--line);background:#000b}
.processing,.queued,.running{color:var(--wa);border-color:var(--wa)}.ready{color:var(--ok);border-color:var(--ok)}.failed,.cancelled{color:var(--er);border-color:var(--er)}
.shim{position:absolute;inset:0;background:linear-gradient(90deg,#14171d,#1f242d,#14171d);background-size:200% 100%;animation:s 1.4s linear infinite}
@keyframes s{to{background-position:-200% 0}}
.info{padding:9px;display:flex;flex-direction:column;gap:6px}.info .t{font-size:12px;color:var(--mu);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}.row select{max-width:100%;padding:3px 6px;font-size:12px}
.score{position:absolute;right:6px;top:6px;min-width:38px;text-align:center;border-radius:99px;padding:1px 8px;font-weight:700;font-size:13px;background:#000c;border:2px solid var(--mu)}
.s-hi{border-color:var(--ok);color:var(--ok)}.s-mid{border-color:var(--wa);color:var(--wa)}.s-lo{color:var(--mu)}
.ttl{font-weight:600;font-size:13px;line-height:1.3}.tags{display:flex;flex-wrap:wrap;gap:4px}
.tag{font-size:11px;color:var(--ac);background:#14202f;border-radius:99px;padding:0 7px}
.why{font-size:12px;color:var(--mu)}.why summary{cursor:pointer}.why ul{margin:4px 0 0;padding-left:16px}
.empty{color:var(--mu);text-align:center;margin:60px 0}
@media(max-width:700px){.app{grid-template-columns:1fr}aside{border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body><div class="app">
<aside><h1>Videos Library</h1><h3>Folders</h3><div id="folders"></div>
<div class="row" style="margin-top:10px"><button class="sec sm" id="newf">+ New folder</button></div></aside>
<main>
<div id="warn"></div>
<details id="newbox"><summary>New clips from a video URL</summary>
<form class="form" id="f"><input id="url" placeholder="Paste a video URL" required><button>Create clips</button>
<div class="opts"><label>Folder (optional) <input id="fold" style="width:140px" placeholder="auto: streamer"></label>
<label>Max clips <input id="mx" type="number" value="5" min="1" max="20"></label>
<label>Min s <input id="lo" type="number" value="20" min="5"></label>
<label>Max s <input id="hi" type="number" value="90" min="10"></label></div><div id="err"></div></form></details>
<div id="jobs"></div>
<div class="bar"><b id="title">All clips</b><span class="sp"></span>
<select id="sort"><option value="score">Best score first</option><option value="new">Newest first</option></select>
<select id="src"><option value="">All source videos</option></select>
<button class="sec" id="dsel" disabled>Download selected</button><button id="dall">Download all (ZIP)</button></div>
<div id="grid" class="grid"></div></main></div>
<script>
const $=s=>document.querySelector(s);
const el=(t,p={},...k)=>{const e=document.createElement(t);Object.assign(e,p);k.flat().forEach(x=>e.append(x));return e};
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});let d={};try{d=await r.json()}catch(e){}return [r.ok,d]}
let folder='all',source='',data=null,sel=new Set(),last='';
const fmtDur=s=>s==null?'':Math.floor(s/60)+':'+String(Math.round(s%60)).padStart(2,'0');
const fmtSize=b=>b==null?'':b>1048576?(b/1048576).toFixed(1)+' MB':Math.max(1,Math.round(b/1024))+' KB';
$('#f').onsubmit=async e=>{e.preventDefault();$('#err').textContent='';
 const [ok,d]=await post('/api/jobs',{url:$('#url').value,folder:$('#fold').value,max_clips:$('#mx').value,min_len:$('#lo').value,max_len:$('#hi').value});
 if(!ok)$('#err').textContent=d.error||'Failed';else{$('#url').value='';load(true)}};
$('#newf').onclick=async()=>{const n=prompt('Folder name (e.g. a streamer)');if(n){await post('/api/folders',{name:n});load(true)}};
$('#src').onchange=e=>{source=e.target.value;load(true)};
let sort='score';$('#sort').onchange=e=>{sort=e.target.value;load(true)};
function qs(){return `folder=${folder}&source=${source}&sort=${sort}`}
$('#dall').onclick=()=>{location.href='/api/zip?'+qs()};
$('#dsel').onclick=()=>{location.href='/api/zip?ids='+[...sel].join(',')};
function sideItem(id,name,count){return el('div',{className:'f'+(folder===String(id)?' on':''),onclick:()=>{folder=String(id);sel.clear();load(true)}},el('span',{textContent:name}),el('small',{textContent:count}))}
function renderSide(){const f=$('#folders');f.replaceChildren(sideItem('all','All clips',data.total),sideItem('none','Unfiled',data.unfiled),...data.folders.map(x=>sideItem(x.id,x.name,x.count)));
 const cur=data.folders.find(x=>String(x.id)===folder);
 $('#title').replaceChildren(document.createTextNode(folder==='all'?'All clips':folder==='none'?'Unfiled':cur?cur.name:'Folder'));
 if(cur){$('#title').append(' ',el('button',{className:'sec sm',textContent:'Rename',onclick:async()=>{const n=prompt('New name',cur.name);if(n){const [ok,d]=await post(`/api/folders/${cur.id}/rename`,{name:n});if(!ok)alert(d.error);load(true)}}}),' ',
  el('button',{className:'sec sm',textContent:'Delete folder',onclick:async()=>{if(confirm('Delete this folder? Its clips are kept as Unfiled.')){await post(`/api/folders/${cur.id}/delete`);folder='all';load(true)}}}))}
 const s=$('#src');s.replaceChildren(el('option',{value:'',textContent:'All source videos'}),...data.sources.map(x=>el('option',{value:x.job_id,textContent:`${x.title} (${x.count})`})));s.value=source}
function card(c){
 const m=el('div',{className:'media'});
 if(c.status==='ready'){
  if(c.has_thumb)m.append(el('img',{src:`/thumb/${c.id}`,loading:'lazy',alt:''}));
  m.append(el('div',{className:'play',onclick:()=>{const v=el('video',{src:`/media/${c.id}`,controls:true,autoplay:true,playsInline:true});m.replaceChildren(v);v.dataset.playing=1}},el('span',{textContent:'▶'})),
   el('span',{className:'dur',textContent:fmtDur(c.duration)}));
  const ck=el('input',{type:'checkbox',className:'chk',checked:sel.has(c.id),onchange:e=>{e.target.checked?sel.add(c.id):sel.delete(c.id);$('#dsel').disabled=!sel.size}});m.append(ck)}
 else m.append(el('div',{className:'shim'}));
 if(c.score!=null)m.append(el('span',{className:'score '+(c.score>=70?'s-hi':c.score>=40?'s-mid':'s-lo'),title:'Virality score (estimate)',textContent:c.score}));
 m.append(el('span',{className:'st'},el('span',{className:'badge '+c.status,textContent:c.status})));
 const info=el('div',{className:'info'},el('div',{className:'ttl',textContent:c.title||c.source}),
  el('div',{className:'t',title:c.source,textContent:c.source}),
  el('div',{className:'t',textContent:c.status==='ready'?`Clip ${c.idx} · ${fmtDur(c.duration)} · ${fmtSize(c.size)}`:`Clip ${c.idx}`}));
 if(c.score!=null){
  const names={replay:'Replays',loudness:'Loudness',interaction:'Interaction',pace:'Pace'};
  const sig=Object.entries(c.signals).map(([k,v])=>`${names[k]||k} ${v}`).join(' · ');
  info.append(el('details',{className:'why'},el('summary',{textContent:`Virality ${c.score}/100: why?`}),
   el('ul',{},...c.reasons.map(r=>el('li',{textContent:r})),el('li',{textContent:sig+(c.bonus?` · "clip it" bonus +${c.bonus}`:'')})),
   el('div',{textContent:'Estimate relative to this video, not a view prediction.'})));
 }
 if(c.hashtags&&c.hashtags.length){
  info.append(el('div',{className:'tags'},...c.hashtags.map(t=>el('span',{className:'tag',textContent:t}))),
   el('button',{className:'sec sm',textContent:'Copy title + hashtags',onclick:async e=>{
     try{await navigator.clipboard.writeText(`${c.title||c.source}\n${c.hashtags.join(' ')}`);e.target.textContent='Copied ✓'}catch(x){prompt('Copy:',`${c.title||c.source}\n${c.hashtags.join(' ')}`)}
     setTimeout(()=>{e.target.textContent='Copy title + hashtags'},1500)}}));
 }
 if(c.status==='ready'){
  const sl=el('select',{onchange:async e=>{await post(`/api/clips/${c.id}/move`,{folder_id:e.target.value===''?null:+e.target.value});load(true)}},el('option',{value:'',textContent:'Unfiled'}),...data.folders.map(f=>el('option',{value:f.id,textContent:f.name})));sl.value=c.folder_id==null?'':c.folder_id;
  info.append(el('div',{className:'row'},el('a',{href:`/media/${c.id}?download=1`},el('button',{className:'sm',textContent:'Download MP4'})),
   el('button',{className:'sec sm',textContent:'Delete',onclick:async()=>{if(confirm('Delete this clip and its file?')){await post(`/api/clips/${c.id}/delete`);load(true)}}})),sl)}
 else if(c.status==='failed')info.append(el('div',{className:'row'},el('button',{className:'sec sm',textContent:'Delete',onclick:async()=>{await post(`/api/clips/${c.id}/delete`);load(true)}})));
 return el('div',{className:'clip'},m,info)}
function jobCard(j){const act=j.status==='queued'||j.status==='running';
 return el('div',{className:'job'},el('div',{className:'h'},el('b',{textContent:j.title}),el('span',{className:'badge '+j.status,textContent:j.status}),
  act?el('button',{className:'sec sm',textContent:'Cancel',onclick:async()=>{await post(`/api/jobs/${j.id}/cancel`);load(true)}}):el('button',{className:'sec sm',textContent:'Dismiss',onclick:async()=>{await post(`/api/jobs/${j.id}/dismiss`);load(true)}})),
  el('pre',{textContent:j.log||'Starting…'}))}
async function load(force){
 if(!force&&(document.querySelector('video[data-playing]')||document.activeElement.tagName==='SELECT'))return;
 const raw=await (await fetch(`/api/library?${qs()}`)).text();
 if(!force&&raw===last)return;last=raw;data=JSON.parse(raw);
 renderSide();$('#jobs').replaceChildren(...data.jobs.map(jobCard));
 $('#grid').replaceChildren(...(data.clips.length?data.clips.map(card):[el('div',{className:'empty',textContent:'No clips here yet. Create some from a video URL above.'})]));
 $('#dsel').disabled=!sel.size;$('#dall').disabled=!data.clips.some(c=>c.status==='ready')}
(async()=>{const s=await (await fetch('/api/status')).json();
 if(!s.hf_token_configured)$('#warn').append(el('div',{className:'banner',textContent:'HF_TOKEN is not configured. Add it to .env and restart to create new clips. Your saved library still works.'}));
 if(!s.ffmpeg)$('#warn').append(el('div',{className:'banner',textContent:'ffmpeg was not found: thumbnails and clip processing need it.'}));
 load(true);setInterval(load,3000)})();
</script></body></html>
"""

if __name__ == "__main__":
    RUNS.mkdir(parents=True, exist_ok=True)
    init_db()
    for w in ENV_WARNINGS:
        print("Warning:", w)
    for p in RUNS.iterdir():  # a restart orphans jobs that were running
        m = read_meta(p.name) if ID_RE.match(p.name) else None
        if m and m.get("status") in ("queued", "running"):
            write_meta(p.name, status="failed", error="server restarted", synced=False)
    print("HF_TOKEN:", "configured" if hf_token_configured() else "NOT configured (see .env.example)")
    threading.Thread(target=sync_loop, daemon=True).start()
    print(f"Videos Library: http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
