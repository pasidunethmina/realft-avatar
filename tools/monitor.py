# coding: utf-8
"""Live training monitor, served over HTTP so a run can be watched from anywhere.

Training already writes everything worth watching -- `log.jsonl`, `samples/*.jpg`,
`config.json`, `last.pt` -- into each run directory. This serves those files as a
dashboard: loss curves, validation PSNR, the latest sample montage, GPU utilisation and
temperature, disk headroom, and teacher-pass progress. It reads the same files the
training loop writes, so it adds nothing to the training process and cannot slow it down.

It is deliberately **read-only**: there is no endpoint that stops, edits or launches
anything. The worst a visitor can do is look.

Two ways to reach it.

1. **SSH tunnel (default, nothing exposed).** On the server:

       ./lite-venv/bin/python "Lightweight model/tools/monitor.py"

   then from the laptop:

       ssh -N -L 8777:127.0.0.1:8777 pasindu@192.248.10.120

   and open http://127.0.0.1:8777 . Nothing listens on the public interface.

2. **Directly, from a phone or any browser.** This machine has a public IP, so:

       ./lite-venv/bin/python "Lightweight model/tools/monitor.py" --host 0.0.0.0

   It prints a URL containing a random token; without that token the server answers 401.
   The token is the only thing between the page and the internet, and **plain HTTP does
   not encrypt it**, so treat the URL as a weak secret: fine for watching a loss curve,
   not for anything confidential. Rotate it by restarting.

Useful flags:

    --runs /mnt/pasindu_drive/lite_runs     where run directories live
    --data-root /mnt/pasindu_drive/lite_data   to show teacher-pass progress
    --port 8777          --refresh 5        page auto-refresh, seconds
    --token mysecret     --no-auth          (--no-auth only makes sense with --host 127.0.0.1)
    --print-state        dump the JSON the page would fetch, then exit
"""

import argparse
import glob
import hmac
import html
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

COOKIE = "lm_token"
MAX_POINTS = 400           # per series sent to the browser
GPU_CACHE_SEC = 2.0
TEACHER_CACHE_SEC = 30.0

# --------------------------------------------------------------------------- state
_lock = threading.Lock()
_log_cache = {}            # path -> (mtime, size, parsed)
_gpu_cache = {"t": 0.0, "v": []}
_teacher_cache = {"t": 0.0, "v": None}


def _downsample(xs, n=MAX_POINTS):
    """Keep the shape of the curve and always keep the last point."""
    if len(xs) <= n:
        return list(range(len(xs)))
    step = len(xs) / float(n)
    idx = sorted({int(i * step) for i in range(n)} | {len(xs) - 1})
    return idx


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def read_log(path):
    """Parse log.jsonl into train and validation series, cached on (mtime, size)."""
    try:
        st = os.stat(path)
    except OSError:
        return {"train": {}, "val": {}, "n_train": 0, "n_val": 0}
    key = (st.st_mtime, st.st_size)
    with _lock:
        hit = _log_cache.get(path)
        if hit and hit[0] == key:
            return hit[1]

    train, val, events = [], [], []
    try:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue            # a half-written last line while training appends
                if "event" in d:        # thermal pause/resume, not a data point
                    events.append(d)
                elif any(k.startswith("val_") for k in d):
                    val.append(d)
                else:
                    if "ips" in d:
                        d.setdefault("imgs_per_sec", d["ips"])
                        if "loss" in d:
                            d["total"] = d["loss"]
                    train.append(d)
    except OSError:
        pass

    def pack(rows, keys):
        if not rows:
            return {}
        idx = _downsample(rows)
        out = {"step": [rows[i].get("step") for i in idx]}
        for k in keys:
            col = [rows[i].get(k) for i in idx]
            if any(v is not None for v in col):
                # JSON cannot carry Infinity; gnorm is Infinity on the first AMP steps
                out[k] = [None if v is None or v != v or v in (float("inf"), float("-inf"))
                          else v for v in col]
        return out

    res = {
        "train": pack(train, ("total", "l1", "vgg", "teacher", "region", "gan",
                              "imgs_per_sec", "sec_per_step", "gnorm", "expression_region", "flow_px", "lip_rgb", "lip_gradient", "mouth_delta")),
        "val": pack(val, ("val_l1", "val_psnr", "val_psnr_vs_teacher",
                          "val_l1_0_17", "val_l1_17_30", "val_l1_30_90", "val_flow_px", "val_mouth_rgb", "val_mouth_delta")),
        "n_train": len(train),
        "n_val": len(val),
        "last_train": train[-1] if train else None,
        "last_val": val[-1] if val else None,
        "events": events[-40:],
        # a pause with no resume after it means the run is cooling right now
        "cooling": bool(events) and events[-1].get("event") == "thermal_pause",
        "thermal": {
            "pauses": sum(1 for e in events if e.get("event") == "thermal_pause"),
            "seconds": sum(e.get("paused_sec") or 0 for e in events
                           if e.get("event") == "thermal_resume"),
        },
        "recent_sec_per_step": [r.get("sec_per_step") for r in train[-20:]
                                if isinstance(r.get("sec_per_step"), (int, float))],
    }
    with _lock:
        _log_cache[path] = (key, res)
    return res


def scan_runs(roots):
    """A run directory is anything holding a config.json or a log.jsonl."""
    seen, runs = set(), []
    for root in roots:
        cands = [root] + sorted(glob.glob(os.path.join(root, "*")))
        for d in cands:
            if not os.path.isdir(d):
                continue
            cfg_p, log_p = os.path.join(d, "config.json"), os.path.join(d, "log.jsonl")
            if not (os.path.isfile(cfg_p) or os.path.isfile(log_p)):
                continue
            real = os.path.realpath(d)
            if real in seen:
                continue
            seen.add(real)

            cfg = {}
            try:
                with open(cfg_p) as f:
                    cfg = json.load(f)
            except (OSError, ValueError):
                pass
            log = read_log(log_p)
            phase, prep = None, None
            try:
                with open(os.path.join(d, "phase.txt")) as f:
                    candidate = f.read().strip()
                if candidate in {"Preparing facial landmarks", "Training",
                                 "Evaluating checkpoint", "Complete", "Failed"}:
                    phase = candidate
                if phase == "Preparing facial landmarks":
                    with open(os.path.join(d, "landmarks.log"), "rb") as f:
                        f.seek(max(0, os.fstat(f.fileno()).st_size - 8192))
                        lines = f.read().decode(errors="replace")
                    counts = re.findall(r"\[(\d+)/(\d+)\].*facial landmarks", lines)
                    if counts:
                        prep = list(map(int, counts[-1]))
            except OSError:
                pass

            samples = sorted(os.path.basename(p) for p in
                             glob.glob(os.path.join(d, "samples", "*.jpg")))
            ck = os.path.join(d, "last.pt")
            ck_info = None
            if os.path.isfile(ck):
                s = os.stat(ck)
                ck_info = {"mtime": s.st_mtime, "mb": s.st_size / 1e6}

            last_write = 0.0
            for p in (log_p, ck):
                try:
                    last_write = max(last_write, os.stat(p).st_mtime)
                except OSError:
                    pass

            lt = log.get("last_train") or {}
            step = lt.get("step") or 0
            total = cfg.get("steps") or 0
            sps = log.get("recent_sec_per_step") or []
            med = sorted(sps)[len(sps) // 2] if sps else None
            if not med and lt.get("imgs_per_sec") and cfg.get("batch"):
                med = cfg["batch"] / lt["imgs_per_sec"]
            eta = (total - step) * med if (med and total and total > step) else None

            runs.append({
                "name": os.path.basename(real) or real,
                "path": real,
                "config": cfg,
                "step": step,
                "phase": phase,
                "prep": prep,
                "total_steps": total,
                "eta_sec": eta,
                "sec_per_step": med,
                "idle_sec": (time.time() - last_write) if last_write else None,
                "checkpoint": ck_info,
                "samples": samples,
                "train": log["train"],
                "val": log["val"],
                "last_train": log.get("last_train"),
                "last_val": log.get("last_val"),
                "events": log.get("events", []),
                "cooling": log.get("cooling", False),
                "thermal": log.get("thermal", {"pauses": 0, "seconds": 0}),
                "n_train": log["n_train"],
                "n_val": log["n_val"],
            })
    # most recently written first, so a live run is always at the top
    runs.sort(key=lambda r: (r["idle_sec"] is None, r["idle_sec"] or 0))
    return runs


def _nvidia(query, extra=""):
    cmd = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
    if extra:
        cmd.append(extra)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    return [[c.strip() for c in line.split(",")]
            for line in out.stdout.splitlines() if line.strip()]


def _run_of_pid(pid):
    """Which run directory is this process training into? From its own command line."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = f.read().split(b"\0")
    except OSError:
        return None
    argv = [a.decode("utf-8", "replace") for a in argv if a]
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            return os.path.basename(os.path.normpath(argv[i + 1]))
        if a.startswith("--out="):
            return os.path.basename(os.path.normpath(a.split("=", 1)[1]))
    return None


def gpu_stats():
    with _lock:
        if time.time() - _gpu_cache["t"] < GPU_CACHE_SEC:
            return _gpu_cache["v"]
    rows = _nvidia("gpu=index,name,utilization.gpu,memory.used,memory.total,"
                   "temperature.gpu,power.draw,power.limit")
    gpus = []
    for r in rows:
        def num(x):
            try:
                return float(x)
            except ValueError:
                return None
        gpus.append({
            "index": int(r[0]) if r[0].isdigit() else r[0],
            "name": r[1], "util": num(r[2]), "mem_used": num(r[3]),
            "mem_total": num(r[4]), "temp": num(r[5]),
            "power": num(r[6]), "power_limit": num(r[7]) if len(r) > 7 else None,
            "procs": [],
        })
    by_index = {g["index"]: g for g in gpus}
    # nvidia-smi reports running processes against a GPU's UUID, not its index
    uuid_rows = _nvidia("gpu=index,uuid")
    uuid_to_idx = {u[1]: int(u[0]) for u in uuid_rows if len(u) > 1 and u[0].isdigit()}
    for p in _nvidia("compute-apps=gpu_uuid,pid,used_memory"):
        if len(p) < 3:
            continue
        idx = uuid_to_idx.get(p[0])
        if idx is None or idx not in by_index:
            continue
        try:
            pid = int(p[1])
        except ValueError:
            continue
        by_index[idx]["procs"].append({"pid": pid, "mem": p[2], "run": _run_of_pid(pid)})
    with _lock:
        _gpu_cache.update(t=time.time(), v=gpus)
    return gpus


def teacher_progress(data_root):
    """Cheap: count clip directories and finished sources. Never walks every frame."""
    if not data_root or not os.path.isdir(data_root):
        return None
    with _lock:
        if time.time() - _teacher_cache["t"] < TEACHER_CACHE_SEC and _teacher_cache["v"]:
            return _teacher_cache["v"]
    clips_dir = os.path.join(data_root, "clips")
    clips = [d for d in glob.glob(os.path.join(clips_dir, "*")) if os.path.isdir(d)]
    done = sum(1 for c in clips
               if os.path.isfile(os.path.join(c, "pairs", "src0000", "motion.npz")))
    sources = len(glob.glob(os.path.join(clips_dir, "*", "pairs", "src*", "motion.npz")))
    split = os.path.join(data_root, "split.json")
    res = {"root": data_root, "clips": len(clips), "clips_done": done,
           "sources": sources, "has_split": os.path.isfile(split),
           "mtime": max([os.stat(c).st_mtime for c in clips], default=None)}
    with _lock:
        _teacher_cache.update(t=time.time(), v=res)
    return res


def disks(paths):
    out = []
    for label, p in paths:
        try:
            u = shutil.disk_usage(p)
        except OSError:
            continue
        out.append({"label": label, "path": p, "total_gb": u.total / 1e9,
                    "free_gb": u.free / 1e9,
                    "pct": 100.0 * (u.total - u.free) / u.total if u.total else 0})
    return out


def build_state(args):
    runs = scan_runs(args.runs)
    return {
        "now": time.time(),
        "host": socket.gethostname(),
        "refresh": args.refresh,
        "runs": runs,
        "gpus": gpu_stats(),
        "disks": disks([(os.path.basename(r.rstrip("/")) or r, r) for r in args.runs
                        if os.path.isdir(r)] +
                       ([("data", args.data_root)] if args.data_root
                        and os.path.isdir(args.data_root) else [])),
        "teacher": teacher_progress(args.data_root),
    }


# --------------------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    server_version = "LiteMonitor/1.0"
    args = None
    token = None

    def log_message(self, fmt, *a):      # keep the training console readable
        pass

    # -- auth ---------------------------------------------------------------
    def _authed(self, query):
        if self.args.no_auth:
            return True
        supplied = None
        if "k" in query:
            supplied = query["k"][0]
        if supplied is None:
            raw = self.headers.get("Cookie")
            if raw:
                c = SimpleCookie()
                try:
                    c.load(raw)
                except Exception:
                    c = None
                if c and COOKIE in c:
                    supplied = c[COOKIE].value
        if supplied is None:
            supplied = self.headers.get("X-Token")
        return bool(supplied) and hmac.compare_digest(supplied, self.token)

    def _deny(self):
        body = (b"401 - a token is required.\n\n"
                b"Open the URL the server printed when it started; it ends in ?k=<token>.\n")
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send(self, body, ctype, set_cookie=False, cache=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if cache:
            self.send_header("Cache-Control", cache)
        else:
            self.send_header("Cache-Control", "no-store")
        if set_cookie and not self.args.no_auth:
            self.send_header("Set-Cookie",
                             f"{COOKIE}={self.token}; Path=/; Max-Age=604800; "
                             f"SameSite=Strict")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # -- routes -------------------------------------------------------------
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        path = u.path.rstrip("/") or "/"

        if path == "/favicon.ico":
            self._send(b"", "image/x-icon", cache="public, max-age=86400")
            return
        if not self._authed(q):
            self._deny()
            return

        if path == "/":
            self._send(PAGE, "text/html; charset=utf-8", set_cookie=True)
        elif path == "/api/state":
            try:
                state = build_state(self.args)
            except Exception as e:                      # never take the page down
                state = {"error": f"{type(e).__name__}: {e}", "now": time.time(),
                         "runs": [], "gpus": [], "disks": [], "teacher": None}
            self._send(json.dumps(json_safe(state), allow_nan=False), "application/json")
        elif path == "/sample":
            self._sample(q)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "no such page")

    def _sample(self, q):
        """Serve one montage. The path is rebuilt from a basename, never trusted."""
        run = (q.get("run") or [""])[0]
        name = (q.get("file") or [""])[0]
        if not re.fullmatch(r"[0-9]{1,12}\.jpg", name or ""):
            self.send_error(HTTPStatus.BAD_REQUEST, "bad sample name")
            return
        for r in scan_runs(self.args.runs):
            if r["name"] == run:
                p = os.path.join(r["path"], "samples", name)
                if os.path.isfile(p) and os.path.realpath(p).startswith(r["path"] + os.sep):
                    ctype = mimetypes.guess_type(p)[0] or "image/jpeg"
                    try:
                        with open(p, "rb") as f:
                            self._send(f.read(), ctype, cache="public, max-age=3600")
                        return
                    except OSError:
                        break
        self.send_error(HTTPStatus.NOT_FOUND, "no such sample")


# --------------------------------------------------------------------------- page
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>LiteRenderer v1 - training</title>
<style>
:root{
  color-scheme: light;
  --plane:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666;
  --grid:#e7e7e7; --axis:#c2c2c2; --ring:rgba(11,11,11,0.10);
  --s1:#257de0; --s2:#f47230;
  --good:#0aac23; --warn:#fbb315; --serious:#f18a59; --crit:#dc3c3d;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme: dark;
    --plane:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c;
    --grid:#303030; --axis:#474747; --ring:rgba(255,255,255,0.10);
    --s1:#338ced; --s2:#e76624;
  }
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --plane:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c;
  --grid:#303030; --axis:#474747; --ring:rgba(255,255,255,0.10);
  --s1:#338ced; --s2:#e76624;
}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);
  font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  -webkit-text-size-adjust:100%}
header{position:sticky;top:0;z-index:10;background:var(--plane);
  border-bottom:1px solid var(--ring);padding:10px 16px;
  display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:650;letter-spacing:-0.01em}
.sub{color:var(--ink2);font-size:12px}
.spacer{flex:1}
button,select{font:inherit;color:var(--ink);background:var(--surface);
  border:1px solid var(--ring);border-radius:7px;padding:5px 10px;cursor:pointer}
button:hover,select:hover{border-color:var(--axis)}
button[aria-pressed="true"]{border-color:var(--s1);color:var(--s1)}
main{padding:16px;max-width:1500px;margin:0 auto}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;
  padding:14px 16px;margin-bottom:14px}
.card h2{font-size:12px;margin:0 0 10px;color:var(--ink2);font-weight:600;
  text-transform:uppercase;letter-spacing:0.06em}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:11px 13px}
.tile .k{font-size:11px;color:var(--ink2);text-transform:uppercase;letter-spacing:0.05em}
.tile .v{font-size:23px;font-weight:620;letter-spacing:-0.02em;font-variant-numeric:tabular-nums;
  margin-top:2px;line-height:1.15}
.tile .n{font-size:11px;color:var(--ink2);font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.chart{position:relative}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.ct{font-size:12px;color:var(--ink2);margin-bottom:4px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--ink2);margin-bottom:6px}
.legend i{display:inline-block;width:18px;height:2px;border-radius:1px;vertical-align:middle;
  margin-right:6px}
.tip{position:absolute;pointer-events:none;background:var(--surface);color:var(--ink);
  border:1px solid var(--ring);border-radius:8px;padding:6px 9px;font-size:12px;
  box-shadow:0 4px 14px rgba(0,0,0,.14);opacity:0;transition:opacity .08s;white-space:nowrap;
  font-variant-numeric:tabular-nums;z-index:5}
.bar{height:7px;border-radius:4px;background:var(--grid);overflow:hidden;margin-top:7px}
.bar>i{display:block;height:100%;border-radius:4px;background:var(--s1)}
.pill{display:inline-flex;align-items:center;gap:5px;font-size:11px;padding:1px 8px;
  border-radius:999px;border:1px solid var(--ring);color:var(--ink2)}
.dot{width:7px;height:7px;border-radius:50%;display:inline-block}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--ring)}
th:first-child,td:first-child{text-align:left}
th{color:var(--ink2);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.05em}
.mono{font-family:var(--mono);font-size:12px}
img.montage{width:100%;border-radius:8px;border:1px solid var(--ring);display:block;
  background:var(--plane)}
.rows{display:flex;flex-direction:column;justify-content:space-around;font-size:11px;
  color:var(--ink2);padding:2px 0}
.mwrap{display:grid;grid-template-columns:78px 1fr;gap:10px;align-items:stretch}
.muted{color:var(--ink2)}
.err{color:var(--crit)}
input[type=range]{width:100%;accent-color:var(--s1)}
@media (max-width:620px){ main{padding:10px} .card{padding:12px} .mwrap{grid-template-columns:62px 1fr} }
</style></head><body>
<header>
  <h1>LiteRenderer v1</h1>
  <span class="sub" id="hostline">connecting…</span>
  <span class="spacer"></span>
  <select id="runsel" aria-label="run"></select>
  <button id="pause" aria-pressed="false" title="Pause auto-refresh">Live</button>
  <button id="theme" title="Light / dark">◐</button>
</header>
<main>
  <div id="banner"></div>
  <div class="tiles" id="tiles"></div>

  <div class="card" style="margin-top:14px">
    <h2>Training loss</h2>
    <div class="grid2">
      <div><div class="ct">Total objective</div><div class="chart" id="c_total"></div></div>
      <div><div class="ct">Validation</div>
           <div class="legend" id="l_val"></div>
           <div class="chart" id="c_val"></div></div>
    </div>
    <div class="grid4" style="margin-top:14px" id="facets"></div>
  </div>

  <div class="card">
    <h2>Samples <span class="muted" id="sampstep"></span></h2>
    <div id="sampbox" class="muted">no montages yet</div>
  </div>

  <div class="card">
    <h2>GPUs</h2>
    <div id="gpus" class="muted">reading nvidia-smi…</div>
  </div>

  <div class="card">
    <h2>Storage &amp; teacher pass</h2>
    <div id="storage" class="muted">…</div>
  </div>

  <div class="card">
    <h2>All runs</h2>
    <div id="runs" class="muted">…</div>
  </div>
  <p class="sub" style="text-align:center">read-only dashboard · reads the run directory the
     trainer writes · <span id="stamp"></span></p>
</main>
<script>
const $ = s => document.querySelector(s);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let STATE = null, RUN = null, PAUSED = false, TIMER = null, SAMPIDX = null;

/* ---------- formatting ---------- */
const fnum = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v)) ? "–"
  : (Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(d));
function fdur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600),
        m = Math.floor(s % 3600 / 60), sec = s % 60;
  if (d) return d + "d " + h + "h";
  if (h) return h + "h " + String(m).padStart(2, "0") + "m";
  if (m) return m + "m " + String(sec).padStart(2, "0") + "s";
  return sec + "s";
}
const fint = v => (v === null || v === undefined) ? "–" : v.toLocaleString("en-US");

/* ---------- chart ---------- */
function ticks(lo, hi, n) {
  if (!(isFinite(lo) && isFinite(hi))) return [0, 1];
  if (lo === hi) { const p = Math.abs(lo) || 1; lo -= p * 0.1; hi += p * 0.1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), norm = raw / mag;
  const s = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag;
  const out = []; for (let v = Math.ceil(lo / s) * s; v <= hi + s * 1e-9; v += s) out.push(v);
  return out.length >= 2 ? out : [lo, hi];
}
function tickFmt(vals) {
  const span = Math.abs(vals[vals.length - 1] - vals[0]) || Math.abs(vals[0]) || 1;
  const d = span >= 100 ? 0 : span >= 10 ? 1 : span >= 1 ? 2 : span >= 0.1 ? 2 : 3;
  return v => (Math.abs(v) >= 10000 ? (v / 1000).toFixed(0) + "k" : v.toFixed(d));
}

/* series: [{name,color,xs,ys}] — one axis only, never two scales on one chart */
function drawLine(host, series, opt) {
  opt = opt || {};
  const W = Math.max(260, host.clientWidth || 320), H = opt.height || 170;
  const ml = 46, mr = 10, mt = 8, mb = 22;
  const pts = series.flatMap(s => s.ys.map((y, i) => [s.xs[i], y]).filter(p => p[1] !== null));
  host.innerHTML = "";
  if (!pts.length) {
    host.innerHTML = '<div class="muted" style="padding:28px 0;text-align:center">no data yet</div>';
    return;
  }
  let x0 = Math.min(...pts.map(p => p[0])), x1 = Math.max(...pts.map(p => p[0]));
  let y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
  if (x0 === x1) x1 = x0 + 1;
  const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.08 || 1; y0 -= pad; y1 += pad;
  const yt = ticks(y0, y1, 4), xt = ticks(x0, x1, Math.max(2, Math.floor(W / 110)));
  y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]);
  const X = v => ml + (v - x0) / (x1 - x0) * (W - ml - mr);
  const Y = v => mt + (1 - (v - y0) / (y1 - y0)) * (H - mt - mb);
  const yf = tickFmt(yt), xf = tickFmt(xt);
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");

  let g = "";
  yt.forEach(v => { g += `<line x1="${ml}" y1="${Y(v).toFixed(1)}" x2="${W - mr}" y2="${Y(v).toFixed(1)}" stroke="${css('--grid')}" stroke-width="1"/>`
    + `<text x="${ml - 7}" y="${(Y(v) + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="${css('--ink2')}">${yf(v)}</text>`; });
  xt.forEach(v => { if (v < x0 || v > x1) return;
    g += `<text x="${X(v).toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="${css('--ink2')}">${xf(v)}</text>`; });
  g += `<line x1="${ml}" y1="${H - mb}" x2="${W - mr}" y2="${H - mb}" stroke="${css('--axis')}" stroke-width="1"/>`;

  series.forEach(s => {
    let d = "", pen = false;
    s.ys.forEach((y, i) => {
      if (y === null) { pen = false; return; }
      d += (pen ? "L" : "M") + X(s.xs[i]).toFixed(1) + " " + Y(y).toFixed(1) + " "; pen = true;
    });
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    const li = s.ys.map((y, i) => [y, i]).filter(p => p[0] !== null).pop();
    if (li) g += `<circle cx="${X(s.xs[li[1]]).toFixed(1)}" cy="${Y(li[0]).toFixed(1)}" r="3.6" fill="${s.color}" stroke="${css('--surface')}" stroke-width="2"/>`;
  });
  g += `<g id="cross" opacity="0"><line y1="${mt}" y2="${H - mb}" stroke="${css('--axis')}" stroke-width="1" stroke-dasharray="3 3"/></g>`;
  g += `<rect x="${ml}" y="${mt}" width="${W - ml - mr}" height="${H - mt - mb}" fill="transparent" id="hit"/>`;
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.label || 'chart')}">${g}</svg>`
    + `<div class="tip"></div>`;

  const svg = host.querySelector("svg"), tip = host.querySelector(".tip"),
        cross = svg.querySelector("#cross"), line = cross.querySelector("line");
  const show = ev => {
    const r = svg.getBoundingClientRect();
    const cx = (ev.touches ? ev.touches[0].clientX : ev.clientX);
    const vx = (cx - r.left) / r.width * W;
    const xv = x0 + (vx - ml) / (W - ml - mr) * (x1 - x0);
    let best = null;
    series.forEach(s => s.ys.forEach((y, i) => {
      if (y === null) return;
      const dd = Math.abs(s.xs[i] - xv);
      if (!best || dd < best.d) best = { d: dd, i, x: s.xs[i] };
    }));
    if (!best) return;
    line.setAttribute("x1", X(best.x)); line.setAttribute("x2", X(best.x));
    cross.setAttribute("opacity", "1");
    let h = `<b>step ${fint(best.x)}</b>`;
    series.forEach(s => {
      let j = s.xs.indexOf(best.x);
      if (j < 0 || s.ys[j] === null) return;
      h += `<br><span style="color:${s.color}">■</span> ${esc(s.name)} ${fnum(s.ys[j], 4)}`;
    });
    tip.innerHTML = h; tip.style.opacity = "1";
    const px = X(best.x) / W * r.width;
    tip.style.left = Math.min(Math.max(4, px + 12), r.width - tip.offsetWidth - 4) + "px";
    tip.style.top = "6px";
  };
  const hide = () => { tip.style.opacity = "0"; cross.setAttribute("opacity", "0"); };
  svg.addEventListener("mousemove", show); svg.addEventListener("mouseleave", hide);
  svg.addEventListener("touchstart", show, { passive: true });
  svg.addEventListener("touchmove", show, { passive: true });
  svg.addEventListener("touchend", hide);
}

/* ---------- status ---------- */
function tempStatus(t) {
  if (t === null || t === undefined) return ["", "–", ""];
  if (t >= 88) return [css("--crit"), "critical", "▲"];
  if (t >= 80) return [css("--serious"), "serious", "▲"];
  if (t >= 72) return [css("--warn"), "warm", "●"];
  return [css("--good"), "ok", "●"];
}

/* ---------- render ---------- */
function render() {
  const s = STATE; if (!s) return;
  $("#stamp").textContent = "updated " + new Date(s.now * 1000).toLocaleTimeString();
  $("#hostline").textContent = s.host + (s.error ? " · " + s.error : "");
  $("#banner").innerHTML = s.error ? `<div class="card err">server error: ${s.error}</div>` : "";
  const cooling = s.runs.filter(x => x.cooling);
  if (cooling.length) {
    const e = cooling[0].events[cooling[0].events.length - 1] || {};
    $("#banner").innerHTML +=
      `<div class="card" style="border-color:${css("--warn")}">
         <b style="color:${css("--warn")}">▲ paused to cool</b> —
         ${cooling.map(x => x.name).join(", ")}: GPU ${e.gpu} reached ${fnum(e.temp, 0)}°C.
         <span class="muted">Training resumes on its own below ${fnum(e.resume_below, 0)}°C;
         nothing is lost.</span></div>`;
  }

  const sel = $("#runsel"), names = s.runs.map(r => r.name);
  if (sel.dataset.sig !== names.join("|")) {
    sel.dataset.sig = names.join("|");
    sel.innerHTML = names.map(n => `<option>${n}</option>`).join("") ||
                    "<option>no runs found</option>";
    if (names.includes(RUN)) sel.value = RUN;
  }
  RUN = sel.value;
  const r = s.runs.find(x => x.name === RUN) || s.runs[0];

  /* tiles */
  const t = [];
  if (r) {
    const live = r.idle_sec !== null && r.idle_sec < 120;
    const phase = r.phase || (live ? "running" : "idle");
    const pct = r.total_steps ? 100 * r.step / r.total_steps : 0;
    t.push(`<div class="tile"><div class="k">Step</div><div class="v">${fint(r.step)}</div>
      <div class="n">of ${fint(r.total_steps)} · ${pct.toFixed(1)}%</div>
      <div class="bar"><i style="width:${Math.min(100, pct)}%"></i></div></div>`);
    t.push(`<div class="tile"><div class="k">Status</div><div class="v" style="color:${live ? css("--good") : css("--ink2")}">
      ${phase}</div><div class="n">${r.prep ? r.prep.join(" / ") + " identities in current split" :
        r.idle_sec === null ? "" : "last write " + fdur(r.idle_sec) + " ago"}</div></div>`);
    t.push(`<div class="tile"><div class="k">ETA</div><div class="v">${fdur(r.eta_sec)}</div>
      <div class="n">${r.sec_per_step ? r.sec_per_step.toFixed(3) + " s/step" : "–"}</div></div>`);
    const lt = r.last_train || {};
    t.push(`<div class="tile"><div class="k">Total loss</div><div class="v">${fnum(lt.total, 4)}</div>
      <div class="n">${lt.imgs_per_sec ? lt.imgs_per_sec.toFixed(1) + " img/s" : "–"}</div></div>`);
    const lv = r.last_val || {};
    const c = r.config || {};
    if (c.training_data === "HDTF" && lv.val_mouth_delta != null) {
      t.push(`<div class="tile"><div class="k">Val mouth RGB</div><div class="v">${fnum(lv.val_mouth_rgb, 4)}</div>
        <div class="n">frame difference ${fnum(lv.val_mouth_delta, 4)}</div></div>`);
    } else if (c.preset) {
      t.push(`<div class="tile"><div class="k">Val L1</div><div class="v">${fnum(lv.val_l1, 4)}</div>
        <div class="n">flow error ${fnum(lv.val_flow_px, 2)} px</div></div>`);
    } else {
      t.push(`<div class="tile"><div class="k">Val PSNR</div><div class="v">${fnum(lv.val_psnr, 2)}<span class="n"> dB</span></div>
        <div class="n">vs teacher ${fnum(lv.val_psnr_vs_teacher, 2)} dB</div></div>`);
    }
    t.push(`<div class="tile"><div class="k">Model</div><div class="v">${c.preset ?? ("w" + (c.width ?? "?"))}</div>
      <div class="n">${c.size ? c.size + " px" : "stage " + (c.stage ?? "?")} · batch ${c.batch ?? "?"}</div></div>`);
    const th = r.thermal || { pauses: 0, seconds: 0 };
    if (th.pauses) {
      t.push(`<div class="tile"><div class="k">Thermal pauses</div>
        <div class="v" style="color:${css("--warn")}">${th.pauses}</div>
        <div class="n">${fdur(th.seconds)} spent cooling</div></div>`);
    }
  } else {
    t.push(`<div class="tile"><div class="k">Runs</div><div class="v">0</div>
      <div class="n">nothing under the runs directory yet</div></div>`);
  }
  $("#tiles").innerHTML = t.join("");

  /* charts */
  if (r) {
    const tr = r.train || {}, va = r.val || {};
    drawLine($("#c_total"), [{ name: "total", color: css("--s1"), xs: tr.step || [], ys: tr.total || [] }],
             { label: "total training loss by step" });
    const vs = [];
    if (va.val_psnr) vs.push({ name: "vs real frame", color: css("--s1"), xs: va.step, ys: va.val_psnr });
    if (va.val_psnr_vs_teacher) vs.push({ name: "vs teacher", color: css("--s2"), xs: va.step, ys: va.val_psnr_vs_teacher });
    if (va.val_mouth_delta) {
      vs.push({ name: "Mouth RGB", color: css("--s1"), xs: va.step, ys: va.val_mouth_rgb });
      vs.push({ name: "Frame difference", color: css("--s2"), xs: va.step, ys: va.val_mouth_delta });
    } else if (r.config?.preset) {
      const series = [["val_l1_0_17", "0–17°", "--s1"],
                      ["val_l1_17_30", "17–30°", "--s2"],
                      ["val_l1_30_90", "30–90°", "--warn"]];
      for (const [key, name, color] of series) {
        if (va[key]) vs.push({ name, color: css(color), xs: va.step, ys: va[key] });
      }
    }
    $("#l_val").innerHTML = vs.map(x => `<span><i style="background:${x.color}"></i>${x.name}</span>`).join("");
    drawLine($("#c_val"), vs, { label: va.val_mouth_delta ? "validation mouth losses" : r.config?.preset ? "validation L1 by yaw band" : "validation PSNR by step" });

    const facets = [["l1", "L1 vs real"], ["vgg", "Perceptual (VGG)"],
                    ["teacher", "Distillation"], ["region", "Eyes + mouth"],
                    ["gan", "GAN"], ["expression_region", "Expression region"],
                    ["lip_rgb", "Lip RGB"], ["lip_gradient", "Lip RGB gradient"], ["mouth_delta", "Lip RGB frame difference"],
                    ["flow_px", "Training flow error (px)"], ["imgs_per_sec", "Throughput (img/s)"]]
      .filter(f => (tr[f[0]] || []).some(v => v !== null));
    $("#facets").innerHTML = facets.map((f, i) =>
      `<div><div class="ct">${f[1]}</div><div class="chart" id="f${i}"></div></div>`).join("");
    facets.forEach((f, i) => drawLine($("#f" + i),
      [{ name: f[1], color: css("--s1"), xs: tr.step, ys: tr[f[0]] }],
      { height: 120, label: f[1] + " by step" }));
  }

  /* samples */
  if (r && r.samples && r.samples.length) {
    const n = r.samples.length;
    if (SAMPIDX === null || SAMPIDX >= n) SAMPIDX = n - 1;
    const f = r.samples[SAMPIDX];
    const hasTeacher = (r.config || {}).use_teacher !== false;
    const labels = hasTeacher ? ["source", "real", "teacher", "ours"] : ["source", "real", "ours"];
    $("#sampstep").textContent = "step " + parseInt(f, 10) + " · " + n + " saved";
    $("#sampbox").innerHTML =
      `<div class="mwrap"><div class="rows">${labels.map(l => `<div>${l}</div>`).join("")}</div>
       <img class="montage" alt="montage: rows ${labels.join(", ")}"
            src="/sample?run=${encodeURIComponent(r.name)}&file=${encodeURIComponent(f)}"></div>`
      + (n > 1 ? `<input type="range" min="0" max="${n - 1}" value="${SAMPIDX}" id="samprange"
                   style="margin-top:10px" aria-label="sample step">` : "");
    const rng = $("#samprange");
    if (rng) rng.oninput = e => { SAMPIDX = +e.target.value; render(); };
  } else if (r) {
    $("#sampbox").innerHTML = '<span class="muted">no montages yet · the first lands at the first validation</span>';
    $("#sampstep").textContent = "";
  }

  /* gpus */
  $("#gpus").innerHTML = !s.gpus.length ? '<span class="muted">nvidia-smi unavailable</span>' :
    `<table><tr><th>GPU</th><th>util</th><th>memory</th><th>temp</th><th>power</th><th>running</th></tr>` +
    s.gpus.map(g => {
      const [col, word, icon] = tempStatus(g.temp);
      const memp = g.mem_total ? 100 * g.mem_used / g.mem_total : 0;
      const who = (g.procs || []).map(p => p.run || ("pid " + p.pid)).join(", ");
      return `<tr><td>${g.index} <span class="muted">${g.name}</span></td>
        <td>${g.util === null ? "–" : g.util.toFixed(0) + "%"}</td>
        <td>${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GB
            <span class="muted">${memp.toFixed(0)}%</span></td>
        <td><span style="color:${col}">${icon}</span> ${g.temp === null ? "–" : g.temp.toFixed(0) + "°C"}
            <span class="muted">${word}</span></td>
        <td>${g.power === null ? "–" : g.power.toFixed(0) + " W"}</td>
        <td class="mono">${who || "<span class='muted'>idle</span>"}</td></tr>`;
    }).join("") + "</table>";

  /* storage + teacher */
  let st = (s.disks || []).map(d =>
    `<div style="margin-bottom:9px"><div style="display:flex;justify-content:space-between">
       <span>${d.label} <span class="muted mono">${d.path}</span></span>
       <span>${d.free_gb.toFixed(0)} GB free of ${d.total_gb.toFixed(0)}</span></div>
     <div class="bar"><i style="width:${d.pct.toFixed(1)}%;background:${d.pct > 92 ? css("--crit") : d.pct > 80 ? css("--warn") : css("--s1")}"></i></div></div>`).join("");
  const tp = s.teacher;
  if (tp) {
    const pct = tp.clips ? 100 * tp.clips_done / tp.clips : 0;
    st += `<div style="margin-top:12px"><div style="display:flex;justify-content:space-between">
      <span>teacher pass</span><span>${fint(tp.clips_done)} / ${fint(tp.clips)} clips ·
      ${fint(tp.sources)} sources</span></div>
      <div class="bar"><i style="width:${pct.toFixed(1)}%"></i></div></div>`;
  }
  $("#storage").innerHTML = st || '<span class="muted">no paths to report</span>';

  /* all runs */
  $("#runs").innerHTML = !s.runs.length ?
    '<span class="muted">no run directories found — pass --runs &lt;dir&gt;</span>' :
    `<table><tr><th>run</th><th>model</th><th>stage</th><th>step</th><th>loss</th>
       <th>validation</th><th>last write</th></tr>` +
    s.runs.map(x => {
      const c = x.config || {}, lt = x.last_train || {}, lv = x.last_val || {};
      const live = x.idle_sec !== null && x.idle_sec < 120;
      return `<tr><td>${x.name === RUN ? "<b>" + x.name + "</b>" : x.name}
        <span class="dot" style="background:${live ? css("--good") : css("--axis")}"></span></td>
        <td>${c.preset ?? c.width ?? "–"}</td><td>${c.size ? c.size + " px" : c.stage ?? "–"}</td>
        <td>${fint(x.step)}${x.total_steps ? " / " + fint(x.total_steps) : ""}</td>
        <td>${fnum(lt.total, 4)}</td><td>${c.preset ? fnum(lv.val_l1, 4) : fnum(lv.val_psnr, 2)}</td>
        <td>${fdur(x.idle_sec)} ago</td></tr>`;
    }).join("") + "</table>";
}

/* ---------- polling ---------- */
async function tick() {
  try {
    const res = await fetch("/api/state", { credentials: "same-origin" });
    if (res.status === 401) { $("#hostline").innerHTML = '<span class="err">token rejected — reopen the URL the server printed</span>'; return; }
    STATE = await res.json(); render();
  } catch (e) { $("#hostline").innerHTML = '<span class="err">lost the server — retrying</span>'; }
}
function schedule() {
  clearInterval(TIMER);
  if (!PAUSED) TIMER = setInterval(tick, Math.max(2, (STATE && STATE.refresh) || 5) * 1000);
}
$("#pause").onclick = e => {
  PAUSED = !PAUSED;
  e.target.setAttribute("aria-pressed", String(!PAUSED));
  e.target.textContent = PAUSED ? "Paused" : "Live";
  schedule(); if (!PAUSED) tick();
};
$("#runsel").onchange = () => { SAMPIDX = null; render(); };
$("#theme").onclick = () => {
  const cur = document.documentElement.getAttribute("data-theme");
  const next = cur === "dark" ? "light" : cur === "light" ? "" : "dark";
  next ? document.documentElement.setAttribute("data-theme", next)
       : document.documentElement.removeAttribute("data-theme");
  try { localStorage.setItem("lmtheme", next); } catch (e) {}
  render();
};
try { const th = localStorage.getItem("lmtheme"); if (th) document.documentElement.setAttribute("data-theme", th); } catch (e) {}
let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(render, 150); });
tick(); schedule();
</script></body></html>
"""


TOKEN_FILE = os.path.expanduser("~/.lite_monitor_token")


def resolve_token(args):
    """One token that survives restarts, so the bookmark keeps working.

    A fresh random token every start means a new URL every start, which is useless for a
    phone bookmark. It is kept in a file readable only by this user rather than passed on
    the command line, because `/proc` makes command lines visible to everyone on a shared
    machine. `--new-token` throws the old one away.
    """
    if args.token:
        return args.token
    if not args.new_token:
        try:
            with open(TOKEN_FILE) as f:
                saved = f.read().strip()
            if saved:
                return saved
        except OSError:
            pass
    token = secrets.token_urlsafe(18)
    try:
        with open(TOKEN_FILE, "w") as f:
            f.write(token + "\n")
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
    return token


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+",
                    default=["/mnt/pasindu_drive/lite_runs"],
                    help="directories holding run folders (or a run folder itself)")
    ap.add_argument("--data-root", default="/mnt/pasindu_drive/lite_data",
                    help="teacher-pass output, for its progress bar")
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 keeps it local (use an SSH tunnel); "
                         "0.0.0.0 publishes it on this machine's public IP")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--refresh", type=float, default=5.0, help="page refresh, seconds")
    ap.add_argument("--token", default=None,
                    help="use this token for one run, instead of the saved one")
    ap.add_argument("--new-token", action="store_true",
                    help="throw away the saved token and make a new one "
                         "(the old link stops working)")
    ap.add_argument("--no-auth", action="store_true",
                    help="serve without a token -- only sensible with --host 127.0.0.1")
    ap.add_argument("--url-file", default="~/.lite_monitor_url",
                    help="where to save the dashboard URL")
    ap.add_argument("--print-state", action="store_true",
                    help="print the JSON the page fetches, then exit")
    args = ap.parse_args()

    args.runs = [os.path.abspath(os.path.expanduser(r)) for r in args.runs]
    if args.data_root:
        args.data_root = os.path.abspath(os.path.expanduser(args.data_root))

    if args.print_state:
        print(json.dumps(json_safe(build_state(args)), indent=2, allow_nan=False)[:20000])
        return

    if args.no_auth and args.host != "127.0.0.1":
        print("refusing --no-auth on a non-local host: that would publish the dashboard "
              "to anyone who finds the port.\nDrop --no-auth, or bind 127.0.0.1 and use "
              "an SSH tunnel.")
        raise SystemExit(2)

    token = resolve_token(args)
    Handler.args, Handler.token = args, token

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True

    missing = [r for r in args.runs if not os.path.isdir(r)]
    print("=" * 74)
    print(f"training monitor on http://{args.host}:{args.port}")
    for r in args.runs:
        print(f"  runs      {r}{'   (does not exist yet)' if r in missing else ''}")
    print(f"  data      {args.data_root}")
    if args.no_auth:
        print("\n  no token (--no-auth), local only")
        url = f"http://127.0.0.1:{args.port}/"
    else:
        # 0.0.0.0 and :: are bind addresses meaning "every interface" -- a browser
        # cannot visit either, so show the address this machine is actually reachable on.
        shown = _my_ip() if args.host in ("0.0.0.0", "::", "") else args.host
        url = f"http://{shown}:{args.port}/?k={token}"
        print(f"\n  token     {token}")
    print(f"\n  open      {url}")

    # Keep the URL somewhere readable later: the token is random and printed once, and
    # scrolling a terminal back to find it is a poor way to recover it.
    url_file = os.path.expanduser(args.url_file)
    try:
        with open(url_file, "w") as f:
            f.write(url + "\n")
        os.chmod(url_file, 0o600)          # the token is in it; keep it to this user
        print(f"  saved to  {url_file}   (cat this file to get the link back)")
    except OSError:
        pass
    if args.host == "127.0.0.1":
        print(f"\n  from your laptop first run:\n"
              f"      ssh -N -L {args.port}:127.0.0.1:{args.port} "
              f"{os.environ.get('USER', 'user')}@{_my_ip()}")
    else:
        print("\n  this port is reachable from the internet. The token is the only guard,\n"
              "  and plain HTTP sends it in the clear. Ctrl-C stops the server.")
    print("=" * 74, flush=True)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


def _my_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "this-server"


if __name__ == "__main__":
    main()
