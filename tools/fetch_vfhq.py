# coding: utf-8
"""Fetch a VFHQ training subset from YouTube, cropped around the clip's person (27 Dec 2026, user-approved subset).

VFHQ's meta_info (official, from the project page) gives, per clip, the YouTube video, the frame range and the face
box in every frame. This picks ONE clip per video (the longest well-tracked one, so each video adds one person),
never from a video that a VFHQ-Test clip came from, in a fixed random order (seed 0), and for each:

    1. downloads only that segment (+-1 s), video only, at most 1080p, re-encoded at the cut points so its first frame
       is exactly the requested time (yt-dlp --download-sections --force-keyframes-at-cuts)
    2. maps every frame back to the original frame index, takes a FIXED square window around the person (3.2 median
       face heights, as hdtf_common.square_crop, widened to hold the face's whole path, clipped to the frame) and
       writes frames f0..f1 at 768 px (H.264, CRF 17) to <out>/clips/<clip>.mp4
    3. deletes the download

**Nothing is downloaded without --go**: bare, it prints the plan and stops. Resumable: done clips are skipped; a clip
that failed (video gone, private, region-blocked) is recorded in <out>/failed.json and not retried.

    /home/pasindu/lite-venv/bin/python -I "Lightweight model/tools/fetch_vfhq.py" --want 450            # the plan
    /home/pasindu/lite-venv/bin/python -I "Lightweight model/tools/fetch_vfhq.py" --want 450 --go --workers 3
"""
import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YTDLP = "/home/pasindu/lite-venv/bin/yt-dlp"


def ffmpeg_exe():
    # a recent static build with ffprobe; imageio-ffmpeg's 4.2.2 segfaults (-11) on yt-dlp's HTTPS section downloads
    if Path("/mnt/pasindu_drive/ffmpeg/bin/ffmpeg").is_file():
        return "/mnt/pasindu_drive/ffmpeg/bin/ffmpeg"
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def test_videos(test_root):
    return {m.group(1) for p in Path(test_root).rglob("Clip+*") if (m := re.match(r"Clip\+(.+?)\+P\d+\+C\d+\+F", p.name))}


def choose(rows, banned, want_extra, min_frames, min_face, max_move, seed):
    by_vid = {}
    for r in rows:
        if r["vid"] in banned or r["n"] < min_frames or r["face_h"] < min_face or r["move"] > max_move:
            continue
        if r["n_keep"] < 0.9 * r["n"] or r["H"] < 1080:
            continue
        best = by_vid.get(r["vid"])
        if best is None or r["n_keep"] > best["n_keep"]:
            by_vid[r["vid"]] = r
    vids = sorted(by_vid)
    random.Random(seed).shuffle(vids)
    return [by_vid[v] for v in vids][:want_extra]


def transient(msg):
    """errors worth retrying: refused stream requests and timeouts, not removed/private videos"""
    return any(k in msg for k in ("code 8", "403", "timeout", "timed out", "HTTP Error 5"))


def read_meta(path):
    """original frame index -> (x0, y0, w, h) for the frames VFHQ kept"""
    out = {}
    for ln in Path(path).read_text().splitlines():
        if re.match(r"^\d{8} ", ln):
            x = ln.split()
            if x[1] != "DELETE":
                out[int(x[0])] = tuple(float(v) for v in x[2:6])
    return out


def fetch_one(r, a, ff):
    clip = r["clip"]
    dst = a.out / "clips" / f"{clip}.mp4"
    if dst.is_file():
        return clip, "done", None
    tmpd = a.out / "tmp" / clip
    shutil.rmtree(tmpd, ignore_errors=True); tmpd.mkdir(parents=True)
    fps = r["fps"]
    s0 = max(0.0, r["f0"] / fps - 1.0)
    s1 = r["f1"] / fps + 1.0
    cmd = [YTDLP, "--quiet", "--no-warnings", "--no-playlist", "--ffmpeg-location", ff,
           "-f", "bv*[height<=1080][ext=mp4]/bv*[height<=1080]",
           "--download-sections", f"*{s0:.3f}-{s1:.3f}", "--force-keyframes-at-cuts",
           "-o", str(tmpd / "src.%(ext)s"), f"https://www.youtube.com/watch?v={r['vid']}"]
    for attempt in range(4):              # YouTube refuses some stream requests now and then (HTTP 403): retry those
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            msg = (p.stderr.strip().splitlines() or ["no file"])[-1][:200]
        except subprocess.TimeoutExpired:
            p, msg = None, "download timeout"
        src = next(iter(sorted(tmpd.glob("src.*"))), None)
        if p is not None and p.returncode == 0 and src is not None:
            break
        if not transient(msg) or attempt == 3:
            shutil.rmtree(tmpd, ignore_errors=True)
            return clip, "fail", msg
        for x in tmpd.glob("*"):
            x.unlink()
        time.sleep(20 * (attempt + 1))
    try:
        n = crop(src, r, a, ff, s0, dst)
    except Exception as ex:
        n, err = 0, f"{type(ex).__name__}: {ex}"
    else:
        err = None
    shutil.rmtree(tmpd, ignore_errors=True)
    if n < 0.8 * r["n_keep"]:
        dst.unlink(missing_ok=True)
        return clip, "fail", err or f"only {n} of {r['n_keep']} frames"
    return clip, "ok", n


def crop(src, r, a, ff, s0, dst):
    boxes = read_meta(a.meta / f"{r['clip']}.txt")
    cap = cv2.VideoCapture(str(src))
    fps_dl = cap.get(cv2.CAP_PROP_FPS) or r["fps"]
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = H / r["H"]                                           # a lower resolution than the meta's (e.g. 1080 of 2160)
    b = np.array(list(boxes.values())) * sc
    cx, cy, fh = np.median(b[:, 0] + b[:, 2] / 2), np.median(b[:, 1] + b[:, 3] / 2), np.median(b[:, 3])
    ext = max(np.ptp(b[:, 0] + b[:, 2] / 2) + b[:, 2].max(), np.ptp(b[:, 1] + b[:, 3] / 2) + b[:, 3].max()) * 1.3
    side = int(min(H, W, round(max(3.2 * fh, ext))))
    x0 = int(np.clip(round(cx - side / 2), 0, W - side)); y0 = int(np.clip(round(cy - 0.45 * side), 0, H - side))
    out = subprocess.Popen([ff, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{a.size}x{a.size}",
                            "-r", f"{r['fps']:.5f}", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium",
                            "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    k = n = 0
    seen = set()
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fi = int(round((s0 + k / fps_dl) * r["fps"]))
        k += 1
        if fi in boxes and r["f0"] <= fi <= r["f1"] and fi not in seen:      # a faster download: each frame once
            seen.add(fi)
            sq = cv2.resize(f[y0:y0 + side, x0:x0 + side], (a.size, a.size), interpolation=cv2.INTER_AREA)
            out.stdin.write(sq.tobytes()); n += 1
    out.stdin.close(); out.wait(); cap.release()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meta", type=Path, default=Path("/mnt/pasindu_drive/vfhq_train/meta_info"))
    ap.add_argument("--scan", type=Path, default=ROOT / "files/vfhq-train/clips_all.json")
    ap.add_argument("--test-root", type=Path, default=Path("/mnt/pasindu_drive/vfhq_test/_extracted"))
    ap.add_argument("--out", type=Path, default=Path("/mnt/pasindu_drive/vfhq_train"))
    ap.add_argument("--want", type=int, default=450, help="stop after this many clips are fetched")
    ap.add_argument("--candidates", type=float, default=1.6, help="plan want x this many, since some videos are gone")
    ap.add_argument("--min-frames", type=int, default=150)
    ap.add_argument("--min-face", type=float, default=400)
    ap.add_argument("--max-move", type=float, default=0.6, help="face centre's travel, in face heights")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    rows = json.loads(a.scan.read_text())
    banned = test_videos(a.test_root)
    plan = choose(rows, banned, int(a.want * a.candidates), a.min_frames, a.min_face, a.max_move, a.seed)
    secs = sum(r["n"] / r["fps"] for r in plan)
    print(f"VFHQ-Test videos excluded: {len(banned)}; eligible videos: {len(choose(rows, banned, 10**9, a.min_frames, a.min_face, a.max_move, a.seed))}")
    print(f"plan: {len(plan)} candidate clips (one per video) for {a.want} wanted, {secs / 60:.0f} min of video, "
          f"about {secs * 0.35 / 1024 * a.want / max(len(plan), 1):.1f} GB at {a.size} px")
    (a.out / "plan.json").write_text(json.dumps(plan))
    if not a.go:
        print("plan only (add --go to download)")
        return
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    failed_p = a.out / "failed.json"
    failed = json.loads(failed_p.read_text()) if failed_p.is_file() else {}
    ff = ffmpeg_exe()
    failed = {k: v for k, v in failed.items() if not transient(v)}     # earlier refusals get another go
    todo = [r for r in plan if r["clip"] not in failed]
    have = sum((a.out / "clips" / f"{r['clip']}.mp4").is_file() for r in plan)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        futs = []
        for r in todo:
            futs.append(pool.submit(fetch_one, r, a, ff))
        for i, f in enumerate(futs):
            clip, state, info = f.result()
            if state == "ok":
                have += 1
            elif state == "fail":
                failed[clip] = info
                failed_p.write_text(json.dumps(failed, indent=0))
            print(f"[{i + 1}/{len(todo)}] {state} {clip} {info if info is not None else ''} | have {have}, failed {len(failed)}, "
                  f"{(time.time() - t0) / 60:.0f} min", flush=True)
            if have >= a.want:
                for g in futs:
                    g.cancel()
                break
    print(f"FETCH DONE: {have} clips, {len(failed)} failed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
