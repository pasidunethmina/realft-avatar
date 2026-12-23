# coding: utf-8
"""Fetch HDTF: the plan, then the videos, then the clips.

HDTF is not a file you download. The authors publish YouTube links plus the time stamps
of the talking-head segments (github.com/MRzzm/HDTF, CC BY 4.0), and you assemble the
dataset yourself. This does that in three steps:

    1. pull the annotation text files (a few kB, not the dataset)
    2. download each source video with yt-dlp at the reference resolution
    3. cut it into the annotated clips with ffmpeg

**It will not download anything without `--go`.** Run it bare and it prints the plan --
how many videos, how many clips, how many hours, how much disk -- and stops. That is
deliberate: the dataset is the expensive, slow, irreversible part.

    # the plan only, touches nothing
    ./lite-venv/bin/python "Lightweight model/tools/fetch_hdtf.py"

    # a pilot: the 20 shortest clips first, to measure real cost per clip
    ./lite-venv/bin/python "Lightweight model/tools/fetch_hdtf.py" --limit 20 --go

    # the whole thing
    ./lite-venv/bin/python "Lightweight model/tools/fetch_hdtf.py" --go

It is resumable: a clip whose .mp4 already exists is skipped, and the source video is
deleted after cutting unless `--keep-source` is given, so peak disk stays modest.

Output goes to `--out` (default /mnt/pasindu_drive/hdtf_raw) as `<video>_<i>.mp4`, which
is exactly what `teacher_pass.py --videos` expects next.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

BASE = "https://raw.githubusercontent.com/MRzzm/HDTF/main/HDTF_dataset"
SETS = ("RD", "WDA", "WRA")
SPAN = re.compile(r"(\d+(?::\d+){1,2})-(\d+(?::\d+){1,2})")


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def need(msg, ok):
    if not ok:
        print(f"missing: {msg}")
    return ok


def secs(t):
    p = [int(x) for x in t.split(":")]
    return p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]


def fetch_meta(cache):
    """The annotation files. A few kB of text -- this is not the dataset."""
    os.makedirs(cache, exist_ok=True)
    got = {}
    for s in SETS:
        for kind in ("video_url", "annotion_time", "resolution"):
            name = f"{s}_{kind}.txt"
            p = os.path.join(cache, name)
            if not os.path.isfile(p) or os.path.getsize(p) == 0:
                url = f"{BASE}/{name}"
                try:
                    with urllib.request.urlopen(url, timeout=30) as r, open(p, "wb") as f:
                        f.write(r.read())
                except Exception as e:
                    print(f"  could not fetch {name}: {e}")
                    continue
            got[name] = p
    return got


def build_plan(cache):
    """-> list of {video, url, resolution, clips:[(start,end)]}, sorted by total length."""
    plan = []
    for s in SETS:
        urls, times, res = {}, {}, {}
        for kind, d in (("video_url", urls), ("annotion_time", times), ("resolution", res)):
            p = os.path.join(cache, f"{s}_{kind}.txt")
            if not os.path.isfile(p):
                continue
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                d[parts[0].replace(".mp4", "")] = parts[1].strip()
        for name, url in urls.items():
            spans = [(secs(a), secs(b)) for a, b in SPAN.findall(times.get(name, ""))]
            spans = [(a, b) for a, b in spans if b > a]
            if not spans:
                continue
            plan.append({"set": s, "video": name, "url": url,
                         "resolution": res.get(name, ""), "clips": spans,
                         "seconds": sum(b - a for a, b in spans)})
    plan.sort(key=lambda v: v["seconds"])
    return plan


def glob_fragments(tmp, video):
    """Half-downloaded streams yt-dlp leaves behind: name.f137.mp4, name.f140.m4a, .part"""
    import glob as _g
    return (_g.glob(os.path.join(tmp, f"{video}.f*")) +
            _g.glob(os.path.join(tmp, f"{video}*.part")) +
            _g.glob(os.path.join(tmp, f"{video}*.ytdl")))


def clip_path(out, video, i):
    return os.path.join(out, f"{video}_{i}.mp4")


def pending(out, v):
    return [i for i in range(len(v["clips"])) if not os.path.isfile(clip_path(out, v["video"], i))]


def height_of(resolution):
    """'1920x1080', '1080P' or a bare '720' -> 1080/720, for yt-dlp's format filter.

    HDTF's resolution files hold a bare number, so the bare case is the common one; the
    others are tolerated in case the format changes.
    """
    r = (resolution or "").strip()
    m = re.search(r"\d+\s*[xX]\s*(\d{3,4})", r)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d{3,4})\s*[pP]?\b", r)
    return int(m.group(1)) if m else 1080


def download_one(v, out, tmp, ff, keep_source, no_audio=False, retries=2):
    todo = pending(out, v)
    if not todo:
        return "skipped", 0

    h = height_of(v["resolution"])
    src = os.path.join(tmp, f"{v['video']}.mp4")
    if not os.path.isfile(src):
        # YouTube serves video and audio as separate streams, and yt-dlp needs ffmpeg to
        # put them back together. Ours lives inside a Python package rather than on PATH,
        # so it has to be pointed at explicitly -- without this every download "succeeds"
        # and then fails at the merge, leaving .fNNN fragments behind.
        cmd = [sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings",
               "--no-playlist", "--retries", str(retries),
               "--ffmpeg-location", ff,
               "-f", f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
                     f"best[height<={h}][ext=mp4]/best[height<={h}]/best",
               "--merge-output-format", "mp4", "-o", src, v["url"]]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(src):
            err = (r.stderr or r.stdout or "").strip().splitlines()
            download_one.last_error = err[-1][:160] if err else "no output from yt-dlp"
            for frag in glob_fragments(tmp, v["video"]):
                try:
                    os.remove(frag)      # don't leave half-streams filling the drive
                except OSError:
                    pass
            return "failed", 0

    made = 0
    for i in todo:
        a, b = v["clips"][i]
        dst = clip_path(out, v["video"], i)
        part = dst + ".part"
        cmd = [ff, "-y", "-loglevel", "error", "-ss", str(a), "-to", str(b),
               "-i", src, "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-f", "mp4"]
        # Audio is kept by default: the teacher pass ignores it, but the lip-sync stage
        # downstream may want it, and re-downloading 368 videos later would be worse than
        # the ~5% of disk it costs now.
        cmd += ["-an"] if no_audio else ["-c:a", "aac", "-b:a", "96k"]
        cmd += [part]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and os.path.isfile(part) and os.path.getsize(part) > 0:
            os.replace(part, dst)      # atomic: a killed job never leaves a half clip
            made += 1
        else:
            err = (r.stderr or r.stdout or "").strip().splitlines()
            download_one.last_error = ("cut failed: " + err[-1][:140]) if err \
                else "cut failed with no output"
            if os.path.isfile(part):
                os.remove(part)
    if not keep_source and os.path.isfile(src):
        os.remove(src)
    return ("ok" if made else "failed"), made


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="/mnt/pasindu_drive/hdtf_raw")
    ap.add_argument("--cache", default=None, help="where the annotation files go")
    ap.add_argument("--limit", type=int, default=None,
                    help="only this many videos, shortest first (for a pilot run)")
    ap.add_argument("--go", action="store_true",
                    help="actually download; without it this only prints the plan")
    ap.add_argument("--no-audio", action="store_true",
                    help="drop audio from the clips (the renderer never uses it)")
    ap.add_argument("--keep-source", action="store_true",
                    help="keep the full YouTube video after cutting (much more disk)")
    ap.add_argument("--jpeg-note", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cache = args.cache or os.path.join(args.out, "_meta")
    ff = ffmpeg_exe()

    print("=" * 74)
    print("HDTF  -  github.com/MRzzm/HDTF  -  CC BY 4.0  -  human talking heads")
    print("=" * 74)

    fetch_meta(cache)
    plan = build_plan(cache)
    if not plan:
        print("could not read the annotation files; check network access to github")
        raise SystemExit(1)

    if args.limit and args.limit < len(plan):
        # Take a spread across the length range, not the head. The list is sorted by
        # length, so plan[:N] would be the N shortest clips -- a pilot made of those
        # measures nothing useful about the cost of a typical video.
        step = len(plan) / float(args.limit)
        plan = [plan[int(i * step)] for i in range(args.limit)]

    hours = sum(v["seconds"] for v in plan) / 3600.0
    clips = sum(len(v["clips"]) for v in plan)
    done = sum(len(v["clips"]) - len(pending(args.out, v)) for v in plan) \
        if os.path.isdir(args.out) else 0

    print(f"  videos          {len(plan)}")
    print(f"  clips           {clips}   ({done} already on disk)")
    print(f"  talking time    {hours:.2f} hours")
    print(f"  destination     {args.out}")
    print(f"  source videos   {'kept' if args.keep_source else 'deleted after cutting'}")

    # 512 px crops at 10 fps, 62.5 kB a frame -- measured, see TRAINING.md
    frames = hours * 3600 * 10
    gb = frames * 62.5 / 1e6
    g = lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}"
    print(f"\n  downloaded clips      ~{g(hours * 0.9)}-{g(hours * 2.5)} GB "
          f"(720p/1080p H.264, varies by video)")
    print(f"  after teacher_pass    {g(gb)} GB frames + {g(gb)} GB per teacher source")
    print(f"                        = {g(3 * gb)} GB at --sources-per-clip 2, 10 fps")
    try:
        free = shutil.disk_usage(args.out if os.path.isdir(args.out)
                                 else os.path.dirname(args.out) or "/").free / 1e9
        print(f"  free where it lands   {free:.0f} GB")
    except OSError:
        pass

    missing = []
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        missing.append("yt-dlp        ./lite-venv/bin/pip install yt-dlp")
    if ff is None:
        missing.append("ffmpeg        ./lite-venv/bin/pip install imageio-ffmpeg")
    if missing:
        print("\n  prerequisites missing:")
        for m in missing:
            print(f"    {m}")

    if not args.go:
        print("\n  This was the plan only -- nothing has been downloaded.")
        print("  Add --go to start. Consider --limit 20 first, to measure the real")
        print("  cost per clip before committing to all of it.")
        print("=" * 74)
        return
    if missing:
        print("\nrefusing to start with prerequisites missing.")
        raise SystemExit(1)

    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "_src")
    os.makedirs(tmp, exist_ok=True)
    manifest = os.path.join(args.out, "manifest.jsonl")

    print("\n" + "=" * 74)
    t0 = time.time()
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    total_clips = 0
    for n, v in enumerate(plan, 1):
        status, made = download_one(v, args.out, tmp, ff, args.keep_source,
                                    no_audio=args.no_audio)
        counts[status] = counts.get(status, 0) + 1
        total_clips += made
        el = time.time() - t0
        rate = n / el * 3600 if el > 0 else 0
        why = ""
        if status == "failed":
            why = "  <- " + getattr(download_one, "last_error", "unknown")
        print(f"[{n:>4}/{len(plan)}] {v['video']:<34} {status:<8} "
              f"{made} clip(s)  |  {el/60:5.1f} min elapsed, ~{rate:.0f} videos/h{why}",
              flush=True)
        with open(manifest, "a") as f:
            f.write(json.dumps({"video": v["video"], "set": v["set"], "url": v["url"],
                                "status": status, "clips_written": made,
                                "seconds": v["seconds"], "t": time.time()}) + "\n")

    if os.path.isdir(tmp) and not args.keep_source and not os.listdir(tmp):
        os.rmdir(tmp)
    print("=" * 74)
    print(f"done in {(time.time()-t0)/60:.1f} min: {counts.get('ok',0)} downloaded, "
          f"{counts.get('skipped',0)} already present, {counts.get('failed',0)} failed, "
          f"{total_clips} clips written")
    print(f"next:  teacher_pass.py --videos {args.out} --out <data root> "
          f"--fps 10 --sources-per-clip 2")


if __name__ == "__main__":
    main()
